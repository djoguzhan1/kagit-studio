import type { AudioTrackData, MeshFrameOffsets, MeshPin, MeshWarpRig } from '../types/studio';
import type { VisemeId } from '../types/film';
import { getBlobBitmap, makeId } from './db';
import { localizePinOrPartLabel, type StudioLocale } from '../i18n/translations';
import { getVoiceEffectRate, rmsToMouthViseme } from './audioEngine';
import {
  drawCharacterFacialActing,
  easeOutCubic,
  evalWilliamsHipBounce,
  evalWilliamsLeg,
  organicBreathCurve,
  renderMultiLayerRiggedCharacter,
  type ArticulatedCartoonPose,
  type DrawingAnatomy,
} from './cartoonMotionEngine';
import { buildFaceBlendshapeBank, type FaceBlendshapeBank } from './faceBlendshapeEngine';
import {
  createFacialActingState,
  dispatchLegacyPuppetMouthActing,
  evaluateFaceRuntimeStateZeroGC,
  FACIAL_FRAME_BLOCK_FLOATS,
  type FacialActingState,
} from './facialActingEngine';
import {
  getOrBuildCachedRigPack,
  prepareCharacterCanvas,
  stripPaperBackgroundBfsRGBA,
} from './characterIntakeEngine';
import type { CharacterArchetype, RiggedCharacterPack } from './skeletonSkinEngine';
import type { ConformingSkinnedMesh, UniversalCreatureClass } from './conformingMeshEngine';
import type { AutoRigReport, AutoSecondaryChainSpec } from './autoRigSetupEngine';
import { evaluateDeterministicVerletRibbon, type VerletCapsule } from './verletPhysics';
import { solveGeodesicArapMesh } from './arapSolver';
import { sanitizeMeshFrameOffsets, sanitizePinOffset } from './pinLayoutUtils';
import type { FaceRuntimeCpuParams } from './cpuRasterizer';
import { renderConformingMeshAuto, type RenderSkinnedMeshOptions } from './webglSkinnedRenderer';

export type MeshPresetId = 'breathe' | 'bounce' | 'walk' | 'wave' | 'dance' | 'stretch';
export type PinTemplateId = 'humanoid' | 'creature' | 'simple';
export type PuppetBackdropId = 'paper' | 'transparent' | 'night' | 'sunset';

export interface Vec2 {
  x: number;
  y: number;
}

export interface BarycentricMeshAnchor {
  i0: number;
  i1: number;
  i2: number;
  b0: number;
  b1: number;
  b2: number;
  /** Residual UV offset (0,0 when strictly inside the triangle) rotated rigidly with the triangle */
  du: number;
  dv: number;
  /** Unnormalized rest UV edge (u1 - u0, v1 - v0) so screen-space frame scales identically with (drawW, drawH) */
  restDu?: number;
  restDv?: number;
  restUx: number;
  restUy: number;
}

const _baryAnchorCache = new WeakMap<ConformingSkinnedMesh, Map<string, BarycentricMeshAnchor>>();

function projectPointToTriangle2D(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number
): { b0: number; b1: number; b2: number; qx: number; qy: number; dist2: number } {
  const v0x = bx - ax;
  const v0y = by - ay;
  const v1x = cx - ax;
  const v1y = cy - ay;
  const v2x = px - ax;
  const v2y = py - ay;

  const d00 = v0x * v0x + v0y * v0y;
  const d01 = v0x * v1x + v0y * v1y;
  const d11 = v1x * v1x + v1y * v1y;
  const denom = d00 * d11 - d01 * d01;

  if (Math.abs(denom) > 1e-11) {
    const d20 = v2x * v0x + v2y * v0y;
    const d21 = v2x * v1x + v2y * v1y;
    const v = (d11 * d20 - d01 * d21) / denom;
    const w = (d00 * d21 - d01 * d20) / denom;
    const u = 1 - v - w;
    if (u >= -1e-4 && v >= -1e-4 && w >= -1e-4) {
      const cu = Math.max(0, u);
      const cv = Math.max(0, v);
      const cw = Math.max(0, w);
      const s = cu + cv + cw || 1;
      return {
        b0: cu / s,
        b1: cv / s,
        b2: cw / s,
        qx: px,
        qy: py,
        dist2: 0,
      };
    }
  }

  // Closest point on the 3 triangle edges
  const edges: Array<[number, number, number, number, number, number]> = [
    [ax, ay, bx, by, 0, 1],
    [bx, by, cx, cy, 1, 2],
    [cx, cy, ax, ay, 2, 0],
  ];
  let bestD2 = Infinity;
  let bestQx = ax;
  let bestQy = ay;
  let bestB: [number, number, number] = [1, 0, 0];

  for (const [x0, y0, x1, y1, idx0, idx1] of edges) {
    const ex = x1 - x0;
    const ey = y1 - y0;
    const el2 = ex * ex + ey * ey;
    const t = el2 > 1e-12 ? Math.max(0, Math.min(1, ((px - x0) * ex + (py - y0) * ey) / el2)) : 0;
    const qx = x0 + ex * t;
    const qy = y0 + ey * t;
    const d2 = (px - qx) * (px - qx) + (py - qy) * (py - qy);
    if (d2 < bestD2) {
      bestD2 = d2;
      bestQx = qx;
      bestQy = qy;
      const bw: [number, number, number] = [0, 0, 0];
      bw[idx0] = 1 - t;
      bw[idx1] = t;
      bestB = bw;
    }
  }

  return {
    b0: bestB[0],
    b1: bestB[1],
    b2: bestB[2],
    qx: bestQx,
    qy: bestQy,
    dist2: bestD2,
  };
}

/**
 * Binds any normalized (u, v) landmark (eye, mouth, headCenter, crown) onto the containing
 * (or closest) triangle of a ConformingSkinnedMesh with cached barycentric weights.
 * Eliminates Euclidean Shepard `deformPoint` drift completely (`0.000 px` facial slip).
 */
export function bindBarycentricMeshAnchor(
  mesh: ConformingSkinnedMesh,
  u: number,
  v: number
): BarycentricMeshAnchor {
  let perMesh = _baryAnchorCache.get(mesh);
  if (!perMesh) {
    perMesh = new Map<string, BarycentricMeshAnchor>();
    _baryAnchorCache.set(mesh, perMesh);
  }
  const key = `${Math.round(u * 2048)},${Math.round(v * 2048)}`;
  const hit = perMesh.get(key);
  if (hit) return hit;

  const uv = mesh.restUV;
  const tris = mesh.triangles;
  let bestAnchor: BarycentricMeshAnchor = {
    i0: 0,
    i1: 0,
    i2: 0,
    b0: 1,
    b1: 0,
    b2: 0,
    du: 0,
    dv: 0,
    restUx: 1,
    restUy: 0,
  };
  let bestDist2 = Infinity;

  for (let t = 0; t + 2 < tris.length; t += 3) {
    const i0 = tris[t];
    const i1 = tris[t + 1];
    const i2 = tris[t + 2];
    const u0 = uv[i0 * 2];
    const v0 = uv[i0 * 2 + 1];
    const u1 = uv[i1 * 2];
    const v1 = uv[i1 * 2 + 1];
    const u2 = uv[i2 * 2];
    const v2 = uv[i2 * 2 + 1];

    const proj = projectPointToTriangle2D(u, v, u0, v0, u1, v1, u2, v2);
    if (proj.dist2 < bestDist2) {
      bestDist2 = proj.dist2;
      const ex = u1 - u0;
      const ey = v1 - v0;
      const el = Math.hypot(ex, ey) || 1;
      bestAnchor = {
        i0,
        i1,
        i2,
        b0: proj.b0,
        b1: proj.b1,
        b2: proj.b2,
        du: u - proj.qx,
        dv: v - proj.qy,
        restDu: ex,
        restDv: ey,
        restUx: ex / el,
        restUy: ey / el,
      };
      if (proj.dist2 === 0) break;
    }
  }

  perMesh.set(key, bestAnchor);
  return bestAnchor;
}

/**
 * Evaluates a cached barycentric mesh anchor directly from deformed screen-space vertex positions.
 */
export function evalBarycentricMeshAnchor(
  anchor: BarycentricMeshAnchor,
  positions: Float32Array,
  drawW: number,
  drawH: number
): Vec2 {
  const x0 = positions[anchor.i0 * 2];
  const y0 = positions[anchor.i0 * 2 + 1];
  const x1 = positions[anchor.i1 * 2];
  const y1 = positions[anchor.i1 * 2 + 1];
  const x2 = positions[anchor.i2 * 2];
  const y2 = positions[anchor.i2 * 2 + 1];

  let x = anchor.b0 * x0 + anchor.b1 * x1 + anchor.b2 * x2;
  let y = anchor.b0 * y0 + anchor.b1 * y1 + anchor.b2 * y2;

  if (Math.abs(anchor.du) > 1e-7 || Math.abs(anchor.dv) > 1e-7) {
    // Evaluate BOTH rest and deformed reference edges in the identical (drawW, drawH) screen metric!
    const restEx = (anchor.restDu !== undefined ? anchor.restDu : anchor.restUx) * drawW;
    const restEy = (anchor.restDv !== undefined ? anchor.restDv : anchor.restUy) * drawH;
    const restLen = Math.hypot(restEx, restEy);
    const rUx = restLen > 1e-6 ? restEx / restLen : anchor.restUx;
    const rUy = restLen > 1e-6 ? restEy / restLen : anchor.restUy;

    const defEx = x1 - x0;
    const defEy = y1 - y0;
    const defLen = Math.hypot(defEx, defEy);
    const curUx = defLen > 1e-6 ? defEx / defLen : rUx;
    const curUy = defLen > 1e-6 ? defEy / defLen : rUy;

    const cosR = rUx * curUx + rUy * curUy;
    const sinR = rUx * curUy - rUy * curUx;
    const ox = anchor.du * drawW;
    const oy = anchor.dv * drawH;
    x += cosR * ox - sinR * oy;
    y += sinR * ox + cosR * oy;
  }

  return { x, y };
}

/** Evaluates exact triangle barycentric coordinates on the fallback elastic grid (zero Shepard drift) */
function evalGridBarycentricScreen(
  u: number,
  v: number,
  verts: Vec2[],
  cols: number,
  rows: number,
  layout: { drawX: number; drawY: number; drawW: number; drawH: number }
): Vec2 {
  const cu = Math.max(0, Math.min(1, u)) * cols;
  const cv = Math.max(0, Math.min(1, v)) * rows;
  const c = Math.min(cols - 1, Math.floor(cu));
  const r = Math.min(rows - 1, Math.floor(cv));
  const fx = cu - c;
  const fy = cv - r;

  const i00 = r * (cols + 1) + c;
  const p00 = verts[i00];
  const p10 = verts[i00 + 1];
  const p01 = verts[i00 + cols + 1];
  const p11 = verts[i00 + cols + 2];

  // Match exact diagonal split used in drawTexturedTriangle loop:
  // Upper-right triangle (fx >= fy): (0,0)-(1,0)-(1,1)
  // Lower-left triangle (fx < fy):  (0,0)-(1,1)-(0,1)
  let nx: number;
  let ny: number;
  if (fx >= fy) {
    nx = p00.x * (1 - fx) + p10.x * (fx - fy) + p11.x * fy;
    ny = p00.y * (1 - fx) + p10.y * (fx - fy) + p11.y * fy;
  } else {
    nx = p00.x * (1 - fy) + p11.x * fx + p01.x * (fy - fx);
    ny = p00.y * (1 - fy) + p11.y * fx + p01.y * (fy - fx);
  }
  return {
    x: layout.drawX + nx * layout.drawW,
    y: layout.drawY + ny * layout.drawH,
  };
}

/** Maps auto-detected silhouette archetype into the ideal default Canlı Kukla pin template */
export function archetypeToPinTemplate(archetype: CharacterArchetype): PinTemplateId {
  if (archetype === 'quadruped') return 'creature';
  if (archetype === 'floater') return 'simple';
  return 'humanoid';
}

/**
 * Pure RGBA Adaptive Exterior BFS Paper Remover (testable in Node & Browser).
 * Strips white OR warm/shadowed notebook paper strictly from outside edges inward,
 * preserving interior white eyes, teeth, faces, and clothing 100% opaque!
 */
export function cleanWhitePaperRGBA(
  data: Uint8ClampedArray,
  w: number,
  h: number
): boolean {
  return stripPaperBackgroundBfsRGBA(data, w, h);
}

/**
 * Draws an uploaded drawing/photo, removes paper via exterior BFS (preserving white eyes/faces),
 * and tight-crops around the real character silhouette so feet and pins align accurately!
 */
export function cleanUploadedCharacterImage(
  img: HTMLImageElement,
  maxDim = 768
): HTMLCanvasElement {
  return prepareCharacterCanvas(img, { maxDim, stripPaper: true }).canvas;
}

/**
 * Creates anatomy-matched control pins from a character's real detected silhouette!
 * Works for ALL 3 templates (`humanoid`, `creature`, `simple`) so custom drawings
 * — whether stickmen, cats, ghosts, or clouds — ALWAYS receive dead-center joints.
 */
export function createAnatomyMeshPins(
  anatomy: DrawingAnatomy,
  template: PinTemplateId = 'humanoid'
): MeshPin[] {
  const cx = Number(anatomy.centerX.toFixed(3));
  const headX = Number(anatomy.headCenterX.toFixed(3));
  const headY = Number(Math.max(0.1, Math.min(0.42, anatomy.headCenterY)).toFixed(3));
  const rootY = Number(Math.max(0.4, Math.min(0.72, (anatomy.shoulderY + anatomy.hipV) * 0.55)).toFixed(3));
  const handLX = Number(Math.max(0.06, Math.min(cx - 0.1, anatomy.handLeftX)).toFixed(3));
  const handLY = Number(Math.max(0.26, Math.min(0.76, anatomy.handLeftY)).toFixed(3));
  const handRX = Number(Math.min(0.94, Math.max(cx + 0.1, anatomy.handRightX)).toFixed(3));
  const handRY = Number(Math.max(0.26, Math.min(0.76, anatomy.handRightY)).toFixed(3));
  const footLX = Number(Math.max(0.14, Math.min(cx - 0.04, anatomy.footLeftX)).toFixed(3));
  const footRX = Number(Math.min(0.86, Math.max(cx + 0.04, anatomy.footRightX)).toFixed(3));
  const footY = Number(Math.max(0.74, Math.min(0.96, anatomy.groundV - 0.03)).toFixed(3));

  if (template === 'creature') {
    return [
      { id: makeId('pin'), label: 'Gövde', role: 'root', x: cx, y: rootY },
      { id: makeId('pin'), label: 'Baş', role: 'head', x: headX, y: headY },
      { id: makeId('pin'), label: 'Sol Pati', role: 'foot-l', x: footLX, y: footY },
      { id: makeId('pin'), label: 'Sağ Pati', role: 'foot-r', x: footRX, y: footY },
      { id: makeId('pin'), label: 'Kuyruk', role: 'tail', x: handLX, y: Number(Math.max(0.32, rootY - 0.04).toFixed(3)) },
    ];
  }

  if (template === 'simple') {
    return [
      { id: makeId('pin'), label: 'Üst', role: 'head', x: headX, y: headY },
      { id: makeId('pin'), label: 'Merkez', role: 'root', x: cx, y: rootY },
      { id: makeId('pin'), label: 'Sol', role: 'hand-l', x: handLX, y: rootY },
      { id: makeId('pin'), label: 'Sağ', role: 'hand-r', x: handRX, y: rootY },
    ];
  }

  return [
    { id: makeId('pin'), label: 'Gövde', role: 'root', x: cx, y: rootY },
    { id: makeId('pin'), label: 'Baş', role: 'head', x: headX, y: headY },
    { id: makeId('pin'), label: 'Sol El', role: 'hand-l', x: handLX, y: handLY },
    { id: makeId('pin'), label: 'Sağ El', role: 'hand-r', x: handRX, y: handRY },
    { id: makeId('pin'), label: 'Sol Ayak', role: 'foot-l', x: footLX, y: footY },
    { id: makeId('pin'), label: 'Sağ Ayak', role: 'foot-r', x: footRX, y: footY },
  ];
}

/**
 * Builds creature-accurate interactive control pins directly from `AutoRigReport.recommendedPinSpecs`
 * (including `tail`, wing, fin, and spine `custom` pins).
 */
export function createMeshPinsFromAutoRigReport(
  report: AutoRigReport,
  anatomy?: DrawingAnatomy
): MeshPin[] {
  const specs = report?.recommendedPinSpecs;
  if (!specs || specs.length === 0) {
    const cls = report?.quality?.detectedCreatureClass;
    const tpl: PinTemplateId =
      cls === 'quadruped' || cls === 'biped_tailed' || cls === 'avian_winged'
        ? 'creature'
        : cls === 'aquatic_fish' || cls === 'serpentine_tentacle' || cls === 'amorphous_vehicle'
          ? 'simple'
          : 'humanoid';
    return createAnatomyMeshPins(
      anatomy ?? {
        centerX: 0.5,
        headEndV: 0.36,
        headCenterX: 0.5,
        headCenterY: 0.22,
        mouthX: 0.5,
        mouthY: 0.28,
        mouthScale: 1,
        neckX: 0.5,
        neckY: 0.37,
        hipV: 0.65,
        shoulderLeftX: 0.34,
        shoulderRightX: 0.66,
        shoulderY: 0.41,
        handLeftX: 0.18,
        handLeftY: 0.48,
        handRightX: 0.82,
        handRightY: 0.48,
        footLeftX: 0.38,
        footRightX: 0.62,
        groundV: 0.94,
        bipedal: true,
      },
      tpl
    );
  }
  return specs.map((sp) => ({
    id: makeId('pin'),
    label: sp.labelTr || sp.labelEn,
    role: sp.role,
    x: Number(Math.max(0.02, Math.min(0.98, sp.x)).toFixed(3)),
    y: Number(Math.max(0.02, Math.min(0.98, sp.y)).toFixed(3)),
  }));
}

/**
 * Applies a manual pin drag either to the single active frame or smoothly propagated across all frames
 * (delta-preserving so preset motion keeps playing around the user's new pose!).
 */
export function applyPinEditToFrames(
  frames: MeshFrameOffsets[],
  totalFrames: number,
  frameIdx: number,
  pinId: string,
  newDx: number,
  newDy: number,
  mode: 'single' | 'all'
): MeshFrameOffsets[] {
  const prevAtCur = frames[frameIdx]?.[pinId] ?? { dx: 0, dy: 0 };
  const deltaX = newDx - prevAtCur.dx;
  const deltaY = newDy - prevAtCur.dy;

  return Array.from({ length: totalFrames }, (_, i) => {
    const base = { ...(frames[i] ?? {}) };
    if (mode === 'all') {
      const cur = base[pinId] ?? { dx: 0, dy: 0 };
      base[pinId] = {
        dx: Number((cur.dx + deltaX).toFixed(4)),
        dy: Number((cur.dy + deltaY).toFixed(4)),
      };
    } else if (i === frameIdx) {
      base[pinId] = {
        dx: Number(newDx.toFixed(4)),
        dy: Number(newDy.toFixed(4)),
      };
    }
    return base;
  });
}

/** 1-Click standard anatomical pin layouts (normalized 0..1) */
export function createPinTemplate(template: PinTemplateId): MeshPin[] {
  if (template === 'creature') {
    return [
      { id: makeId('pin'), label: 'Gövde', role: 'root', x: 0.5, y: 0.56 },
      { id: makeId('pin'), label: 'Baş', role: 'head', x: 0.5, y: 0.3 },
      { id: makeId('pin'), label: 'Sol Pati', role: 'foot-l', x: 0.36, y: 0.78 },
      { id: makeId('pin'), label: 'Sağ Pati', role: 'foot-r', x: 0.64, y: 0.78 },
      { id: makeId('pin'), label: 'Kuyruk', role: 'tail', x: 0.24, y: 0.52 },
    ];
  }
  if (template === 'simple') {
    return [
      { id: makeId('pin'), label: 'Üst', role: 'head', x: 0.5, y: 0.28 },
      { id: makeId('pin'), label: 'Merkez', role: 'root', x: 0.5, y: 0.54 },
      { id: makeId('pin'), label: 'Sol', role: 'hand-l', x: 0.3, y: 0.54 },
      { id: makeId('pin'), label: 'Sağ', role: 'hand-r', x: 0.7, y: 0.54 },
    ];
  }
  return [
    { id: makeId('pin'), label: 'Gövde', role: 'root', x: 0.5, y: 0.54 },
    { id: makeId('pin'), label: 'Baş', role: 'head', x: 0.5, y: 0.26 },
    { id: makeId('pin'), label: 'Sol El', role: 'hand-l', x: 0.27, y: 0.48 },
    { id: makeId('pin'), label: 'Sağ El', role: 'hand-r', x: 0.73, y: 0.48 },
    { id: makeId('pin'), label: 'Sol Ayak', role: 'foot-l', x: 0.41, y: 0.82 },
    { id: makeId('pin'), label: 'Sağ Ayak', role: 'foot-r', x: 0.59, y: 0.82 },
  ];
}

/** Deterministic lightweight pseudo-noise for authentic 3-frame hand-drawn boiling lines */
function boilNoise(idx: number, boilPhase: number): number {
  const s = Math.sin(idx * 127.1 + boilPhase * 311.7) * 43758.5453;
  return (s - Math.floor(s)) * 2 - 1;
}

/**
 * Pure 2D Radial-Basis / Soft-Cage Vertex Deformation (used for simple grid fallback).
 */
export function deformPoint(
  u: number,
  v: number,
  pins: MeshPin[],
  offsets: MeshFrameOffsets
): Vec2 {
  if (pins.length === 0) return { x: u, y: v };

  let sumW = 0;
  let dispX = 0;
  let dispY = 0;

  for (let i = 0; i < pins.length; i++) {
    const p = pins[i];
    const off = offsets[p.id];
    const dx = u - p.x;
    const dy = v - p.y;
    const d2 = dx * dx + dy * dy;
    const w = 1 / Math.pow(d2 + 0.014, 1.45);
    sumW += w;
    if (off) {
      dispX += w * off.dx;
      dispY += w * off.dy;
    }
  }

  if (sumW <= 1e-9) return { x: u, y: v };
  return {
    x: u + dispX / sumW,
    y: v + dispY / sumW,
  };
}

/** Computes deformed grid vertices (cols+1) * (rows+1) in normalized 0..1 coordinates */
export function computeDeformedMeshGrid(
  pins: MeshPin[],
  offsets: MeshFrameOffsets,
  cols: number,
  rows: number,
  boilAmount = 0,
  frameIndex = 0
): Vec2[] {
  const verts: Vec2[] = new Array((cols + 1) * (rows + 1));
  const boilPhase = Math.floor(frameIndex / 2) % 3;
  const boilAmp = boilAmount * 0.0045;

  let k = 0;
  for (let r = 0; r <= rows; r++) {
    const v = r / rows;
    for (let c = 0; c <= cols; c++) {
      const u = c / cols;
      const pt = deformPoint(u, v, pins, offsets);
      if (boilAmp > 0 && r > 0 && r < rows && c > 0 && c < cols) {
        pt.x += boilNoise(k * 2, boilPhase) * boilAmp;
        pt.y += boilNoise(k * 2 + 1, boilPhase) * boilAmp;
      }
      verts[k++] = pt;
    }
  }
  return verts;
}

/**
 * Draws one affine-mapped textured triangle on Canvas2D with 0.55px centroid expansion
 * to eliminate sub-pixel anti-aliasing seams between adjacent triangles.
 */
function drawTexturedTriangle(
  ctx: CanvasRenderingContext2D,
  img: CanvasImageSource,
  sx0: number,
  sy0: number,
  sx1: number,
  sy1: number,
  sx2: number,
  sy2: number,
  dx0: number,
  dy0: number,
  dx1: number,
  dy1: number,
  dx2: number,
  dy2: number
): void {
  const denom = (sx1 - sx0) * (sy2 - sy0) - (sx2 - sx0) * (sy1 - sy0);
  if (Math.abs(denom) < 1e-6) return;

  const cx = (dx0 + dx1 + dx2) / 3;
  const cy = (dy0 + dy1 + dy2) / 3;
  const expand = (px: number, py: number) => {
    const vx = px - cx;
    const vy = py - cy;
    const len = Math.hypot(vx, vy) || 1;
    return [px + (vx / len) * 0.55, py + (vy / len) * 0.55];
  };
  const [ex0, ey0] = expand(dx0, dy0);
  const [ex1, ey1] = expand(dx1, dy1);
  const [ex2, ey2] = expand(dx2, dy2);

  const a = ((dx1 - dx0) * (sy2 - sy0) - (dx2 - dx0) * (sy1 - sy0)) / denom;
  const b = ((dy1 - dy0) * (sy2 - sy0) - (dy2 - dy0) * (sy1 - sy0)) / denom;
  const c = ((sx1 - sx0) * (dx2 - dx0) - (sx2 - sx0) * (dx1 - dx0)) / denom;
  const d = ((sx1 - sx0) * (dy2 - dy0) - (sx2 - sx0) * (dy1 - dy0)) / denom;
  const e = dx0 - a * sx0 - c * sy0;
  const f = dy0 - b * sx0 - d * sy0;

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(ex0, ey0);
  ctx.lineTo(ex1, ey1);
  ctx.lineTo(ex2, ey2);
  ctx.closePath();
  ctx.clip();
  ctx.transform(a, b, c, d, e, f);
  ctx.drawImage(img, 0, 0);
  ctx.restore();
}

const _warpFaceBankCache = new WeakMap<ConformingSkinnedMesh, FaceBlendshapeBank>();
const _warpFaceStateCache = new WeakMap<object, FacialActingState>();
const _warpFaceFrameF32 = new Float32Array(FACIAL_FRAME_BLOCK_FLOATS);
const _warpFaceFrameU32 = new Uint32Array(
  _warpFaceFrameF32.buffer,
  _warpFaceFrameF32.byteOffset,
  FACIAL_FRAME_BLOCK_FLOATS
);

/**
 * Evaluates and renders detected `pack.autoRigReport.secondaryChains` (hair, cape, scarf, tail, ear, ribbon)
 * deterministically via `evaluateDeterministicVerletRibbon` with `bodyCapsulesNorm` collision.
 * Returns solved ribbon node lists for diagnostics/testing.
 */
export function renderSecondaryChainsForPack(
  ctx: CanvasRenderingContext2D | null,
  pack: RiggedCharacterPack,
  mapUV: (u: number, v: number) => Vec2,
  drawW: number,
  drawH: number,
  floorY: number,
  timeSec: number,
  windX = 0.22,
  anchorTrajectoryAt?: (chain: AutoSecondaryChainSpec, tHistSec: number) => Vec2
): Array<{ chain: AutoSecondaryChainSpec; points: { x: number; y: number }[]; capsules: VerletCapsule[] }> {
  const report = pack.autoRigReport;
  if (!report || !report.secondaryChains || report.secondaryChains.length === 0) return [];

  const minDim = Math.max(16, Math.min(drawW, drawH));
  const capsules: VerletCapsule[] = [];
  if (report.bodyCapsulesNorm && report.bodyCapsulesNorm.length > 0) {
    for (let i = 0; i < report.bodyCapsulesNorm.length; i++) {
      const cap = report.bodyCapsulesNorm[i];
      const a = mapUV(cap.aUV.x, cap.aUV.y);
      const b = mapUV(cap.bUV.x, cap.bUV.y);
      capsules.push({
        ax: a.x,
        ay: a.y,
        bx: b.x,
        by: b.y,
        radius: Math.max(3, cap.radiusNorm * minDim),
      });
    }
  }

  const results: Array<{ chain: AutoSecondaryChainSpec; points: { x: number; y: number }[]; capsules: VerletCapsule[] }> = [];

  for (let cIdx = 0; cIdx < report.secondaryChains.length; cIdx++) {
    const chain = report.secondaryChains[cIdx];
    const anchor = mapUV(chain.anchorUV.x, chain.anchorUV.y);
    const tipRest = mapUV(chain.tipUV.x, chain.tipUV.y);
    const restDist = Math.hypot(tipRest.x - anchor.x, tipRest.y - anchor.y);
    const segLen = Math.max(
      3,
      chain.segmentLengthNorm > 0
        ? chain.segmentLengthNorm * drawH
        : restDist / Math.max(2, chain.nodeCount - 1)
    );
    const dirBias = tipRest.x >= anchor.x ? 1 : -1;
    const pts = evaluateDeterministicVerletRibbon({
      anchorX: anchor.x,
      anchorY: anchor.y,
      windX: windX + dirBias * 0.16,
      timeSec,
      floorY,
      segmentLength: segLen,
      nodeCount: chain.nodeCount,
      capsules,
      material: chain.material,
      stiffness: chain.stiffness,
      gravity: 0.44 * chain.gravityScale,
      damping: Math.max(0.55, 1 - chain.damping),
      anchorTrajectory: anchorTrajectoryAt
        ? (tHist) => anchorTrajectoryAt(chain, tHist)
        : undefined,
    });

    const copiedPts = pts.map((p) => ({ x: p.x, y: p.y }));
    results.push({ chain, points: copiedPts, capsules });

    if (ctx && copiedPts.length >= 2) {
      const n = copiedPts.length;
      const rootHW = Math.max(2, (chain.halfWidthNorm?.[0] ?? 0.018) * drawW);
      const tipHW = Math.max(1.2, (chain.halfWidthNorm?.[1] ?? 0.01) * drawW);
      const leftPts: Vec2[] = [];
      const rightPts: Vec2[] = [];

      for (let i = 0; i < n; i++) {
        const prev = copiedPts[Math.max(0, i - 1)];
        const next = copiedPts[Math.min(n - 1, i + 1)];
        let tx = next.x - prev.x;
        let ty = next.y - prev.y;
        const tLen = Math.hypot(tx, ty) || 1;
        tx /= tLen;
        ty /= tLen;
        const nx = -ty;
        const ny = tx;
        const frac = i / Math.max(1, n - 1);
        const hw = rootHW + (tipHW - rootHW) * frac;
        leftPts.push({ x: copiedPts[i].x + nx * hw, y: copiedPts[i].y + ny * hw });
        rightPts.push({ x: copiedPts[i].x - nx * hw, y: copiedPts[i].y - ny * hw });
      }

      const fillCol =
        chain.material === 'scarf' || chain.material === 'ribbon'
          ? 'rgba(229, 77, 46, 0.72)'
          : chain.material === 'cape'
            ? 'rgba(184, 51, 27, 0.68)'
            : pack.faceFillColor || 'rgba(217, 155, 38, 0.58)';

      ctx.save();
      ctx.globalAlpha = 0.86;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(leftPts[0].x, leftPts[0].y);
      for (let i = 1; i < n; i++) ctx.lineTo(leftPts[i].x, leftPts[i].y);
      for (let i = n - 1; i >= 0; i--) ctx.lineTo(rightPts[i].x, rightPts[i].y);
      ctx.closePath();
      ctx.fillStyle = fillCol;
      ctx.fill();
      ctx.strokeStyle = pack.inkColor || '#1C1917';
      ctx.lineWidth = Math.max(1.2, drawW * 0.0055);
      ctx.stroke();
      ctx.restore();
    }
  }

  return results;
}

/**
 * Computes grounded 16:9 stage layout with 74% vertical occupancy and 0.91*canvasH sole alignment
 * (>= 17% net top headroom -> 0 px hat/ear/horn clipping at jump/bounce apex!).
 */
export function getMeshStageLayout(
  sourceW: number,
  sourceH: number,
  canvasW: number,
  canvasH: number
): { drawX: number; drawY: number; drawW: number; drawH: number; scale: number } {
  const sw = Math.max(1, sourceW);
  const sh = Math.max(1, sourceH);
  const scale = Math.min((canvasW * 0.82) / sw, (canvasH * 0.74) / sh);
  const drawW = sw * scale;
  const drawH = sh * scale;
  const minTopHeadroom = canvasH * 0.17;
  const floorAlignedY = canvasH * 0.91 - drawH;
  const centeredY = (canvasH - drawH) * 0.62;
  const drawY = Math.max(minTopHeadroom, Math.min(floorAlignedY, centeredY));
  return {
    drawX: (canvasW - drawW) / 2,
    drawY,
    drawW,
    drawH,
    scale,
  };
}

/** Renders one frame of a 2D/2.5D Mesh Warp rig */
export async function renderMeshWarpFrame(
  ctx: CanvasRenderingContext2D,
  rig: MeshWarpRig,
  frameIndex: number,
  canvasW: number,
  canvasH: number,
  options?: {
    paperColor?: string;
    backdrop?: PuppetBackdropId;
    audio?: AudioTrackData | null;
    selectedPinId?: string | null;
    showPins?: boolean;
    showMeshGrid?: boolean;
    showMouthMarker?: boolean;
    isRecording?: boolean;
    liveDragOverride?: { pinId: string; dx: number; dy: number } | null;
    /** Optional 2.5D view yaw angle in degrees (-35..+35 on single-angle rigs) */
    yawDeg?: number;
    fps?: number;
    customMouths?: Partial<Record<'closed' | 'A' | 'E' | 'O', CanvasImageSource>>;
    /** Optional output map populated with exact rendered screen coordinates of every pin (100% accurate hit-test!) */
    outPinPositions?: Map<string, Vec2> | null;
  }
): Promise<void> {
  const backdrop = options?.backdrop ?? (options?.paperColor ? 'paper' : 'transparent');
  if (backdrop === 'night') {
    const g = ctx.createLinearGradient(0, 0, 0, canvasH);
    g.addColorStop(0, '#111827');
    g.addColorStop(0.65, '#1E293B');
    g.addColorStop(1, '#0F172A');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, canvasW, canvasH);
    const spot = ctx.createRadialGradient(
      canvasW * 0.5,
      canvasH * 0.48,
      20,
      canvasW * 0.5,
      canvasH * 0.5,
      canvasW * 0.42
    );
    spot.addColorStop(0, 'rgba(217, 155, 38, 0.22)');
    spot.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = spot;
    ctx.fillRect(0, 0, canvasW, canvasH);
  } else if (backdrop === 'sunset') {
    const g = ctx.createLinearGradient(0, 0, 0, canvasH);
    g.addColorStop(0, '#F5C487');
    g.addColorStop(0.55, '#E78A5B');
    g.addColorStop(1, '#583A4E');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, canvasW, canvasH);
  } else if (backdrop === 'paper' && options?.paperColor) {
    ctx.fillStyle = options.paperColor;
    ctx.fillRect(0, 0, canvasW, canvasH);
  } else {
    ctx.clearRect(0, 0, canvasW, canvasH);
  }

  const bmp = await getBlobBitmap(rig.sourceBlobKey);
  if (!bmp) return;

  const safeIdx = Math.max(0, frameIndex % Math.max(1, rig.totalFrames));
  const baseOffsets: MeshFrameOffsets = rig.frames[safeIdx] ?? {};

  // Audio-reactive head bob & talking bounce (rate-synced to Chipmunk / Giant voice FX!)
  const audio = options?.audio;
  const fxRate = getVoiceEffectRate(audio?.voiceEffect);
  const audioIdx =
    audio && audio.rmsPerFrame.length > 0
      ? Math.floor(safeIdx * fxRate) % audio.rmsPerFrame.length
      : 0;
  const prevAudioIdx =
    audio && audio.rmsPerFrame.length > 0
      ? Math.max(0, (Math.floor(safeIdx * fxRate) - 1 + audio.rmsPerFrame.length) % audio.rmsPerFrame.length)
      : 0;
  const rms =
    audio && !audio.muted && audio.rmsPerFrame.length > 0
      ? audio.rmsPerFrame[audioIdx]
      : 0;
  const prevRms =
    audio && !audio.muted && audio.rmsPerFrame.length > 0
      ? audio.rmsPerFrame[prevAudioIdx]
      : 0;

  const effectiveOffsets: MeshFrameOffsets = sanitizeMeshFrameOffsets(rig.pins, baseOffsets);
  if (options?.liveDragOverride) {
    effectiveOffsets[options.liveDragOverride.pinId] = sanitizePinOffset(options.liveDragOverride);
  }
  if (rms > 0.08) {
    for (const pin of rig.pins) {
      if (pin.role === 'head') {
        const cur = effectiveOffsets[pin.id] ?? { dx: 0, dy: 0 };
        effectiveOffsets[pin.id] = {
          dx: cur.dx + Math.sin(safeIdx * 0.9) * rms * 0.018,
          dy: cur.dy - rms * 0.032,
        };
      }
    }
  }

  const layout = getMeshStageLayout(rig.sourceW, rig.sourceH, canvasW, canvasH);
  const pack = getOrBuildCachedRigPack(bmp);
  const { anatomy } = pack;
  const emotion = rig.emotion ?? 'neutral';
  const yawDeg = options?.yawDeg ?? 0;
  const yawRad = (yawDeg * Math.PI) / 180;
  const sinYaw = Math.sin(yawRad);
  const cosYaw = Math.cos(yawRad);
  const customMouths = options?.customMouths ?? pack.customMouthBitmaps;

  const rootPin = rig.pins.find((p) => p.role === 'root');
  const headPin = rig.pins.find((p) => p.role === 'head');
  const handLPin = rig.pins.find((p) => p.role === 'hand-l');
  const handRPin = rig.pins.find((p) => p.role === 'hand-r');
  const footLPin = rig.pins.find((p) => p.role === 'foot-l');
  const footRPin = rig.pins.find((p) => p.role === 'foot-r');
  const hasCustomOrTail = rig.pins.some((p) => p.role === 'custom' || p.role === 'tail');

  const useStudioIK =
    pack.useMultiPart &&
    !hasCustomOrTail &&
    !options?.showMeshGrid &&
    Boolean(rootPin && headPin && handLPin && handRPin && footLPin && footRPin);

  // ---- DYNAMIC GROUND CONTACT SHADOW & LANDING/STEP DUST PUFFS (Weight & Gravity!) ----
  if (backdrop !== 'transparent') {
    const rOff = rootPin ? effectiveOffsets[rootPin.id] ?? { dx: 0, dy: 0 } : { dx: 0, dy: 0 };
    const prevIdx = (safeIdx - 1 + rig.totalFrames) % Math.max(1, rig.totalFrames);
    const prevRootDy = rootPin ? rig.frames[prevIdx]?.[rootPin.id]?.dy ?? 0 : 0;
    const prev2Idx = (safeIdx - 2 + rig.totalFrames) % Math.max(1, rig.totalFrames);
    const prev2RootDy = rootPin ? rig.frames[prev2Idx]?.[rootPin.id]?.dy ?? 0 : 0;

    const liftNorm = Math.max(0, -rOff.dy);
    const squashCompress = Math.max(0, rOff.dy);
    const floorX = layout.drawX + (anatomy.centerX + rOff.dx) * layout.drawW;
    const floorY = layout.drawY + anatomy.groundV * layout.drawH + 4;
    const shadowScale = Math.max(0.36, Math.min(1.18, 1 - liftNorm * 2.4 + squashCompress * 1.6));
    const shadowAlpha = Math.max(
      0.08,
      Math.min(0.42, (backdrop === 'night' ? 0.36 : 0.24) * (1 - liftNorm * 1.9 + squashCompress))
    );

    ctx.save();
    ctx.fillStyle =
      backdrop === 'night'
        ? `rgba(4, 6, 14, ${(shadowAlpha * 1.15).toFixed(3)})`
        : `rgba(28, 22, 16, ${(shadowAlpha * 0.55).toFixed(3)})`;
    ctx.beginPath();
    ctx.ellipse(floorX, floorY + 2, layout.drawW * 0.36 * shadowScale, Math.max(7, layout.drawH * 0.036 * shadowScale), 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle =
      backdrop === 'night'
        ? `rgba(2, 4, 10, ${(shadowAlpha * 1.35).toFixed(3)})`
        : `rgba(24, 18, 12, ${shadowAlpha.toFixed(3)})`;
    ctx.beginPath();
    ctx.ellipse(floorX, floorY, layout.drawW * 0.22 * shadowScale, Math.max(4, layout.drawH * 0.02 * shadowScale), 0, 0, Math.PI * 2);
    ctx.fill();

    const impactStrength = Math.max(
      0,
      Math.min(1, (rOff.dy - prevRootDy) * 14 + (prevRootDy < -0.02 && rOff.dy >= -0.01 ? 0.85 : 0))
    );
    const echoStrength = Math.max(0, Math.min(1, (prevRootDy - prev2RootDy) * 10));
    const dustPower = Math.max(impactStrength, echoStrength * 0.65);
    if (dustPower > 0.16 && liftNorm < 0.04) {
      const dustAge = impactStrength > 0.16 ? 0.25 : 0.65;
      const dustAlpha = (1 - dustAge) * Math.min(1, dustPower) * (backdrop === 'night' ? 0.38 : 0.55);
      ctx.fillStyle =
        backdrop === 'night'
          ? `rgba(245, 226, 184, ${dustAlpha.toFixed(3)})`
          : `rgba(214, 198, 170, ${dustAlpha.toFixed(3)})`;
      for (const side of [-1, 1]) {
        for (let p = 0; p < 2; p++) {
          const dx = side * layout.drawW * (0.16 + dustAge * 0.18 + p * 0.08);
          const dy = -dustAge * layout.drawH * (0.045 + p * 0.022);
          const rad = Math.max(4, layout.drawW * (0.032 + p * 0.014) * (0.7 + dustAge * 0.5));
          ctx.beginPath();
          ctx.arc(floorX + dx, floorY + dy, rad, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
    ctx.restore();
  }

  let blinkVal = 0;
  if (rig.autoBlink) {
    const blinkCycle = Math.max(20, rig.totalFrames);
    const blinkPhase = safeIdx % blinkCycle;
    if (blinkPhase === blinkCycle - 3) blinkVal = 0.62;
    else if (blinkPhase === blinkCycle - 2) blinkVal = 1.0;
    else if (blinkPhase === blinkCycle - 1) blinkVal = 0.45;
  }

  const headTopRestV = Math.max(0.03, anatomy.headCenterY - 0.13);
  let liveMouthX = layout.drawX + (rig.mouthPos?.x ?? anatomy.mouthX) * layout.drawW;
  let liveMouthY = layout.drawY + (rig.mouthPos?.y ?? anatomy.mouthY) * layout.drawH;
  let liveHeadTop: Vec2 = {
    x: layout.drawX + anatomy.headCenterX * layout.drawW,
    y: layout.drawY + headTopRestV * layout.drawH,
  };
  let liveHeadRot = 0;
  const solvedPinPositions = new Map<string, Vec2>();
  const stageTimeSec = safeIdx / Math.max(8, options?.fps ?? 12);
  const stageFloorY = layout.drawY + anatomy.groundV * layout.drawH;
  const stageWindX = 0.24 + Math.sin(stageTimeSec * 1.9) * 0.16 + sinYaw * 0.35;
  const hasAudio = Boolean(audio && !audio.muted && audio.rmsPerFrame.length > 0);
  const activeFormantViseme: VisemeId | null =
    hasAudio && audio?.visemesPerFrame && audio.visemesPerFrame.length > 0
      ? audio.visemesPerFrame[audioIdx % audio.visemesPerFrame.length]
      : null;
  const activeViseme: VisemeId = activeFormantViseme
    ? activeFormantViseme
    : hasAudio
      ? (() => {
          const mv = rmsToMouthViseme(rms, prevRms);
          return mv === 'closed' ? 'closed' : mv === 'half' ? 'EE' : mv === 'round' ? 'OO' : 'AA';
        })()
      : 'closed';
  const activeMouthOpen = hasAudio ? (activeViseme === 'closed' ? 0 : Math.max(0.35, rms * 1.2)) : 0;

  if (useStudioIK && rootPin && headPin && handLPin && handRPin && footLPin && footRPin) {
    const rootOff = effectiveOffsets[rootPin.id] ?? { dx: 0, dy: 0 };
    const headOff = effectiveOffsets[headPin.id] ?? { dx: 0, dy: 0 };
    const handLOff = effectiveOffsets[handLPin.id] ?? { dx: 0, dy: 0 };
    const rawHandROff = effectiveOffsets[handRPin.id] ?? { dx: 0, dy: 0 };
    const footLOff = effectiveOffsets[footLPin.id] ?? { dx: 0, dy: 0 };
    const footROff = effectiveOffsets[footRPin.id] ?? { dx: 0, dy: 0 };

    const skel = pack.skinnedMesh;
    // Free-hand protection: if right arm holds a rigid prop (Baron's cane) and user isn't directly
    // dragging handR, keep the prop arm grounded during dual-hand wave presets so the cane never swings overhead!
    const isDirectHandRDrag = options?.liveDragOverride?.pinId === handRPin.id;
    const isPresetOverheadWave = !isDirectHandRDrag && handLOff.dy < -0.12 && rawHandROff.dy < -0.12;
    const handROff =
      skel?.rightHasRigidProp && !skel?.leftHasRigidProp && isPresetOverheadWave
        ? { dx: rawHandROff.dx * 0.14, dy: rawHandROff.dy * 0.12 }
        : rawHandROff;

    const headRelDx = headOff.dx - rootOff.dx;
    const headRelDy = headOff.dy - rootOff.dy;
    const squashY = Math.max(0.84, Math.min(1.18, 1 - headRelDy * 1.45));
    const squashX = 1 / squashY;
    const torsoLeanRad = Math.max(-0.34, Math.min(0.34, headRelDx * 1.15));
    const headTiltRad = Math.max(-0.42, Math.min(0.42, headRelDx * 1.45));
    liveHeadRot = headTiltRad + torsoLeanRad * 0.42;

    const effectiveTurnX = Math.max(-1, Math.min(1, headRelDx * 3.5 + sinYaw * 0.88));
    const foreshortenW = Math.max(0.82, 0.84 + 0.16 * Math.abs(cosYaw));
    const actorDrawW = layout.drawW * foreshortenW;
    const actorDrawX = layout.drawX + (layout.drawW - actorDrawW) * 0.5 + sinYaw * layout.drawW * 0.015;
    const timeSec = safeIdx / Math.max(8, options?.fps ?? 12);

    const artPose: ArticulatedCartoonPose = {
      hipShiftX: rootOff.dx,
      hipLiftY: -rootOff.dy,
      squashY,
      squashX,
      torsoLeanRad,
      chestCounterRad: -torsoLeanRad * 0.25,
      headTiltRad,
      headLagY: headRelDy * 0.3,
      headTurnX: effectiveTurnX,
      leftArmAngle: 0,
      rightArmAngle: 0,
      leftArmLag: 0,
      rightArmLag: 0,
      leftLegStride: 0,
      rightLegStride: 0,
      leftFootLift: 0,
      rightFootLift: 0,
      footContact: false,
      contactSide: 0,
      mouthOpen: activeMouthOpen,
      viseme: activeViseme,
      blink: blinkVal,
      facing: 1,
      viewYawRad: yawRad,
      gestureMode: isPresetOverheadWave ? 'wave' : 'none',
      timeSec,
    };

    const hLRest =
      skel && skel.bones.length >= 17
        ? skel.bones[14].end
        : skel && skel.bones.length >= 11
          ? skel.bones[4].end
          : pack.parts.arm_l.end;
    const hRRest =
      skel && skel.bones.length >= 17
        ? skel.bones[16].end
        : skel && skel.bones.length >= 11
          ? skel.bones[6].end
          : pack.parts.arm_r.end;
    const fLRest =
      skel?.footLeft?.ball ??
      (skel && skel.bones.length >= 11 ? skel.bones[8].end : pack.parts.leg_l.end);
    const fRRest =
      skel?.footRight?.ball ??
      (skel && skel.bones.length >= 11 ? skel.bones[10].end : pack.parts.leg_r.end);

    const footLDy = Math.abs(footLOff.dy) < 0.004 && rootOff.dy > 0.008 ? 0 : footLOff.dy;
    const footRDy = Math.abs(footROff.dy) < 0.004 && rootOff.dy > 0.008 ? 0 : footROff.dy;

    const klausLight =
      Math.abs(yawDeg) > 0.5
        ? {
            lx: Math.max(-0.95, Math.min(0.95, -0.35 + sinYaw * 0.75)),
            ly: -0.58,
            rimR: backdrop === 'sunset' ? 1.0 : 0.99,
            rimG: backdrop === 'sunset' ? 0.84 : 0.95,
            rimB: backdrop === 'sunset' ? 0.69 : 0.86,
            rimStrength: backdrop === 'night' ? 0.45 : 0.24,
            shadowR: backdrop === 'night' ? 0.08 : 0.16,
            shadowG: backdrop === 'night' ? 0.12 : 0.14,
            shadowB: backdrop === 'night' ? 0.24 : 0.18,
            shadowStrength: backdrop === 'night' ? 0.34 : 0.18,
          }
        : undefined;

    const anchors = renderMultiLayerRiggedCharacter(
      ctx,
      pack,
      artPose,
      { x: actorDrawX, y: layout.drawY, w: actorDrawW, h: layout.drawH },
      {
        boilTick: Math.floor(safeIdx / 2),
        timeSec,
        yawDeg,
        nightLampPos:
          backdrop === 'night'
            ? { x: canvasW * (0.5 + sinYaw * 0.22), y: canvasH * 0.25 }
            : null,
        klausLight,
        ambientTint:
          backdrop === 'night' ? { r: 24, g: 36, b: 68, strength: 0.18 } : undefined,
        suppressCheekBlush: true,
        customMouths,
        emotion,
        ikOverrides: {
          handLeft: {
            x: actorDrawX + (hLRest.x + handLOff.dx) * actorDrawW,
            y: layout.drawY + (hLRest.y + handLOff.dy) * layout.drawH,
          },
          handRight: {
            x: actorDrawX + (hRRest.x + handROff.dx) * actorDrawW,
            y: layout.drawY + (hRRest.y + handROff.dy) * layout.drawH,
          },
          footLeft: {
            x: actorDrawX + (fLRest.x + footLOff.dx) * actorDrawW,
            y: layout.drawY + (fLRest.y + footLDy) * layout.drawH,
          },
          footRight: {
            x: actorDrawX + (fRRest.x + footROff.dx) * actorDrawW,
            y: layout.drawY + (fRRest.y + footRDy) * layout.drawH,
          },
          headOffset: {
            x: (headRelDx * 0.22 + sinYaw * 0.028) * actorDrawW,
            y: headRelDy * layout.drawH * 0.22,
          },
        },
      }
    );

    solvedPinPositions.set(rootPin.id, anchors.pelvisScreen);
    solvedPinPositions.set(headPin.id, {
      x: anchors.headTopScreen.x,
      y: anchors.headTopScreen.y + layout.drawH * 0.1,
    });
    solvedPinPositions.set(handLPin.id, anchors.handLeftScreen);
    solvedPinPositions.set(handRPin.id, anchors.handRightScreen);
    solvedPinPositions.set(footLPin.id, anchors.footLeftScreen);
    solvedPinPositions.set(footRPin.id, anchors.footRightScreen);
    liveHeadTop = anchors.headTopScreen;

    const customMouthDx = rig.mouthPos ? (rig.mouthPos.x - anatomy.mouthX) * actorDrawW : 0;
    const customMouthDy = rig.mouthPos ? (rig.mouthPos.y - anatomy.mouthY) * layout.drawH : 0;
    const ch = Math.cos(liveHeadRot);
    const sh = Math.sin(liveHeadRot);
    liveMouthX = anchors.mouthScreen.x + customMouthDx * ch - customMouthDy * sh;
    liveMouthY = anchors.mouthScreen.y + customMouthDx * sh + customMouthDy * ch;

    if (pack.autoRigReport?.secondaryChains && pack.autoRigReport.secondaryChains.length > 0) {
      const mapIkUV = (u: number, v: number): Vec2 => {
        if (skel && skel.restUV && skel.triangles && skel.triangles.length >= 3) {
          const pos = (skel as unknown as { __lastPos?: Float32Array }).__lastPos;
          if (pos && pos.length >= skel.vertexCount * 2) {
            return evalBarycentricMeshAnchor(bindBarycentricMeshAnchor(skel, u, v), pos, actorDrawW, layout.drawH);
          }
        }
        return {
          x: actorDrawX + (u + rootOff.dx) * actorDrawW,
          y: layout.drawY + (v + rootOff.dy) * layout.drawH,
        };
      };
      renderSecondaryChainsForPack(null, pack, mapIkUV, actorDrawW, layout.drawH, stageFloorY, stageTimeSec, stageWindX);
    }
  } else if (pack.silhouetteMesh) {
    // Cached Global Cholesky Geodesic ARAP Pin Solver + Barycentric Face Anchors (`0.000 px` slip!)
    const silMesh = pack.silhouetteMesh;
    const boilPhase = Math.floor(safeIdx / 2) % 3;
    const boilAmp = rig.lineBoil * 0.004;
    const arap = solveGeodesicArapMesh(silMesh, rig.pins, effectiveOffsets, layout, {
      iterations: 2,
      boilAmp,
      boilPhase,
      sourceW: pack.filledCanvas.width || rig.sourceW,
      sourceH: pack.filledCanvas.height || rig.sourceH,
    });
    const pos = arap.positions;

    // Optional 2.5D cylindrical relief parallax when yawDeg != 0 on single-angle creature/blob rigs
    if (Math.abs(yawDeg) > 0.5) {
      const midScreenX = layout.drawX + anatomy.centerX * layout.drawW;
      const foreshorten = Math.max(0.82, 0.84 + 0.16 * Math.abs(cosYaw));
      const uv = silMesh.restUV;
      for (let vi = 0; vi < silMesh.vertexCount; vi++) {
        const u = uv[vi * 2];
        const v = uv[vi * 2 + 1];
        const rNorm = Math.min(1, Math.hypot((u - anatomy.centerX) * 2.1, (v - 0.5) * 1.4));
        const domeZ = Math.sqrt(Math.max(0, 1 - rNorm * rNorm));
        const dxCenter = pos[vi * 2] - midScreenX;
        pos[vi * 2] = midScreenX + dxCenter * foreshorten + sinYaw * domeZ * layout.drawW * 0.055;
      }
    }

    const silHasFacePipeline = Boolean(
      pack.useGpuFacePipeline || pack.hasGpuFaceMorphs || silMesh.facialProfile
    );
    let silFaceOpts: Partial<RenderSkinnedMeshOptions> & {
      faceRuntime?: FaceRuntimeCpuParams | null;
    } = {};
    if (silHasFacePipeline && silMesh.facialProfile) {
      let bank = pack.faceMorphBank ?? null;
      if (!bank && (silMesh.headVertexCount ?? 0) > 0) {
        bank = _warpFaceBankCache.get(silMesh) ?? null;
        if (!bank) {
          bank = buildFaceBlendshapeBank(silMesh, {
            facialProfile: silMesh.facialProfile,
            drawW: layout.drawW,
            drawH: layout.drawH,
          });
          _warpFaceBankCache.set(silMesh, bank);
        }
      }
      let actingState = pack.facialActingState ?? _warpFaceStateCache.get(pack) ?? null;
      if (!actingState) {
        actingState = createFacialActingState();
        _warpFaceStateCache.set(pack, actingState);
      }
      evaluateFaceRuntimeStateZeroGC(
        actingState,
        {
          profile: silMesh.facialProfile,
          auxAtlas: silMesh.faceAuxAtlas ?? null,
          timeSec: stageTimeSec,
          emotion,
          viseme: activeViseme,
          mouthOpen: activeMouthOpen,
          isBilabialClosed: activeViseme === 'closed' || activeMouthOpen < 0.06,
          headYawRad: yawRad,
          collarU: anatomy.neckX,
          collarV: bank?.collarV ?? anatomy.headEndV,
          headCenterV: anatomy.headCenterY,
          headRadiusV: Math.max(0.08, Math.abs(anatomy.headEndV - anatomy.headCenterY)),
          psiEffRad: yawRad,
          rowsPerChannel: bank?.rowsPerChannel ?? 1,
          isSideProfile: Math.abs(yawDeg) >= 65,
        },
        _warpFaceFrameF32,
        _warpFaceFrameU32
      );
      silFaceOpts = {
        faceMorphBank: bank,
        faceAuxAtlas: silMesh.faceAuxAtlas ?? null,
        facialFrameData: _warpFaceFrameF32,
        faceRuntime: {
          morphWeights: _warpFaceFrameF32.subarray(0, 32),
          faceMorphBank: bank,
          cpuBasisTable: bank?.cpuBasisTable ?? null,
          faceAuxAtlas: silMesh.faceAuxAtlas ?? null,
          facialFrameBlockF32: _warpFaceFrameF32,
          facialFrameBlockU32: _warpFaceFrameU32,
          isRigidMechanical: Boolean(
            silMesh.isRigidMechanical || silMesh.facialProfile.isRigidMechanical
          ),
          isTransparentLineart: Boolean(silMesh.facialProfile.isTransparentLineart),
        },
      };
    }

    renderConformingMeshAuto(ctx, pack.filledCanvas, silMesh, pos, {
      nightHalo: false,
      klausLight:
        Math.abs(yawDeg) > 0.5 || backdrop === 'night'
          ? {
              lx: Math.max(-0.95, Math.min(0.95, -0.32 + sinYaw * 0.78)),
              ly: -0.58,
              rimR: 0.99,
              rimG: 0.94,
              rimB: 0.84,
              rimStrength: backdrop === 'night' ? 0.45 : 0.22,
              shadowR: backdrop === 'night' ? 0.08 : 0.16,
              shadowG: backdrop === 'night' ? 0.12 : 0.14,
              shadowB: backdrop === 'night' ? 0.24 : 0.18,
              shadowStrength: backdrop === 'night' ? 0.32 : 0.16,
            }
          : undefined,
      ...silFaceOpts,
    });

    if (options?.showMeshGrid) {
      ctx.save();
      ctx.strokeStyle = 'rgba(37, 99, 235, 0.28)';
      ctx.lineWidth = 1;
      const tris = silMesh.triangles;
      ctx.beginPath();
      for (let i = 0; i < tris.length; i += 3) {
        const a = tris[i] * 2;
        const b = tris[i + 1] * 2;
        const c = tris[i + 2] * 2;
        ctx.moveTo(pos[a], pos[a + 1]);
        ctx.lineTo(pos[b], pos[b + 1]);
        ctx.lineTo(pos[c], pos[c + 1]);
        ctx.lineTo(pos[a], pos[a + 1]);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Barycentric head/eye/mouth tracking directly on deformed ARAP triangles (`0.000 px` drift!)
    const evalHeadUV = (u: number, v: number): Vec2 => {
      const anc = bindBarycentricMeshAnchor(silMesh, u, v);
      return evalBarycentricMeshAnchor(anc, pos, layout.drawW, layout.drawH);
    };

    const eyeLRef = pack.eyes.found
      ? pack.eyes.left
      : { x: Math.max(0.05, anatomy.headCenterX - 0.06), y: anatomy.headCenterY };
    const eyeRRef = pack.eyes.found
      ? pack.eyes.right
      : { x: Math.min(0.95, anatomy.headCenterX + 0.06), y: anatomy.headCenterY };
    const defEyeL = evalHeadUV(eyeLRef.x, eyeLRef.y);
    const defEyeR = evalHeadUV(eyeRRef.x, eyeRRef.y);
    liveHeadRot = Math.atan2(defEyeR.y - defEyeL.y, Math.max(1e-3, defEyeR.x - defEyeL.x));

    if (!silHasFacePipeline) {
      drawCharacterFacialActing(ctx, pack, {
        blink: blinkVal,
        emotion,
        headMap: evalHeadUV,
        actorW: layout.drawW,
        headRot: liveHeadRot,
        mouthOpen: rms,
        suppressCheekBlush: true,
      });
    }

    liveHeadTop = evalHeadUV(anatomy.headCenterX, headTopRestV);

    const mouthTargetU = rig.mouthPos?.x ?? anatomy.mouthX;
    const mouthTargetV = rig.mouthPos?.y ?? anatomy.mouthY;
    const defMouth = evalHeadUV(mouthTargetU, mouthTargetV);
    liveMouthX = defMouth.x;
    liveMouthY = defMouth.y;

    for (const pin of rig.pins) {
      solvedPinPositions.set(pin.id, evalHeadUV(pin.x, pin.y));
    }

    if (pack.autoRigReport?.secondaryChains && pack.autoRigReport.secondaryChains.length > 0) {
      renderSecondaryChainsForPack(null, pack, evalHeadUV, layout.drawW, layout.drawH, stageFloorY, stageTimeSec, stageWindX);
    }
  } else {
    // Fallback Closed-Contour Gouache Elastic Grid with exact cell-triangle barycentrics
    const texSource: CanvasImageSource = pack.filledCanvas;
    const texW = pack.filledCanvas.width;
    const texH = pack.filledCanvas.height;

    const mem = typeof navigator !== 'undefined' ? (navigator as unknown as { deviceMemory?: number }).deviceMemory : 8;
    const cols = typeof mem === 'number' && mem <= 4 ? 8 : 10;
    const rows = typeof mem === 'number' && mem <= 4 ? 10 : 12;

    const verts = computeDeformedMeshGrid(
      rig.pins,
      effectiveOffsets,
      cols,
      rows,
      rig.lineBoil,
      safeIdx
    );

    if (Math.abs(yawDeg) > 0.5) {
      const foreshorten = Math.max(0.82, 0.84 + 0.16 * Math.abs(cosYaw));
      for (let i = 0; i < verts.length; i++) {
        verts[i].x = anatomy.centerX + (verts[i].x - anatomy.centerX) * foreshorten + sinYaw * 0.02;
      }
    }

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i00 = r * (cols + 1) + c;
        const i10 = i00 + 1;
        const i01 = i00 + (cols + 1);
        const i11 = i01 + 1;

        const u0 = (c / cols) * texW;
        const v0 = (r / rows) * texH;
        const u1 = ((c + 1) / cols) * texW;
        const v1 = ((r + 1) / rows) * texH;

        const p00 = verts[i00];
        const p10 = verts[i10];
        const p01 = verts[i01];
        const p11 = verts[i11];

        const x00 = layout.drawX + p00.x * layout.drawW;
        const y00 = layout.drawY + p00.y * layout.drawH;
        const x10 = layout.drawX + p10.x * layout.drawW;
        const y10 = layout.drawY + p10.y * layout.drawH;
        const x01 = layout.drawX + p01.x * layout.drawW;
        const y01 = layout.drawY + p01.y * layout.drawH;
        const x11 = layout.drawX + p11.x * layout.drawW;
        const y11 = layout.drawY + p11.y * layout.drawH;

        drawTexturedTriangle(ctx, texSource, u0, v0, u1, v0, u1, v1, x00, y00, x10, y10, x11, y11);
        drawTexturedTriangle(ctx, texSource, u0, v0, u1, v1, u0, v1, x00, y00, x11, y11, x01, y01);
      }
    }

    if (options?.showMeshGrid) {
      ctx.save();
      ctx.strokeStyle = 'rgba(37, 99, 235, 0.24)';
      ctx.lineWidth = 1;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const i00 = r * (cols + 1) + c;
          const p00 = verts[i00];
          const p10 = verts[i00 + 1];
          const p01 = verts[i00 + cols + 1];
          ctx.beginPath();
          ctx.moveTo(layout.drawX + p00.x * layout.drawW, layout.drawY + p00.y * layout.drawH);
          ctx.lineTo(layout.drawX + p10.x * layout.drawW, layout.drawY + p10.y * layout.drawH);
          ctx.moveTo(layout.drawX + p00.x * layout.drawW, layout.drawY + p00.y * layout.drawH);
          ctx.lineTo(layout.drawX + p01.x * layout.drawW, layout.drawY + p01.y * layout.drawH);
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    const evalGridUV = (u: number, v: number): Vec2 =>
      evalGridBarycentricScreen(u, v, verts, cols, rows, layout);

    const gEyeL = evalGridUV(Math.max(0.05, anatomy.headCenterX - 0.06), anatomy.headCenterY);
    const gEyeR = evalGridUV(Math.min(0.95, anatomy.headCenterX + 0.06), anatomy.headCenterY);
    liveHeadRot = Math.atan2(gEyeR.y - gEyeL.y, Math.max(1e-3, gEyeR.x - gEyeL.x));

    if (!(pack.useGpuFacePipeline || pack.hasGpuFaceMorphs || pack.skinnedMesh?.facialProfile)) {
      drawCharacterFacialActing(ctx, pack, {
        blink: blinkVal,
        emotion,
        headMap: evalGridUV,
        actorW: layout.drawW,
        headRot: liveHeadRot,
        mouthOpen: rms,
        suppressCheekBlush: true,
      });
    }

    liveHeadTop = evalGridUV(anatomy.headCenterX, headTopRestV);
    if (rig.mouthPos) {
      const gMouth = evalGridUV(rig.mouthPos.x, rig.mouthPos.y);
      liveMouthX = gMouth.x;
      liveMouthY = gMouth.y;
    }

    if (pack.autoRigReport?.secondaryChains && pack.autoRigReport.secondaryChains.length > 0) {
      renderSecondaryChainsForPack(null, pack, evalGridUV, layout.drawW, layout.drawH, stageFloorY, stageTimeSec, stageWindX);
    }
  }

  // Expressive anime surprise sparks above head when emotion === 'surprised'
  if (emotion === 'surprised') {
    ctx.save();
    ctx.strokeStyle = '#E54D2E';
    ctx.lineWidth = Math.max(2.4, layout.drawW * 0.014);
    ctx.lineCap = 'round';
    for (const ang of [-2.15, -1.57, -0.99]) {
      const r1 = layout.drawH * 0.045;
      const r2 = layout.drawH * 0.105;
      ctx.beginPath();
      ctx.moveTo(liveHeadTop.x + Math.cos(ang) * r1, liveHeadTop.y + Math.sin(ang) * r1 - 4);
      ctx.lineTo(liveHeadTop.x + Math.cos(ang) * r2, liveHeadTop.y + Math.sin(ang) * r2 - 4);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Legacy cutout/grid lip-sync mouth fallback (0 sticker calls when conforming mesh / GPU face pipeline is active!)
  const hasConformingFacePipeline = Boolean(
    pack.useGpuFacePipeline ||
      pack.hasGpuFaceMorphs ||
      (useStudioIK && pack.skinnedMesh) ||
      (!useStudioIK && pack.silhouetteMesh && pack.silhouetteMesh.facialProfile)
  );
  if (rig.mouthPos) {
    const mSize = Math.max(16, (rig.mouthPos.scale || 1) * layout.drawW * 0.095);
    if (!hasConformingFacePipeline && (hasAudio || customMouths?.closed)) {
      const mouthScale = Math.max(0.65, Math.min(1.65, (rig.mouthPos.scale || 1) * (layout.drawW / 245)));
      if (activeViseme !== 'closed' || customMouths?.closed) {
        dispatchLegacyPuppetMouthActing(ctx, {
          x: liveMouthX,
          y: liveMouthY,
          scale: mouthScale,
          viseme: activeViseme,
          mouthOpen: activeMouthOpen,
          tiltRad: liveHeadRot,
          maskUnderlayColor: pack.faceFillColor,
          hasDrawnMouth: pack.hasDrawnMouth,
          customMouths,
          inkColor: pack.inkColor,
          emotion,
        });
      }
    }

    if (options?.showMouthMarker) {
      ctx.save();
      ctx.strokeStyle = '#D99B26';
      ctx.lineWidth = 2.2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.arc(liveMouthX, liveMouthY, Math.max(18, mSize * 0.65), 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }
  }

  if (options?.outPinPositions) {
    options.outPinPositions.clear();
    for (const pin of rig.pins) {
      const off = effectiveOffsets[pin.id] ?? { dx: 0, dy: 0 };
      const solved = solvedPinPositions.get(pin.id);
      if (solved) {
        options.outPinPositions.set(pin.id, solved);
      } else {
        options.outPinPositions.set(pin.id, {
          x: layout.drawX + (pin.x + off.dx) * layout.drawW,
          y: layout.drawY + (pin.y + off.dy) * layout.drawH,
        });
      }
    }
  }

  if (options?.showPins) {
    const getPinVisualPos = (pin: MeshPin): { x: number; y: number; rawX: number; rawY: number } => {
      const off = effectiveOffsets[pin.id] ?? { dx: 0, dy: 0 };
      const rawX = layout.drawX + (pin.x + off.dx) * layout.drawW;
      const rawY = layout.drawY + (pin.y + off.dy) * layout.drawH;
      const solved = solvedPinPositions.get(pin.id);
      return solved ? { x: solved.x, y: solved.y, rawX, rawY } : { x: rawX, y: rawY, rawX, rawY };
    };

    const rootVisualPin = rig.pins.find((p) => p.role === 'root') ?? rig.pins[0];
    if (rootVisualPin) {
      const rp = getPinVisualPos(rootVisualPin);
      ctx.save();
      ctx.strokeStyle = 'rgba(217, 155, 38, 0.55)';
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      for (const pin of rig.pins) {
        if (pin.id === rootVisualPin.id) continue;
        const pp = getPinVisualPos(pin);
        ctx.beginPath();
        ctx.moveTo(rp.x, rp.y);
        ctx.lineTo(pp.x, pp.y);
        ctx.stroke();
      }
      ctx.restore();
    }

    for (const pin of rig.pins) {
      const pp = getPinVisualPos(pin);
      const px = pp.x;
      const py = pp.y;
      const isSelected = pin.id === options.selectedPinId;

      ctx.save();
      if (isSelected && Math.hypot(pp.rawX - px, pp.rawY - py) > 16) {
        ctx.strokeStyle = 'rgba(229, 77, 46, 0.55)';
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.lineTo(pp.rawX, pp.rawY);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      if (isSelected) {
        ctx.strokeStyle = options.isRecording ? '#EF4444' : '#E54D2E';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(px, py, 16, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.fillStyle =
        pin.role === 'root' ? '#D99B26' : isSelected ? '#E54D2E' : '#2563EB';
      ctx.beginPath();
      ctx.arc(px, py, isSelected ? 10 : 8, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 2.5;
      ctx.stroke();

      ctx.font = 'bold 11px "JetBrains Mono", monospace';
      const activeLocale: StudioLocale = typeof document !== 'undefined' && document.documentElement.lang === 'en' ? 'en' : 'tr';
      const dispPinLabel = localizePinOrPartLabel(pin.label, activeLocale);
      const labelW = ctx.measureText(dispPinLabel).width + 10;
      ctx.fillStyle = 'rgba(22, 21, 19, 0.84)';
      ctx.beginPath();
      ctx.roundRect(px - labelW / 2, py + 13, labelW, 18, 5);
      ctx.fill();
      ctx.fillStyle = '#F7F3E9';
      ctx.textAlign = 'center';
      ctx.fillText(dispPinLabel, px, py + 26);
      ctx.restore();
    }
  }
}

/**
 * 1-Click Studio-Quality Motion Presets (Disney 12 Principles + Richard Williams Curves).
 * Features anticipation, volume preservation, passing-pose foot arcs, outer-elbow wave corridor,
 * creature-class kinematics (quadruped/avian/aquatic/serpentine/biped_tailed/amorphous),
 * and overlapping follow-through for `tail` & `custom` secondary pins!
 */
export function generateMeshPresetFrames(
  pins: MeshPin[],
  totalFrames: number,
  preset: MeshPresetId,
  creatureClass?: UniversalCreatureClass
): MeshFrameOffsets[] {
  const N = Math.max(8, totalFrames);
  const out: MeshFrameOffsets[] = [];
  const cls: UniversalCreatureClass = creatureClass ?? 'humanoid';
  const customPins = pins.filter((p) => p.role === 'custom');

  for (let f = 0; f < N; f++) {
    const u = f / N;
    const phase = u * Math.PI * 2;
    const offsets: MeshFrameOffsets = {};

    for (const p of pins) {
      let dx = 0;
      let dy = 0;
      const customIdx = p.role === 'custom' ? Math.max(0, customPins.indexOf(p)) : 0;
      const customLag = 0.75 + customIdx * 0.55;

      if (cls === 'quadruped') {
        const ant = u < 0.16 ? easeOutCubic(u / 0.16) : 0;
        if (preset === 'breathe') {
          const b = organicBreathCurve(u) - 0.5;
          const bLag = organicBreathCurve((u - 0.16 + 1) % 1) - 0.5;
          if (p.role === 'root') dy = -0.018 * b;
          else if (p.role === 'head') {
            dy = -0.022 * bLag;
            dx = 0.006 * Math.sin(phase);
          } else if (p.role === 'tail') {
            dx = 0.028 * Math.sin(phase - 0.8);
            dy = -0.024 * Math.cos(phase - 0.8);
          } else if (p.role === 'custom') {
            dx = 0.014 * Math.sin(phase - customLag);
            dy = -0.016 * bLag;
          }
        } else if (preset === 'bounce') {
          let lift = 0;
          let squash = 0;
          if (u < 0.2) {
            const k = easeOutCubic(u / 0.2);
            squash = k * 0.9;
            lift = k * 0.045;
          } else if (u < 0.72) {
            const k = (u - 0.2) / 0.52;
            lift = -4 * k * (1 - k) * 0.135;
          } else {
            const k = (u - 0.72) / 0.28;
            const damp = Math.exp(-k * 4.2) * Math.sin(k * Math.PI * 2.0);
            squash = Math.max(0, damp);
            lift = damp * 0.048;
          }
          if (p.role === 'root') dy = lift;
          else if (p.role === 'head') {
            dy = lift - 0.018 * Math.sin(phase);
            dx = 0.012 * Math.sin(phase);
          } else if (p.role === 'hand-l' || p.role === 'hand-r') {
            const side = p.role === 'hand-l' ? -1 : 1;
            dx = side * squash * 0.024;
            dy = lift * 0.78 - (u >= 0.2 && u < 0.72 ? 0.025 : 0);
          } else if (p.role === 'foot-l' || p.role === 'foot-r') {
            const side = p.role === 'foot-l' ? -1 : 1;
            dx = side * squash * 0.024;
            dy = lift * 0.72;
          } else if (p.role === 'tail') {
            dx = -0.04 * Math.sin(phase - 0.7);
            dy = lift * 0.65 - 0.032 * Math.cos(phase - 0.7);
          } else if (p.role === 'custom') {
            dx = 0.022 * Math.sin(phase - customLag);
            dy = lift * 0.85;
          }
        } else if (preset === 'walk') {
          // 4-beat diagonal trot: front-L + back-R share phase u; front-R + back-L share u+0.5
          const diagA = evalWilliamsLeg(u);
          const diagB = evalWilliamsLeg((u + 0.5) % 1);
          const { hipY } = evalWilliamsHipBounce(u);
          const { hipY: headLagHip } = evalWilliamsHipBounce((u - 0.18 + 1) % 1);
          const bob = -hipY * 0.028;
          if (p.role === 'root') {
            dx = Math.sin(phase) * 0.014;
            dy = bob;
          } else if (p.role === 'head') {
            dx = 0.018 * Math.cos(phase - 0.45);
            dy = -headLagHip * 0.032;
          } else if (p.role === 'hand-l') {
            dx = diagA.stride * 0.068;
            dy = -diagA.lift * 0.046;
          } else if (p.role === 'foot-r') {
            dx = diagA.stride * 0.064;
            dy = -diagA.lift * 0.044;
          } else if (p.role === 'hand-r') {
            dx = diagB.stride * 0.068;
            dy = -diagB.lift * 0.046;
          } else if (p.role === 'foot-l') {
            dx = diagB.stride * 0.064;
            dy = -diagB.lift * 0.044;
          } else if (p.role === 'tail') {
            dx = -0.042 * Math.sin(phase - 0.85);
            dy = bob - 0.024 * Math.cos(phase - 0.85);
          } else if (p.role === 'custom') {
            dx = 0.022 * Math.sin(phase - customLag);
            dy = bob;
          }
        } else if (preset === 'wave') {
          const wave = Math.sin(phase * 2);
          if (p.role === 'root') {
            dx = -0.025;
            dy = -0.012 * Math.sin(phase);
          } else if (p.role === 'head') {
            dx = 0.024 * Math.sin(phase - 0.3);
            dy = -0.028;
          } else if (p.role === 'hand-r') {
            dx = 0.095 + wave * 0.042;
            dy = -0.145 + Math.cos(phase * 2 - 0.5) * 0.03;
          } else if (p.role === 'hand-l') {
            dx = -0.015;
            dy = 0.01;
          } else if (p.role === 'tail') {
            dx = -0.05 * Math.sin(phase * 2 - 0.6);
            dy = -0.032;
          } else if (p.role === 'custom') {
            dx = 0.02 * Math.sin(phase - customLag);
            dy = -0.015;
          }
        } else if (preset === 'dance') {
          const sway = Math.sin(phase);
          const tapA = Math.max(0, Math.sin(phase * 2));
          const tapB = Math.max(0, -Math.sin(phase * 2));
          if (p.role === 'root') {
            dx = sway * 0.038;
            dy = Math.abs(Math.sin(phase * 2)) * 0.026 - 0.01;
          } else if (p.role === 'head') {
            dx = sway * 0.026;
            dy = Math.sin(phase * 2 - 0.5) * 0.024;
          } else if (p.role === 'hand-l') {
            dy = -tapA * 0.055;
            dx = -tapA * 0.022;
          } else if (p.role === 'hand-r') {
            dy = -tapB * 0.055;
            dx = tapB * 0.022;
          } else if (p.role === 'tail') {
            dx = -sway * 0.068;
            dy = -0.032 * Math.abs(sway);
          } else if (p.role === 'custom') {
            dx = -sway * 0.032;
            dy = Math.sin(phase - customLag) * 0.018;
          }
        } else if (preset === 'stretch') {
          const arch = Math.sin(u * Math.PI) * (1 - ant * 0.2);
          if (p.role === 'root') dy = 0.042 * arch;
          else if (p.role === 'head') {
            dx = 0.045 * arch;
            dy = -0.035 * arch;
          } else if (p.role === 'hand-l' || p.role === 'hand-r') {
            dx = 0.058 * arch;
            dy = 0.014 * arch;
          } else if (p.role === 'tail') {
            dx = -0.045 * arch;
            dy = -0.052 * arch;
          } else if (p.role === 'custom') {
            dx = 0.015 * arch;
            dy = -0.024 * arch;
          }
        }
      } else if (cls === 'avian_winged') {
        const flap = Math.sin(phase);
        const flapLag = Math.sin(phase - 0.45);
        if (preset === 'breathe') {
          const b = organicBreathCurve(u) - 0.5;
          if (p.role === 'root') dy = -0.016 * b;
          else if (p.role === 'head') dy = -0.024 * (organicBreathCurve((u - 0.15 + 1) % 1) - 0.5);
          else if (p.role === 'hand-l') {
            dx = -0.022 * b;
            dy = -0.028 * b;
          } else if (p.role === 'hand-r') {
            dx = 0.022 * b;
            dy = -0.028 * b;
          } else if (p.role === 'tail') {
            dy = 0.022 * b;
            dx = 0.016 * Math.sin(phase);
          } else if (p.role === 'custom') {
            dy = -0.015 * b;
          }
        } else if (preset === 'bounce' || preset === 'walk') {
          const amp = preset === 'bounce' ? 1.18 : 0.92;
          const lift = -flap * 0.048 * amp;
          if (p.role === 'root') dy = lift;
          else if (p.role === 'head') {
            dy = lift * 0.85 - 0.012 * flapLag;
            dx = 0.012 * Math.cos(phase);
          } else if (p.role === 'hand-l') {
            dx = -0.042 * Math.cos(phase);
            dy = flapLag * 0.145 * amp;
          } else if (p.role === 'hand-r') {
            dx = 0.042 * Math.cos(phase);
            dy = flapLag * 0.145 * amp;
          } else if (p.role === 'foot-l' || p.role === 'foot-r') {
            dy = Math.min(0.02, lift * 0.65 - 0.025 * Math.max(0, flap));
          } else if (p.role === 'tail') {
            dy = -flapLag * 0.042;
            dx = 0.024 * Math.sin(phase - 0.8);
          } else if (p.role === 'custom') {
            dy = lift * 0.7;
          }
        } else if (preset === 'wave') {
          const w = Math.sin(phase * 2);
          if (p.role === 'root') dy = -0.02 * Math.sin(phase);
          else if (p.role === 'head') dx = 0.022 * Math.sin(phase - 0.35);
          else if (p.role === 'hand-l') {
            dx = -0.085 - w * 0.035;
            dy = -0.145 + Math.cos(phase * 2) * 0.048;
          } else if (p.role === 'hand-r') {
            dx = 0.085 + w * 0.035;
            dy = -0.145 + Math.cos(phase * 2) * 0.048;
          } else if (p.role === 'tail') {
            dx = 0.032 * Math.sin(phase - 0.7);
          } else if (p.role === 'custom') {
            dx = 0.022 * Math.sin(phase - customLag);
            dy = -0.024 * Math.cos(phase - customLag);
          }
        } else if (preset === 'dance') {
          const sway = Math.sin(phase);
          if (p.role === 'root') {
            dx = sway * 0.032;
            dy = -Math.abs(Math.cos(phase)) * 0.025;
          } else if (p.role === 'head') {
            dx = -sway * 0.022;
            dy = Math.sin(phase * 2) * 0.022;
          } else if (p.role === 'hand-l') {
            dy = -0.06 + Math.sin(phase - 0.4) * 0.095;
            dx = -0.032 * Math.cos(phase);
          } else if (p.role === 'hand-r') {
            dy = -0.06 - Math.sin(phase - 0.4) * 0.095;
            dx = 0.032 * Math.cos(phase);
          } else if (p.role === 'tail') {
            dx = -sway * 0.048;
            dy = Math.cos(phase * 2) * 0.022;
          } else if (p.role === 'custom') {
            dx = -sway * 0.032;
            dy = Math.sin(phase * 2 - customLag) * 0.022;
          }
        } else if (preset === 'stretch') {
          const el = Math.sin(u * Math.PI * 2) * Math.exp(-u * 1.4);
          if (p.role === 'head') dy = -0.065 * el;
          else if (p.role === 'hand-l') {
            dx = -0.095 * el;
            dy = -0.065 * el;
          } else if (p.role === 'hand-r') {
            dx = 0.095 * el;
            dy = -0.065 * el;
          } else if (p.role === 'tail') {
            dy = 0.05 * el;
          } else if (p.role === 'custom') {
            dx = 0.024 * el;
            dy = -0.038 * el;
          }
        }
      } else if (cls === 'aquatic_fish') {
        const swimAmp = preset === 'breathe' ? 0.45 : preset === 'bounce' ? 1.15 : 1.0;
        const speedMul = preset === 'dance' || preset === 'wave' ? 2 : 1;
        const ph = phase * speedMul;
        if (p.role === 'head') {
          dy = 0.022 * swimAmp * Math.sin(ph);
          dx = 0.012 * swimAmp * Math.cos(ph);
        } else if (p.role === 'root') {
          dy = -0.026 * swimAmp * Math.sin(ph - 0.75) + (preset === 'bounce' ? -Math.abs(Math.sin(phase)) * 0.065 : 0);
          dx = 0.01 * swimAmp * Math.sin(ph);
        } else if (p.role === 'hand-l') {
          dy = 0.038 * swimAmp * Math.sin(ph - 1.1);
          dx = -0.028 * swimAmp * Math.cos(ph - 1.1);
        } else if (p.role === 'hand-r') {
          dy = -0.034 * swimAmp * Math.sin(ph - 1.1);
          dx = -0.022 * swimAmp * Math.cos(ph - 1.1);
        } else if (p.role === 'tail') {
          dy = 0.072 * swimAmp * Math.sin(ph - 2.05);
          dx = -0.032 * swimAmp * Math.abs(Math.sin(ph - 2.05));
        } else if (p.role === 'custom') {
          dy = 0.044 * swimAmp * Math.sin(ph - customLag);
          dx = 0.014 * swimAmp * Math.cos(ph - customLag);
        }
      } else if (cls === 'serpentine_tentacle') {
        const freq = preset === 'dance' || preset === 'wave' ? 2 : 1;
        const amp = preset === 'breathe' ? 0.52 : preset === 'stretch' ? 1.25 : 1.0;
        const ph = phase * freq;
        const orderLag =
          p.role === 'head' ? 0 : p.role === 'root' ? 1.0 : p.role === 'custom' ? 2.0 + customIdx * 0.8 : 3.2;
        const roleGain = p.role === 'head' ? 0.55 : p.role === 'root' ? 0.82 : p.role === 'custom' ? 1.05 : 1.32;
        dy = 0.054 * amp * roleGain * Math.sin(ph - orderLag);
        dx = 0.028 * amp * roleGain * Math.cos(ph - orderLag * 0.85);
        if (preset === 'bounce') {
          dy -= Math.abs(Math.sin(phase)) * 0.058 * (p.role === 'head' ? 1.2 : 0.8);
        }
      } else if (cls === 'biped_tailed') {
        if (preset === 'breathe') {
          const b = organicBreathCurve(u) - 0.5;
          const bLag = organicBreathCurve((u - 0.16 + 1) % 1) - 0.5;
          if (p.role === 'head') dy = -0.026 * bLag;
          else if (p.role === 'root') dy = -0.016 * b;
          else if (p.role === 'tail') {
            dx = 0.036 * Math.sin(phase - 0.75);
            dy = -0.024 * bLag;
          } else if (p.role === 'custom') {
            dx = 0.018 * Math.sin(phase - customLag);
            dy = -0.016 * bLag;
          }
        } else if (preset === 'bounce') {
          let lift = 0;
          let squash = 0;
          if (u < 0.2) {
            const k = easeOutCubic(u / 0.2);
            squash = k * 0.9;
            lift = k * 0.048;
          } else if (u < 0.72) {
            const k = (u - 0.2) / 0.52;
            lift = -4 * k * (1 - k) * 0.14;
          } else {
            const k = (u - 0.72) / 0.28;
            const damp = Math.exp(-k * 4.2) * Math.sin(k * Math.PI * 2.0);
            squash = Math.max(0, damp);
            lift = damp * 0.05;
          }
          if (p.role === 'root') dy = lift;
          else if (p.role === 'head') dy = lift - 0.015 * Math.sin(phase);
          else if (p.role === 'hand-l') {
            dx = -squash * 0.036;
            dy = lift + 0.02 * Math.sin(phase - 0.4);
          } else if (p.role === 'hand-r') {
            dx = squash * 0.036;
            dy = lift + 0.02 * Math.sin(phase - 0.4);
          } else if (p.role === 'foot-l' || p.role === 'foot-r') {
            dy = Math.min(0, lift * 0.6);
          } else if (p.role === 'tail') {
            dx = -0.042 * Math.sin(phase - 0.8);
            dy = lift * 0.6 - 0.038 * Math.cos(phase - 0.8);
          } else if (p.role === 'custom') {
            dy = lift * 0.8;
          }
        } else if (preset === 'walk') {
          const leftLeg = evalWilliamsLeg(u);
          const rightLeg = evalWilliamsLeg((u + 0.5) % 1);
          const { hipY } = evalWilliamsHipBounce(u);
          const bob = -hipY * 0.034;
          const armPhase = Math.cos(((u - 0.12 + 1) % 1) * Math.PI * 2);
          if (p.role === 'root') {
            dx = Math.sin(phase) * 0.022;
            dy = bob;
          } else if (p.role === 'head') {
            dx = Math.sin(phase) * 0.018 + 0.014 * Math.cos(phase - 0.45);
            dy = bob * 1.12;
          } else if (p.role === 'foot-l') {
            dx = leftLeg.stride * 0.072;
            dy = -leftLeg.lift * 0.052;
          } else if (p.role === 'foot-r') {
            dx = rightLeg.stride * 0.072;
            dy = -rightLeg.lift * 0.052;
          } else if (p.role === 'hand-l') {
            dx = -armPhase * 0.045;
            dy = bob - Math.abs(armPhase) * 0.018;
          } else if (p.role === 'hand-r') {
            dx = armPhase * 0.045;
            dy = bob - Math.abs(armPhase) * 0.018;
          } else if (p.role === 'tail') {
            dx = -Math.sin(phase - 0.75) * 0.068;
            dy = bob - Math.cos(phase - 0.75) * 0.032;
          } else if (p.role === 'custom') {
            dx = -Math.sin(phase - customLag) * 0.03;
            dy = bob;
          }
        } else if (preset === 'wave') {
          const w = Math.sin(phase * 2);
          if (p.role === 'root') dx = -0.016 + Math.sin(phase) * 0.016;
          else if (p.role === 'head') dx = 0.022 * Math.sin(phase - 0.3);
          else if (p.role === 'hand-r') {
            dx = 0.14 + w * 0.036;
            dy = -0.15 + Math.cos(phase * 2 - 0.5) * 0.03;
          } else if (p.role === 'hand-l') {
            dx = -0.12 - w * 0.028;
            dy = -0.12;
          } else if (p.role === 'tail') {
            dx = -0.052 * Math.sin(phase - 0.65);
            dy = -0.022 * Math.cos(phase - 0.65);
          } else if (p.role === 'custom') {
            dx = -0.026 * Math.sin(phase - customLag);
            dy = -0.02 * Math.cos(phase - customLag);
          }
        } else if (preset === 'dance') {
          const sway = Math.sin(phase);
          const dip = Math.pow(Math.abs(sway), 1.3);
          if (p.role === 'root') {
            dx = sway * 0.042;
            dy = dip * 0.03 - 0.01;
          } else if (p.role === 'head') {
            dx = sway * 0.024;
            dy = dip * 0.032 - 0.012;
          } else if (p.role === 'hand-l') {
            dx = -0.03 + Math.sin(phase - 0.6) * 0.04;
            dy = -0.045 + Math.sin(phase * 2) * 0.04;
          } else if (p.role === 'hand-r') {
            dx = 0.03 + Math.sin(phase - 0.6) * 0.04;
            dy = -0.045 - Math.sin(phase * 2) * 0.04;
          } else if (p.role === 'tail') {
            dx = -sway * 0.072;
            dy = -0.03 * Math.cos(phase - 0.7);
          } else if (p.role === 'foot-l') {
            dy = -Math.pow(Math.max(0, sway), 1.6) * 0.038;
          } else if (p.role === 'foot-r') {
            dy = -Math.pow(Math.max(0, -sway), 1.6) * 0.038;
          } else if (p.role === 'custom') {
            dx = -sway * 0.038;
            dy = Math.sin(phase * 2 - customLag) * 0.022;
          }
        } else if (preset === 'stretch') {
          const elastic = Math.sin(u * Math.PI * 3.0) * Math.exp(-u * 2.1);
          if (p.role === 'head') dy = -0.095 * elastic;
          else if (p.role === 'root') dy = -0.038 * elastic;
          else if (p.role === 'tail') {
            dx = -0.055 * elastic;
            dy = -0.045 * elastic;
          } else if (p.role === 'custom') {
            dx = -0.028 * elastic;
            dy = -0.038 * elastic;
          }
        }
      } else if (cls === 'amorphous_vehicle') {
        const hover = Math.sin(phase);
        const squash = Math.cos(phase * 2);
        if (preset === 'breathe') {
          const b = organicBreathCurve(u) - 0.5;
          if (p.role === 'head') dy = -0.032 * b;
          else if (p.role === 'root') dy = -0.018 * b;
          else if (p.role === 'foot-l' || p.role === 'hand-l') dx = -0.022 * b;
          else if (p.role === 'foot-r' || p.role === 'hand-r') dx = 0.022 * b;
          else if (p.role === 'custom') dy = -0.02 * b;
        } else if (preset === 'bounce' || preset === 'walk') {
          const arc = Math.abs(hover);
          if (p.role === 'root') {
            dy = -arc * 0.095 + 0.024;
            dx = preset === 'walk' ? Math.sin(phase) * 0.032 : 0;
          } else if (p.role === 'head') {
            dy = -arc * 0.115 + 0.018;
            dx = Math.sin(phase - 0.4) * 0.024;
          } else if (p.role === 'foot-l' || p.role === 'hand-l') {
            dx = -squash * 0.034;
            dy = -arc * 0.065;
          } else if (p.role === 'foot-r' || p.role === 'hand-r') {
            dx = squash * 0.034;
            dy = -arc * 0.065;
          } else {
            dy = -arc * 0.085;
          }
        } else {
          const el = preset === 'stretch' ? Math.sin(u * Math.PI * 3.0) * Math.exp(-u * 2.1) : Math.sin(phase);
          if (p.role === 'head') {
            dx = 0.032 * el;
            dy = -0.075 * el;
          } else if (p.role === 'root') {
            dx = 0.02 * el;
            dy = -0.032 * el;
          } else if (p.role === 'foot-l' || p.role === 'hand-l') {
            dx = -0.042 * el;
            dy = 0.018 * el;
          } else if (p.role === 'foot-r' || p.role === 'hand-r') {
            dx = 0.042 * el;
            dy = 0.018 * el;
          } else if (p.role === 'custom' || p.role === 'tail') {
            dx = 0.036 * Math.sin(phase - customLag);
            dy = -0.032 * el;
          }
        }
      } else {
        // Canonical humanoid (with secondary tail & custom pin support across all 6 presets)
        if (preset === 'breathe') {
          const b = organicBreathCurve(u) - 0.5;
          const bLag = organicBreathCurve((u - 0.14 + 1) % 1) - 0.5;
          const bHead = organicBreathCurve((u - 0.18 + 1) % 1) - 0.5;
          if (p.role === 'head') {
            dy = -0.026 * bHead;
            dx = 0.008 * Math.sin(phase);
          } else if (p.role === 'root') {
            dy = -0.015 * b;
          } else if (p.role === 'hand-l') {
            dx = -0.018 * b;
            dy = -0.016 * bLag;
          } else if (p.role === 'hand-r') {
            dx = 0.018 * b;
            dy = -0.016 * bLag;
          } else if (p.role === 'tail') {
            dx = 0.032 * Math.sin(phase - 0.75);
            dy = -0.02 * bLag;
          } else if (p.role === 'custom') {
            dx = 0.016 * Math.sin(phase - customLag);
            dy = -0.018 * bLag;
          }
        } else if (preset === 'bounce') {
          let lift = 0;
          let squash = 0;
          let stretch = 0;
          let armDy = 0;
          let headLag = 0;

          if (u < 0.2) {
            const k = easeOutCubic(u / 0.2);
            squash = k * 0.9;
            lift = k * 0.048;
            armDy = k * 0.045;
          } else if (u < 0.72) {
            const k = (u - 0.2) / 0.52;
            const arc = 4 * k * (1 - k);
            // Calibrated jump apex so hats/horns retain >= 2 px top margin with 17% stage headroom
            lift = -arc * 0.148;
            stretch = Math.abs(k - 0.5) * 1.25;
            armDy = -arc * 0.065 - 0.022;
            headLag = k < 0.5 ? 0.016 : -0.012;
          } else {
            const k = (u - 0.72) / 0.28;
            const damp = Math.exp(-k * 4.2) * Math.sin(k * Math.PI * 2.0);
            squash = Math.max(0, damp);
            lift = damp * 0.052;
            headLag = Math.sin(Math.min(1, k * 1.35) * Math.PI) * 0.024;
            armDy = damp * 0.038;
          }

          if (p.role === 'head') {
            dy = lift - stretch * 0.018 + headLag;
          } else if (p.role === 'root') {
            dy = lift;
          } else if (p.role === 'hand-l') {
            dx = -squash * 0.052 + stretch * 0.018;
            dy = lift + armDy;
          } else if (p.role === 'hand-r') {
            dx = squash * 0.052 - stretch * 0.018;
            dy = lift + armDy;
          } else if (p.role === 'foot-l') {
            dx = -squash * 0.036;
            dy = Math.min(0, lift * 0.62);
          } else if (p.role === 'foot-r') {
            dx = squash * 0.036;
            dy = Math.min(0, lift * 0.62);
          } else if (p.role === 'tail') {
            dx = -0.032 * Math.sin(phase - 0.7);
            dy = lift * 0.8 + headLag * 0.7;
          } else {
            dx = 0.014 * Math.sin(phase - customLag);
            dy = lift + headLag * 0.5;
          }
        } else if (preset === 'walk') {
          const leftLeg = evalWilliamsLeg(u);
          const rightLeg = evalWilliamsLeg((u + 0.5) % 1);
          const { hipY } = evalWilliamsHipBounce(u);
          const { hipY: delayedHipY } = evalWilliamsHipBounce((u - 0.16 + 1) % 1);
          const armPhase = Math.cos(((u - 0.12 + 1) % 1) * Math.PI * 2);

          const bob = -hipY * 0.034;
          const headBob = -delayedHipY * 0.038;
          const lateralShift = Math.sin(phase) * 0.02;

          if (p.role === 'root') {
            dy = bob;
            dx = lateralShift;
          } else if (p.role === 'head') {
            dy = headBob;
            dx = lateralShift * 0.65 + Math.cos(phase - 0.4) * 0.012;
          } else if (p.role === 'foot-l') {
            dx = leftLeg.stride * 0.072;
            dy = -leftLeg.lift * 0.052;
          } else if (p.role === 'foot-r') {
            dx = rightLeg.stride * 0.072;
            dy = -rightLeg.lift * 0.052;
          } else if (p.role === 'hand-l') {
            dx = -armPhase * 0.068;
            dy = bob - Math.abs(armPhase) * 0.022;
          } else if (p.role === 'hand-r') {
            dx = armPhase * 0.068;
            dy = bob - Math.abs(armPhase) * 0.022;
          } else if (p.role === 'tail') {
            dx = -Math.sin(phase - 0.6) * 0.055;
            dy = headBob;
          } else if (p.role === 'custom') {
            dx = -Math.sin(phase - customLag) * 0.028;
            dy = headBob * 0.85;
          }
        } else if (preset === 'wave') {
          // Outer-lateral wave corridor (dx <= -0.15 on hand-l, dx >= +0.14 on hand-r) so arm never crosses over face!
          const shift = Math.sin(phase) * 0.022;
          const waveX = Math.sin(phase * 2);
          const waveY = Math.cos(phase * 2 - 0.55);
          if (p.role === 'root') {
            dx = -0.018 + shift * 0.5;
            dy = -Math.abs(Math.sin(phase)) * 0.012;
          } else if (p.role === 'hand-l') {
            dx = -0.195 + waveX * 0.042;
            dy = -0.22 + waveY * 0.035;
          } else if (p.role === 'hand-r') {
            dx = 0.185 + waveX * 0.042;
            dy = -0.195 + waveY * 0.032;
          } else if (p.role === 'head') {
            dx = 0.02 * Math.sin(phase - 0.35);
            dy = -0.014 * Math.cos(phase - 0.35);
          } else if (p.role === 'tail') {
            dx = -0.038 * Math.sin(phase - 0.65);
            dy = -0.012 * Math.cos(phase - 0.65);
          } else if (p.role === 'custom') {
            dx = 0.018 * Math.sin(phase - customLag);
            dy = -0.012 * Math.cos(phase - customLag);
          }
        } else if (preset === 'dance') {
          const sway = Math.sin(phase);
          const armLag = Math.sin(phase - 0.72);
          const headLag = Math.sin(phase - 1.0);
          const kneeDip = Math.pow(Math.abs(Math.sin(phase)), 1.35);

          if (p.role === 'root') {
            dx = sway * 0.048;
            dy = kneeDip * 0.032 - 0.01;
          } else if (p.role === 'head') {
            // Coherent neck/head counter-sway prevents extreme opposite collar shear
            dx = sway * 0.022 - headLag * 0.024;
            dy = kneeDip * 0.034 - 0.012;
          } else if (p.role === 'hand-l') {
            dx = -0.045 + armLag * 0.052;
            dy = -0.072 + Math.sin(phase * 2 - 0.6) * 0.058;
          } else if (p.role === 'hand-r') {
            dx = 0.045 + armLag * 0.052;
            dy = -0.072 - Math.sin(phase * 2 - 0.6) * 0.058;
          } else if (p.role === 'foot-l') {
            dy = -Math.pow(Math.max(0, sway), 1.6) * 0.042;
          } else if (p.role === 'foot-r') {
            dy = -Math.pow(Math.max(0, -sway), 1.6) * 0.042;
          } else if (p.role === 'tail') {
            dx = -sway * 0.055;
            dy = kneeDip * 0.024;
          } else if (p.role === 'custom') {
            dx = sway * 0.026 * Math.cos(customLag);
            dy = kneeDip * 0.028;
          }
        } else if (preset === 'stretch') {
          const elastic = Math.sin(u * Math.PI * 3.0) * Math.exp(-u * 2.1);
          if (p.role === 'head') dy = -0.11 * elastic;
          else if (p.role === 'hand-l') {
            dx = 0.052 * elastic;
            dy = -0.044 * elastic;
          } else if (p.role === 'hand-r') {
            dx = -0.052 * elastic;
            dy = -0.044 * elastic;
          } else if (p.role === 'root') {
            dy = -0.04 * elastic;
          } else if (p.role === 'tail') {
            dx = -0.048 * elastic;
            dy = -0.028 * elastic;
          } else if (p.role === 'custom') {
            dx = 0.022 * elastic;
            dy = -0.035 * elastic;
          }
        }
      }

      offsets[p.id] = { dx, dy };
    }

    out.push(offsets);
  }
  return out;
}

/** 3-tap moving average smoother for Live Puppeteering REC performances */
export function smoothRecordedMeshFrames(
  frames: MeshFrameOffsets[],
  pins: MeshPin[]
): MeshFrameOffsets[] {
  const N = frames.length;
  if (N < 3) return frames;
  return frames.map((_, i) => {
    const prev = frames[(i - 1 + N) % N];
    const cur = frames[i];
    const next = frames[(i + 1) % N];
    const smoothed: MeshFrameOffsets = {};
    for (const p of pins) {
      const a = prev[p.id] ?? { dx: 0, dy: 0 };
      const b = cur[p.id] ?? { dx: 0, dy: 0 };
      const c = next[p.id] ?? { dx: 0, dy: 0 };
      smoothed[p.id] = {
        dx: a.dx * 0.22 + b.dx * 0.56 + c.dx * 0.22,
        dy: a.dy * 0.22 + b.dy * 0.56 + c.dy * 0.22,
      };
    }
    return smoothed;
  });
}

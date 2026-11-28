import type { MeshFrameOffsets, MeshPin } from '../types/studio';
import type { ConformingSkinnedMesh } from './conformingMeshEngine';

/**
 * Pure leaf geometry & numerical sanitization utilities for 2D/2.5D MeshPin layouts.
 * Zero runtime engine imports to guarantee 0 Strongly Connected Component (SCC) cycles.
 */

export interface MetricDims {
  sw: number;
  sh: number;
  metricScale: number;
  aspectRatioCode: number;
}

export interface PinTriangleAttachment {
  pinIndex: number;
  nearestVertex: number;
  triIndex: number;
  v0: number;
  v1: number;
  v2: number;
  b0: number;
  b1: number;
  b2: number;
  /** Pin rest coordinate in intrinsic metric space (u * sw, v * sh) */
  restMx: number;
  restMy: number;
  /** Projected foot on closest triangle in intrinsic metric space */
  footMx: number;
  footMy: number;
  /** Exterior residual restM - footM (identically 0 when pin lies inside triangle) */
  residualMx: number;
  residualMy: number;
  /** Multiplicity m_T >= 1 of pins sharing the same triangle / local cluster */
  multiplicity: number;
  /** Effective Tikhonov-scaled penalty weight lambda_0 / m_T */
  effectiveLambda: number;
}

export interface MultiPinTriangleGroup {
  triIndex: number;
  pinIndices: number[];
  triDiameter: number;
  minPairDist: number;
  /** Normalized separation ratio in [0, 1] */
  sepRatio: number;
  /** Extra local tangent Tikhonov stiffness added to the 3 triangle edges */
  tikhonovEdgeWeight: number;
}

export interface PinAttachmentAnalysis {
  attachments: PinTriangleAttachment[];
  multiPinGroups: MultiPinTriangleGroup[];
  /** Edge key `minV:maxV` -> extra symmetric tangent Tikhonov weight */
  extraEdgeWeights: Map<string, number>;
}

const _lockedIntrinsicMeshDims = new WeakMap<ConformingSkinnedMesh, { w: number; h: number }>();

export function sanitizeFinite(value: number, fallback = 0): number {
  return Number.isFinite(value) ? value : fallback;
}

export function sanitizePinCoord01(value: number, fallback = 0.5): number {
  if (!Number.isFinite(value)) return fallback;
  return Math.max(0, Math.min(1, value));
}

export function sanitizePinOffset(
  offset: { dx: number; dy: number } | undefined | null,
  maxAbs = 8.0
): { dx: number; dy: number } {
  if (!offset) return { dx: 0, dy: 0 };
  const dx = Number.isFinite(offset.dx) ? Math.max(-maxAbs, Math.min(maxAbs, offset.dx)) : 0;
  const dy = Number.isFinite(offset.dy) ? Math.max(-maxAbs, Math.min(maxAbs, offset.dy)) : 0;
  return { dx, dy };
}

export function sanitizeMeshFrameOffsets(
  pins: readonly MeshPin[],
  offsets: MeshFrameOffsets | undefined | null,
  maxAbs = 8.0
): MeshFrameOffsets {
  const clean: MeshFrameOffsets = {};
  if (!offsets) return clean;
  for (let i = 0; i < pins.length; i++) {
    const id = pins[i].id;
    const raw = offsets[id];
    if (raw) {
      clean[id] = sanitizePinOffset(raw, maxAbs);
    }
  }
  return clean;
}

function isPositiveFinite(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v) && v > 1e-6;
}

/**
 * Resolves invariant intrinsic source metric dimensions `(sw, sh)` for a mesh:
 *  1. Explicit `sourceW` & `sourceH` if provided.
 *  2. Otherwise `mesh.inpaintedDims` if available on the `ConformingSkinnedMesh`.
 *  3. Otherwise locks the mesh's intrinsic dimensions once in a `WeakMap` on first encounter from
 *     `layout.drawW, layout.drawH` (if positive), falling back to `mesh.topologyResolution` or `(1, 1)`.
 *     Subsequent viewport resizes or 360 deg yaw changes reuse the locked intrinsic dimensions
 *     so `choleskyRebuildsOnResize === 0`!
 */
export function resolveMeshIntrinsicMetricDims(
  mesh: ConformingSkinnedMesh,
  layoutDrawW?: number,
  layoutDrawH?: number,
  explicitSourceW?: number,
  explicitSourceH?: number
): MetricDims {
  let sw: number;
  let sh: number;

  if (isPositiveFinite(explicitSourceW) && isPositiveFinite(explicitSourceH)) {
    sw = explicitSourceW;
    sh = explicitSourceH;
  } else if (
    mesh.inpaintedDims &&
    isPositiveFinite(mesh.inpaintedDims.w) &&
    isPositiveFinite(mesh.inpaintedDims.h)
  ) {
    sw = mesh.inpaintedDims.w;
    sh = mesh.inpaintedDims.h;
  } else {
    let locked = _lockedIntrinsicMeshDims.get(mesh);
    if (!locked) {
      if (isPositiveFinite(layoutDrawW) && isPositiveFinite(layoutDrawH)) {
        locked = { w: layoutDrawW, h: layoutDrawH };
      } else if (
        mesh.topologyResolution &&
        isPositiveFinite(mesh.topologyResolution.w) &&
        isPositiveFinite(mesh.topologyResolution.h)
      ) {
        locked = { w: mesh.topologyResolution.w, h: mesh.topologyResolution.h };
      } else {
        locked = { w: 1, h: 1 };
      }
      _lockedIntrinsicMeshDims.set(mesh, locked);
    }
    sw = locked.w;
    sh = locked.h;
  }

  const aspectRatioCode = Math.max(1, Math.round((sw / sh) * 10000));
  const metricScale = Math.max(1e-6, Math.max(sw, sh));
  return { sw, sh, metricScale, aspectRatioCode };
}

export function resolveIntrinsicMetricDims(sourceW?: number, sourceH?: number): MetricDims {
  if (!isPositiveFinite(sourceW) || !isPositiveFinite(sourceH)) {
    return {
      sw: 1,
      sh: 1,
      metricScale: 1,
      aspectRatioCode: 10000,
    };
  }
  const aspectRatioCode = Math.max(1, Math.round((sourceW / sourceH) * 10000));
  const metricScale = Math.max(1e-6, Math.max(sourceW, sourceH));
  return { sw: sourceW, sh: sourceH, metricScale, aspectRatioCode };
}

export function projectPointToMetricTriangle2D(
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
  const areaEps = Math.max(1e-12, (d00 + d11) * (d00 + d11) * 1e-11);

  if (Math.abs(denom) > areaEps) {
    const d20 = v2x * v0x + v2y * v0y;
    const d21 = v2x * v1x + v2y * v1y;
    const v = (d11 * d20 - d01 * d21) / denom;
    const w = (d00 * d21 - d01 * d20) / denom;
    const u = 1 - v - w;
    if (u >= -1e-5 && v >= -1e-5 && w >= -1e-5) {
      const cu = Math.max(0, u);
      const cv = Math.max(0, v);
      const cw = Math.max(0, w);
      const s = cu + cv + cw || 1;
      const b0 = cu / s;
      const b1 = cv / s;
      const b2 = cw / s;
      const qx = b0 * ax + b1 * bx + b2 * cx;
      const qy = b0 * ay + b1 * by + b2 * cy;
      const dx = px - qx;
      const dy = py - qy;
      return {
        b0,
        b1,
        b2,
        qx,
        qy,
        dist2: dx * dx + dy * dy,
      };
    }
  }

  const edges: Array<[number, number, number, number, number, number]> = [
    [ax, ay, bx, by, 0, 1],
    [bx, by, cx, cy, 1, 2],
    [cx, cy, ax, ay, 2, 0],
  ];
  let bestD2 = Infinity;
  let bestQx = ax;
  let bestQy = ay;
  let bestB0 = 1;
  let bestB1 = 0;
  let bestB2 = 0;

  for (let e = 0; e < 3; e++) {
    const [x0, y0, x1, y1, idx0, idx1] = edges[e];
    const ex = x1 - x0;
    const ey = y1 - y0;
    const el2 = ex * ex + ey * ey;
    const t = el2 > 1e-14 ? Math.max(0, Math.min(1, ((px - x0) * ex + (py - y0) * ey) / el2)) : 0;
    const qx = x0 + ex * t;
    const qy = y0 + ey * t;
    const d2 = (px - qx) * (px - qx) + (py - qy) * (py - qy);
    if (d2 < bestD2) {
      bestD2 = d2;
      bestQx = qx;
      bestQy = qy;
      const bw = [0, 0, 0];
      bw[idx0] = 1 - t;
      bw[idx1] = t;
      bestB0 = bw[0];
      bestB1 = bw[1];
      bestB2 = bw[2];
    }
  }

  return {
    b0: bestB0,
    b1: bestB1,
    b2: bestB2,
    qx: bestQx,
    qy: bestQy,
    dist2: bestD2,
  };
}

function makeUndirectedEdgeKey(a: number, b: number): string {
  return a < b ? `${a}:${b}` : `${b}:${a}`;
}

export function analyzePinTriangleAttachments(
  mesh: ConformingSkinnedMesh,
  pins: readonly MeshPin[],
  sw: number,
  sh: number,
  baseLambda = 4096.0
): PinAttachmentAnalysis {
  const vCount = mesh.vertexCount;
  const restUV = mesh.restUV;
  const tris = mesh.triangles;
  const triCount = Math.floor(tris.length / 3);
  const pCount = pins.length;

  const attachments: PinTriangleAttachment[] = new Array(pCount);
  const byTri = new Map<number, number[]>();

  for (let pi = 0; pi < pCount; pi++) {
    const p = pins[pi];
    const pu = sanitizePinCoord01(p.x, 0.5);
    const pv = sanitizePinCoord01(p.y, 0.5);
    const mx = pu * sw;
    const my = pv * sh;

    let nearestV = 0;
    let nearestVDist2 = Infinity;
    for (let vi = 0; vi < vCount; vi++) {
      const dx = restUV[vi * 2] * sw - mx;
      const dy = restUV[vi * 2 + 1] * sh - my;
      const d2 = dx * dx + dy * dy;
      if (d2 < nearestVDist2) {
        nearestVDist2 = d2;
        nearestV = vi;
      }
    }

    let bestTri = 0;
    let bestV0 = nearestV;
    let bestV1 = nearestV;
    let bestV2 = nearestV;
    let bestB0 = 1;
    let bestB1 = 0;
    let bestB2 = 0;
    let bestQx = restUV[nearestV * 2] * sw;
    let bestQy = restUV[nearestV * 2 + 1] * sh;
    let bestTriDist2 = Infinity;

    for (let ti = 0; ti < triCount; ti++) {
      const i0 = tris[ti * 3];
      const i1 = tris[ti * 3 + 1];
      const i2 = tris[ti * 3 + 2];
      const ax = restUV[i0 * 2] * sw;
      const ay = restUV[i0 * 2 + 1] * sh;
      const bx = restUV[i1 * 2] * sw;
      const by = restUV[i1 * 2 + 1] * sh;
      const cx = restUV[i2 * 2] * sw;
      const cy = restUV[i2 * 2 + 1] * sh;

      const proj = projectPointToMetricTriangle2D(mx, my, ax, ay, bx, by, cx, cy);
      if (proj.dist2 < bestTriDist2) {
        bestTriDist2 = proj.dist2;
        bestTri = ti;
        bestV0 = i0;
        bestV1 = i1;
        bestV2 = i2;
        bestB0 = proj.b0;
        bestB1 = proj.b1;
        bestB2 = proj.b2;
        bestQx = proj.qx;
        bestQy = proj.qy;
        if (proj.dist2 <= 1e-14) break;
      }
    }

    attachments[pi] = {
      pinIndex: pi,
      nearestVertex: nearestV,
      triIndex: bestTri,
      v0: bestV0,
      v1: bestV1,
      v2: bestV2,
      b0: bestB0,
      b1: bestB1,
      b2: bestB2,
      restMx: mx,
      restMy: my,
      footMx: bestQx,
      footMy: bestQy,
      residualMx: mx - bestQx,
      residualMy: my - bestQy,
      multiplicity: 1,
      effectiveLambda: baseLambda,
    };

    if (triCount > 0) {
      let arr = byTri.get(bestTri);
      if (!arr) {
        arr = [];
        byTri.set(bestTri, arr);
      }
      arr.push(pi);
    }
  }

  const extraEdgeWeights = new Map<string, number>();
  const multiPinGroups: MultiPinTriangleGroup[] = [];

  const getTriDiameter = (ti: number): number => {
    if (ti < 0 || ti >= triCount) return Math.max(sw, sh) * 0.05;
    const i0 = tris[ti * 3];
    const i1 = tris[ti * 3 + 1];
    const i2 = tris[ti * 3 + 2];
    const ax = restUV[i0 * 2] * sw;
    const ay = restUV[i0 * 2 + 1] * sh;
    const bx = restUV[i1 * 2] * sw;
    const by = restUV[i1 * 2 + 1] * sh;
    const cx = restUV[i2 * 2] * sw;
    const cy = restUV[i2 * 2 + 1] * sh;
    return Math.max(
      1e-6,
      Math.hypot(bx - ax, by - ay),
      Math.hypot(cx - bx, cy - by),
      Math.hypot(ax - cx, ay - cy)
    );
  };

  const addExtraEdge = (a: number, b: number, w: number) => {
    if (a === b || w <= 0) return;
    const key = makeUndirectedEdgeKey(a, b);
    extraEdgeWeights.set(key, Math.max(extraEdgeWeights.get(key) ?? 0, w));
  };

  for (const [ti, pinList] of byTri.entries()) {
    const mT = pinList.length;
    if (mT <= 1) continue;
    const diam = getTriDiameter(ti);
    let minPair = Infinity;
    for (let a = 0; a < mT; a++) {
      const pa = attachments[pinList[a]];
      for (let b = a + 1; b < mT; b++) {
        const pb = attachments[pinList[b]];
        const d = Math.hypot(pa.footMx - pb.footMx, pa.footMy - pb.footMy);
        if (d < minPair) minPair = d;
      }
    }
    if (!Number.isFinite(minPair)) minPair = 0;
    const sepRatio = Math.max(0, Math.min(1, minPair / diam));
    const tikhonovEdgeWeight = baseLambda * (0.08 + 0.45 * (1 - sepRatio) * (1 - sepRatio));

    for (let k = 0; k < mT; k++) {
      const att = attachments[pinList[k]];
      att.multiplicity = Math.max(att.multiplicity, mT);
      att.effectiveLambda = baseLambda / att.multiplicity;
    }

    const i0 = tris[ti * 3];
    const i1 = tris[ti * 3 + 1];
    const i2 = tris[ti * 3 + 2];
    addExtraEdge(i0, i1, tikhonovEdgeWeight);
    addExtraEdge(i1, i2, tikhonovEdgeWeight);
    addExtraEdge(i2, i0, tikhonovEdgeWeight);

    multiPinGroups.push({
      triIndex: ti,
      pinIndices: pinList.slice(),
      triDiameter: diam,
      minPairDist: minPair,
      sepRatio,
      tikhonovEdgeWeight,
    });
  }

  const usedInPairGroup = new Set<string>();
  for (let a = 0; a < pCount; a++) {
    const pa = attachments[a];
    const diamA = getTriDiameter(pa.triIndex);
    let clusterCount = pa.multiplicity;
    const closePeers: number[] = [a];
    for (let b = 0; b < pCount; b++) {
      if (a === b) continue;
      const pb = attachments[b];
      if (pa.triIndex === pb.triIndex) continue;
      const dist = Math.hypot(pa.footMx - pb.footMx, pa.footMy - pb.footMy);
      if (dist < diamA * 0.28) {
        clusterCount++;
        closePeers.push(b);
      }
    }
    if (clusterCount > pa.multiplicity) {
      pa.multiplicity = clusterCount;
      pa.effectiveLambda = baseLambda / clusterCount;
      const tikh = baseLambda * 0.35;
      addExtraEdge(pa.v0, pa.v1, tikh);
      addExtraEdge(pa.v1, pa.v2, tikh);
      addExtraEdge(pa.v2, pa.v0, tikh);
      closePeers.sort((x, y) => x - y);
      const sig = closePeers.join(',');
      if (!usedInPairGroup.has(sig)) {
        usedInPairGroup.add(sig);
        let minPair = Infinity;
        for (let i = 0; i < closePeers.length; i++) {
          for (let j = i + 1; j < closePeers.length; j++) {
            const d = Math.hypot(
              attachments[closePeers[i]].footMx - attachments[closePeers[j]].footMx,
              attachments[closePeers[i]].footMy - attachments[closePeers[j]].footMy
            );
            if (d < minPair) minPair = d;
          }
        }
        const sepRatio = Math.max(0, Math.min(1, minPair / diamA));
        multiPinGroups.push({
          triIndex: pa.triIndex,
          pinIndices: closePeers,
          triDiameter: diamA,
          minPairDist: minPair,
          sepRatio,
          tikhonovEdgeWeight: tikh,
        });
      }
    }
  }

  return { attachments, multiPinGroups, extraEdgeWeights };
}

export function regularizeMultiPinTargetsInPlace(
  attachments: readonly PinTriangleAttachment[],
  groups: readonly MultiPinTriangleGroup[],
  targetMx: Float64Array,
  targetMy: Float64Array
): void {
  for (let gi = 0; gi < groups.length; gi++) {
    const grp = groups[gi];
    const idxs = grp.pinIndices;
    const k = idxs.length;
    if (k <= 1) continue;

    let meanRx = 0;
    let meanRy = 0;
    let meanTx = 0;
    let meanTy = 0;
    for (let i = 0; i < k; i++) {
      const pi = idxs[i];
      meanRx += attachments[pi].footMx;
      meanRy += attachments[pi].footMy;
      meanTx += targetMx[pi];
      meanTy += targetMy[pi];
    }
    meanRx /= k;
    meanRy /= k;
    meanTx /= k;
    meanTy /= k;

    let sumCos = 0;
    let sumSin = 0;
    let restSpread2 = 0;
    for (let i = 0; i < k; i++) {
      const pi = idxs[i];
      const px = attachments[pi].footMx - meanRx;
      const py = attachments[pi].footMy - meanRy;
      const qx = targetMx[pi] - meanTx;
      const qy = targetMy[pi] - meanTy;
      restSpread2 += px * px + py * py;
      sumCos += px * qx + py * qy;
      sumSin += px * qy - py * qx;
    }

    let c = 1;
    let s = 0;
    const norm = Math.hypot(sumCos, sumSin);
    if (restSpread2 > 1e-12 * grp.triDiameter * grp.triDiameter && norm > 1e-12) {
      c = sumCos / norm;
      s = sumSin / norm;
    }

    const r = grp.sepRatio;
    const beta = (r * r) / (r * r + 0.16);
    const maxNonRigid = 0.28 * grp.minPairDist;

    for (let i = 0; i < k; i++) {
      const pi = idxs[i];
      const px = attachments[pi].footMx - meanRx;
      const py = attachments[pi].footMy - meanRy;
      const rigidX = meanTx + c * px - s * py;
      const rigidY = meanTy + s * px + c * py;
      let devX = (targetMx[pi] - rigidX) * beta;
      let devY = (targetMy[pi] - rigidY) * beta;
      const devLen = Math.hypot(devX, devY);
      if (devLen > maxNonRigid && devLen > 1e-12) {
        const scale = maxNonRigid / devLen;
        devX *= scale;
        devY *= scale;
      }
      targetMx[pi] = rigidX + devX;
      targetMy[pi] = rigidY + devY;
    }
  }
}

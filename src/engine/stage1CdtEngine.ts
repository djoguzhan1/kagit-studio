import type { FacePartRole, FacialArchetypeProfile } from '../types/masterRig';
import type { FaceTopologyPlan } from './faceDecomposition';

/**
 * INKTROPE Stage 1 Single-Pass Conforming CDT, Dual-EDT, AOF/SAT & Facial PSLG Engine
 * ------------------------------------------------------------------------------------
 * Tier-0 pure leaf (`import type` ONLY, ZERO static value imports, ZERO DOM/Canvas APIs).
 * Runs identically in browser Web Workers, Node/Vitest, Hetzner CX43, and Starter Pack CLI.
 */

export const STAGE1_AOF_TAU_FLUX = 0.28;
export const STAGE1_SAT_SCALE = 1.32;
export const STAGE1_MIN_TRIANGLE_ANGLE_DEG = 25.0;
export const STAGE1_HEAD_MIN_GRID_DENSITY = 24;

export interface Stage1CdtInput {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  facePlan: FaceTopologyPlan;
  facialProfile: FacialArchetypeProfile;
  /** Optional Level 2 V^- back-shell extrusion (disabled by default for 2D bas-relief) */
  emitBackShellHead?: boolean;
  /** Hip/neck/arm crease joint pairs for PSD & CoR tagging */
  creaseJointPairs: ReadonlyArray<readonly [number, number]>;
}

export interface Stage1CdtMeshOutput {
  vertexCount: number;
  headVertexCount: number;
  restUV: Float32Array;
  triangles: Uint16Array;
  triangleRole: Uint8Array;
  isZeroAreaSlit: Uint8Array;
  /** Packed a_faceMeta: [headVertIdPlus1, facePartRole] per vertex (len = vertexCount * 2) */
  faceMetaUint16: Uint16Array;
  /** Packed a_psdData: [rEdtIso, signedBellWeight, nPerpRestX, nPerpRestY] (len = vertexCount * 4) */
  psdDataFloat32: Float32Array;
  /** Dual-sided EDT isotropic radius per vertex */
  rEdtIso: Float32Array;
  /** Lip-slit / hinge twin pairs for Stage 2 identical bone-weight locking */
  slitTwinPairs: ReadonlyArray<{ plusVert: number; minusVert: number; isCorner: boolean }>;
  /** Optional pre-initialized CoR UV buffer (-1 sentinel; finalized post-BBW in Stage 2) */
  corUV?: Float32Array;
  /** Diagnostics */
  airWebbingTriangles: number;
  minTriangleAngleDeg: number;
  openHeadTriangleCount: number;
  onePxAofMinFlux: number;
}

// ============================================================================
// 1. SHEWCHUK-STYLE ADAPTIVE FLOAT64 PREDICATES (orient2d & incircle)
// ============================================================================

const EPSILON = 1.1102230246251565e-16; // 2^-53
const SPLITTER = 134217729.0; // 2^27 + 1
const CCWERRBOUND_A = (3.0 + 16.0 * EPSILON) * EPSILON;
const CCWERRBOUND_B = (2.0 + 12.0 * EPSILON) * EPSILON;
const CCWERRBOUND_C = (9.0 + 64.0 * EPSILON) * EPSILON * EPSILON;
const ICCERRBOUND_A = (10.0 + 96.0 * EPSILON) * EPSILON;
const ICCERRBOUND_B = (4.0 + 48.0 * EPSILON) * EPSILON;
const RESULTERRBOUND = (3.0 + 8.0 * EPSILON) * EPSILON;

function sumExpansion(elen: number, e: Float64Array): number {
  let q = e[0];
  for (let i = 1; i < elen; i++) q += e[i];
  return q;
}

function fastExpansionSumZeroElim(
  elen: number,
  e: Float64Array,
  flen: number,
  f: Float64Array,
  h: Float64Array
): number {
  let q: number;
  let qnew: number;
  let hh: number;
  let bvirt: number;
  let avirt: number;
  let bround: number;
  let around: number;
  let eindex = 0;
  let findex = 0;
  let hindex = 0;
  let enow = e[0];
  let fnow = f[0];

  if ((fnow > enow) === (fnow > -enow)) {
    q = enow;
    eindex++;
    enow = eindex < elen ? e[eindex] : 0;
  } else {
    q = fnow;
    findex++;
    fnow = findex < flen ? f[findex] : 0;
  }

  if (eindex < elen && findex < flen) {
    if ((fnow > enow) === (fnow > -enow)) {
      qnew = enow + q;
      bvirt = qnew - enow;
      hh = q - bvirt;
      eindex++;
      enow = eindex < elen ? e[eindex] : 0;
    } else {
      qnew = fnow + q;
      bvirt = qnew - fnow;
      hh = q - bvirt;
      findex++;
      fnow = findex < flen ? f[findex] : 0;
    }
    q = qnew;
    if (hh !== 0.0) h[hindex++] = hh;

    while (eindex < elen && findex < flen) {
      if ((fnow > enow) === (fnow > -enow)) {
        qnew = q + enow;
        bvirt = qnew - q;
        avirt = qnew - bvirt;
        bround = enow - bvirt;
        around = q - avirt;
        hh = around + bround;
        eindex++;
        enow = eindex < elen ? e[eindex] : 0;
      } else {
        qnew = q + fnow;
        bvirt = qnew - q;
        avirt = qnew - bvirt;
        bround = fnow - bvirt;
        around = q - avirt;
        hh = around + bround;
        findex++;
        fnow = findex < flen ? f[findex] : 0;
      }
      q = qnew;
      if (hh !== 0.0) h[hindex++] = hh;
    }
  }

  while (eindex < elen) {
    qnew = q + enow;
    bvirt = qnew - q;
    avirt = qnew - bvirt;
    bround = enow - bvirt;
    around = q - avirt;
    hh = around + bround;
    eindex++;
    enow = eindex < elen ? e[eindex] : 0;
    q = qnew;
    if (hh !== 0.0) h[hindex++] = hh;
  }

  while (findex < flen) {
    qnew = q + fnow;
    bvirt = qnew - q;
    avirt = qnew - bvirt;
    bround = fnow - bvirt;
    around = q - avirt;
    hh = around + bround;
    findex++;
    fnow = findex < flen ? f[findex] : 0;
    q = qnew;
    if (hh !== 0.0) h[hindex++] = hh;
  }

  if (q !== 0.0 || hindex === 0) h[hindex++] = q;
  return hindex;
}

function scaleExpansionZeroElim(
  elen: number,
  e: Float64Array,
  b: number,
  h: Float64Array
): number {
  let c = SPLITTER * b;
  const bhi = c - (c - b);
  const blo = b - bhi;
  let q = e[0] * b;
  c = SPLITTER * e[0];
  let ahi = c - (c - e[0]);
  let alo = e[0] - ahi;
  let hh = alo * blo - (q - ahi * bhi - alo * bhi - ahi * blo);
  let hindex = 0;
  if (hh !== 0.0) h[hindex++] = hh;

  for (let i = 1; i < elen; i++) {
    const enow = e[i];
    const prod1 = enow * b;
    c = SPLITTER * enow;
    ahi = c - (c - enow);
    alo = enow - ahi;
    const prod0 = alo * blo - (prod1 - ahi * bhi - alo * bhi - ahi * blo);
    const sum = q + prod0;
    let bvirt = sum - q;
    let avirt = sum - bvirt;
    let bround = prod0 - bvirt;
    let around = q - avirt;
    hh = around + bround;
    if (hh !== 0.0) h[hindex++] = hh;

    q = prod1 + sum;
    bvirt = q - prod1;
    hh = sum - bvirt;
    if (hh !== 0.0) h[hindex++] = hh;
  }
  if (q !== 0.0 || hindex === 0) h[hindex++] = q;
  return hindex;
}

function twoProduct(a: number, b: number): [number, number] {
  const x = a * b;
  const ca = SPLITTER * a;
  const ahi = ca - (ca - a);
  const alo = a - ahi;
  const cb = SPLITTER * b;
  const bhi = cb - (cb - b);
  const blo = b - bhi;
  const y = alo * blo - (x - ahi * bhi - alo * bhi - ahi * blo);
  return [x, y];
}

function twoDiff(a: number, b: number): [number, number] {
  const x = a - b;
  const bvirt = a - x;
  const avirt = x + bvirt;
  const bround = bvirt - b;
  const around = a - avirt;
  return [x, around + bround];
}

function twoTwoDiff(
  a1: number,
  a0: number,
  b1: number,
  b0: number,
  out: Float64Array
): number {
  const [s1, s0] = twoDiff(a0, b0);
  const [t1, t0] = twoDiff(a1, b1);
  let q = s1 + t0;
  let bv = q - s1;
  let av = q - bv;
  let br = t0 - bv;
  let ar = s1 - av;
  const u0 = ar + br;
  const u1 = t1 + q;
  bv = u1 - t1;
  av = u1 - bv;
  br = q - bv;
  ar = t1 - av;
  const u2 = ar + br;
  out[0] = s0;
  out[1] = u0;
  out[2] = u2;
  out[3] = u1;
  return 4;
}

const _bBuf = new Float64Array(4);
const _c1Buf = new Float64Array(8);
const _c2Buf = new Float64Array(12);
const _dBuf = new Float64Array(16);
const _uBuf = new Float64Array(4);
const _tmp4A = new Float64Array(4);
const _tmp4B = new Float64Array(4);

function orient2dAdapt(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number,
  detsum: number
): number {
  const acx = ax - cx;
  const bcx = bx - cx;
  const acy = ay - cy;
  const bcy = by - cy;

  const [dl1, dl0] = twoProduct(acx, bcy);
  const [dr1, dr0] = twoProduct(acy, bcx);
  twoTwoDiff(dl1, dl0, dr1, dr0, _bBuf);

  let det = sumExpansion(4, _bBuf);
  let errbound = CCWERRBOUND_B * detsum;
  if (det >= errbound || -det >= errbound) return det;

  const [, acxtail] = twoDiff(ax, cx);
  const [, bcxtail] = twoDiff(bx, cx);
  const [, acytail] = twoDiff(ay, cy);
  const [, bcytail] = twoDiff(by, cy);

  if (acxtail === 0.0 && acytail === 0.0 && bcxtail === 0.0 && bcytail === 0.0) {
    return det;
  }

  errbound = CCWERRBOUND_C * detsum + RESULTERRBOUND * Math.abs(det);
  det += acx * bcytail + bcy * acxtail - (acy * bcxtail + bcx * acytail);
  if (det >= errbound || -det >= errbound) return det;

  const [s1a, s0a] = twoProduct(acxtail, bcy);
  const [t1a, t0a] = twoProduct(acytail, bcx);
  twoTwoDiff(s1a, s0a, t1a, t0a, _uBuf);
  const c1len = fastExpansionSumZeroElim(4, _bBuf, 4, _uBuf, _c1Buf);

  const [s1b, s0b] = twoProduct(acx, bcytail);
  const [t1b, t0b] = twoProduct(acy, bcxtail);
  twoTwoDiff(s1b, s0b, t1b, t0b, _uBuf);
  const c2len = fastExpansionSumZeroElim(c1len, _c1Buf, 4, _uBuf, _c2Buf);

  const [s1c, s0c] = twoProduct(acxtail, bcytail);
  const [t1c, t0c] = twoProduct(acytail, bcxtail);
  twoTwoDiff(s1c, s0c, t1c, t0c, _uBuf);
  const dlen = fastExpansionSumZeroElim(c2len, _c2Buf, 4, _uBuf, _dBuf);

  return _dBuf[dlen - 1];
}

export function orient2d(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number
): number {
  const detleft = (ax - cx) * (by - cy);
  const detright = (ay - cy) * (bx - cx);
  const det = detleft - detright;
  let detsum: number;
  if (detleft > 0.0) {
    if (detright <= 0.0) return det;
    detsum = detleft + detright;
  } else if (detleft < 0.0) {
    if (detright >= 0.0) return det;
    detsum = -detleft - detright;
  } else {
    return det;
  }
  const errbound = CCWERRBOUND_A * detsum;
  if (det >= errbound || -det >= errbound) return det;
  return orient2dAdapt(ax, ay, bx, by, cx, cy, detsum);
}

const _icAb = new Float64Array(4);
const _icBc = new Float64Array(4);
const _icCd = new Float64Array(4);
const _icDa = new Float64Array(4);
const _icAc = new Float64Array(4);
const _icBd = new Float64Array(4);
const _icTemp8 = new Float64Array(8);
const _icTemp16a = new Float64Array(16);
const _icTemp16b = new Float64Array(16);
const _icTemp16c = new Float64Array(16);
const _icTemp32a = new Float64Array(32);
const _icTemp48 = new Float64Array(48);
const _icTemp64 = new Float64Array(64);
const _icTemp64b = new Float64Array(64);
const _icFin1 = new Float64Array(1152);
const _icFin2 = new Float64Array(1152);
const _icFin3 = new Float64Array(1152);

function incircleExact(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number,
  dx: number,
  dy: number
): number {
  const [axby1, axby0] = twoProduct(ax, by);
  const [bxay1, bxay0] = twoProduct(bx, ay);
  twoTwoDiff(axby1, axby0, bxay1, bxay0, _icAb);

  const [bxcy1, bxcy0] = twoProduct(bx, cy);
  const [cxby1, cxby0] = twoProduct(cx, by);
  twoTwoDiff(bxcy1, bxcy0, cxby1, cxby0, _icBc);

  const [cxdy1, cxdy0] = twoProduct(cx, dy);
  const [dxcy1, dxcy0] = twoProduct(dx, cy);
  twoTwoDiff(cxdy1, cxdy0, dxcy1, dxcy0, _icCd);

  const [dxay1, dxay0] = twoProduct(dx, ay);
  const [axdy1, axdy0] = twoProduct(ax, dy);
  twoTwoDiff(dxay1, dxay0, axdy1, axdy0, _icDa);

  const [axcy1, axcy0] = twoProduct(ax, cy);
  const [cxay1, cxay0] = twoProduct(cx, ay);
  twoTwoDiff(axcy1, axcy0, cxay1, cxay0, _icAc);

  const [bxdy1, bxdy0] = twoProduct(bx, dy);
  const [dxby1, dxby0] = twoProduct(dx, by);
  twoTwoDiff(bxdy1, bxdy0, dxby1, dxby0, _icBd);

  const tlen = fastExpansionSumZeroElim(4, _icCd, 4, _icDa, _icTemp8);
  const cdalen = fastExpansionSumZeroElim(tlen, _icTemp8, 4, _icAc, _icTemp16a);
  // -cda term for det_b etc.
  const dablen = fastExpansionSumZeroElim(
    fastExpansionSumZeroElim(4, _icDa, 4, _icAb, _icTemp8),
    _icTemp8,
    4,
    _icBd,
    _icTemp16b
  );

  // Negate _icAc, _icBd for abc and bcd
  for (let i = 0; i < 4; i++) {
    _tmp4A[i] = -_icAc[i];
    _tmp4B[i] = -_icBd[i];
  }
  const abclen = fastExpansionSumZeroElim(
    fastExpansionSumZeroElim(4, _icAb, 4, _icBc, _icTemp8),
    _icTemp8,
    4,
    _tmp4A,
    _icTemp16c
  );
  const bcdlen = fastExpansionSumZeroElim(
    fastExpansionSumZeroElim(4, _icBc, 4, _icCd, _icTemp8),
    _icTemp8,
    4,
    _tmp4B,
    _icTemp32a
  );

  // det = (ax^2+ay^2)*bcd - (bx^2+by^2)*cda + (cx^2+cy^2)*dab - (dx^2+dy^2)*abc
  const ax2L = scaleExpansionZeroElim(
    scaleExpansionZeroElim(bcdlen, _icTemp32a, ax, _icTemp48),
    _icTemp48,
    ax,
    _icTemp64
  );
  const ay2L = scaleExpansionZeroElim(
    scaleExpansionZeroElim(bcdlen, _icTemp32a, ay, _icTemp48),
    _icTemp48,
    ay,
    _icTemp64b
  );
  const adetLen = fastExpansionSumZeroElim(ax2L, _icTemp64, ay2L, _icTemp64b, _icFin1);

  const bx2L = scaleExpansionZeroElim(
    scaleExpansionZeroElim(cdalen, _icTemp16a, -bx, _icTemp48),
    _icTemp48,
    bx,
    _icTemp64
  );
  const by2L = scaleExpansionZeroElim(
    scaleExpansionZeroElim(cdalen, _icTemp16a, -by, _icTemp48),
    _icTemp48,
    by,
    _icTemp64b
  );
  const bdetLen = fastExpansionSumZeroElim(bx2L, _icTemp64, by2L, _icTemp64b, _icFin2);
  let finLen = fastExpansionSumZeroElim(adetLen, _icFin1, bdetLen, _icFin2, _icFin3);

  const cx2L = scaleExpansionZeroElim(
    scaleExpansionZeroElim(dablen, _icTemp16b, cx, _icTemp48),
    _icTemp48,
    cx,
    _icTemp64
  );
  const cy2L = scaleExpansionZeroElim(
    scaleExpansionZeroElim(dablen, _icTemp16b, cy, _icTemp48),
    _icTemp48,
    cy,
    _icTemp64b
  );
  const cdetLen = fastExpansionSumZeroElim(cx2L, _icTemp64, cy2L, _icTemp64b, _icFin2);
  finLen = fastExpansionSumZeroElim(finLen, _icFin3, cdetLen, _icFin2, _icFin1);

  const dx2L = scaleExpansionZeroElim(
    scaleExpansionZeroElim(abclen, _icTemp16c, -dx, _icTemp48),
    _icTemp48,
    dx,
    _icTemp64
  );
  const dy2L = scaleExpansionZeroElim(
    scaleExpansionZeroElim(abclen, _icTemp16c, -dy, _icTemp48),
    _icTemp48,
    dy,
    _icTemp64b
  );
  const ddetLen = fastExpansionSumZeroElim(dx2L, _icTemp64, dy2L, _icTemp64b, _icFin2);
  finLen = fastExpansionSumZeroElim(finLen, _icFin1, ddetLen, _icFin2, _icFin3);

  return _icFin3[finLen - 1];
}

function incircleAdapt(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number,
  dx: number,
  dy: number,
  permanent: number
): number {
  const adx = ax - dx;
  const bdx = bx - dx;
  const cdx = cx - dx;
  const ady = ay - dy;
  const bdy = by - dy;
  const cdy = cy - dy;

  const [bdxcdy1, bdxcdy0] = twoProduct(bdx, cdy);
  const [cdxbdy1, cdxbdy0] = twoProduct(cdx, bdy);
  const bcLen = twoTwoDiff(bdxcdy1, bdxcdy0, cdxbdy1, cdxbdy0, _icBc);

  const [cdxady1, cdxady0] = twoProduct(cdx, ady);
  const [adxcdy1, adxcdy0] = twoProduct(adx, cdy);
  const caLen = twoTwoDiff(cdxady1, cdxady0, adxcdy1, adxcdy0, _icAc);

  const [adxbdy1, adxbdy0] = twoProduct(adx, bdy);
  const [bdxady1, bdxady0] = twoProduct(bdx, ady);
  const abLen = twoTwoDiff(adxbdy1, adxbdy0, bdxady1, bdxady0, _icAb);

  const axLen = scaleExpansionZeroElim(
    scaleExpansionZeroElim(bcLen, _icBc, adx, _icTemp16a),
    _icTemp16a,
    adx,
    _icTemp32a
  );
  const ayLen = scaleExpansionZeroElim(
    scaleExpansionZeroElim(bcLen, _icBc, ady, _icTemp16a),
    _icTemp16a,
    ady,
    _icTemp64b
  );
  const aLen = fastExpansionSumZeroElim(axLen, _icTemp32a, ayLen, _icTemp64b, _icFin1);

  const bxLen = scaleExpansionZeroElim(
    scaleExpansionZeroElim(caLen, _icAc, bdx, _icTemp16a),
    _icTemp16a,
    bdx,
    _icTemp32a
  );
  const byLen = scaleExpansionZeroElim(
    scaleExpansionZeroElim(caLen, _icAc, bdy, _icTemp16a),
    _icTemp16a,
    bdy,
    _icTemp64b
  );
  const bLen = fastExpansionSumZeroElim(bxLen, _icTemp32a, byLen, _icTemp64b, _icFin2);

  const abSumLen = fastExpansionSumZeroElim(aLen, _icFin1, bLen, _icFin2, _icFin3);

  const cxLen = scaleExpansionZeroElim(
    scaleExpansionZeroElim(abLen, _icAb, cdx, _icTemp16a),
    _icTemp16a,
    cdx,
    _icTemp32a
  );
  const cyLen = scaleExpansionZeroElim(
    scaleExpansionZeroElim(abLen, _icAb, cdy, _icTemp16a),
    _icTemp16a,
    cdy,
    _icTemp64b
  );
  const cLen = fastExpansionSumZeroElim(cxLen, _icTemp32a, cyLen, _icTemp64b, _icFin2);
  const finLen = fastExpansionSumZeroElim(abSumLen, _icFin3, cLen, _icFin2, _icFin1);

  const det = sumExpansion(finLen, _icFin1);
  const errbound = ICCERRBOUND_B * permanent;
  if (det >= errbound || -det >= errbound) return det;

  const [, adxtail] = twoDiff(ax, dx);
  const [, adytail] = twoDiff(ay, dy);
  const [, bdxtail] = twoDiff(bx, dx);
  const [, bdytail] = twoDiff(by, dy);
  const [, cdxtail] = twoDiff(cx, dx);
  const [, cdytail] = twoDiff(cy, dy);

  if (
    adxtail === 0.0 &&
    bdxtail === 0.0 &&
    cdxtail === 0.0 &&
    adytail === 0.0 &&
    bdytail === 0.0 &&
    cdytail === 0.0
  ) {
    return det;
  }

  return incircleExact(ax, ay, bx, by, cx, cy, dx, dy);
}

export function incircle(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number,
  dx: number,
  dy: number
): number {
  const adx = ax - dx;
  const bdx = bx - dx;
  const cdx = cx - dx;
  const ady = ay - dy;
  const bdy = by - dy;
  const cdy = cy - dy;

  const bdxcdy = bdx * cdy;
  const cdxbdy = cdx * bdy;
  const alift = adx * adx + ady * ady;

  const cdxady = cdx * ady;
  const adxcdy = adx * cdy;
  const blift = bdx * bdx + bdy * bdy;

  const adxbdy = adx * bdy;
  const bdxady = bdx * ady;
  const clift = cdx * cdx + cdy * cdy;

  const det =
    alift * (bdxcdy - cdxbdy) +
    blift * (cdxady - adxcdy) +
    clift * (adxbdy - bdxady);

  const permanent =
    (Math.abs(bdxcdy) + Math.abs(cdxbdy)) * alift +
    (Math.abs(cdxady) + Math.abs(adxcdy)) * blift +
    (Math.abs(adxbdy) + Math.abs(bdxady)) * clift;

  const errbound = ICCERRBOUND_A * permanent;
  if (det > errbound || -det > errbound) return det;
  return incircleAdapt(ax, ay, bx, by, cx, cy, dx, dy, permanent);
}

// ============================================================================
// 2. DUAL-SIDED FELZENSZWALB-HUTTENLOCHER 2D EDT, AOF & SAT PRUNING
// ============================================================================

const EDT_INF = 1e18;

interface EdtField2D {
  w: number;
  h: number;
  distSq: Float64Array;
  witnessX: Int32Array;
  witnessY: Int32Array;
}

function edt1DParabolaLowerEnvelope(
  f: Float64Array,
  fArg: Int32Array,
  n: number,
  outDist: Float64Array,
  outArgP: Int32Array,
  outArgQ: Int32Array,
  vBuf: Int32Array,
  zBuf: Float64Array
): void {
  let k = 0;
  vBuf[0] = 0;
  zBuf[0] = -EDT_INF;
  zBuf[1] = EDT_INF;

  for (let q = 1; q < n; q++) {
    const fq = f[q];
    if (fq >= EDT_INF * 0.5) continue;
    let s = 0;
    while (true) {
      const r = vBuf[k];
      const fr = f[r];
      if (fr >= EDT_INF * 0.5) {
        // r was uninitialized INF (only possible when r===0 and f[0]>=INF)
        s = -EDT_INF;
        break;
      }
      s = (fq + q * q - (fr + r * r)) / (2 * (q - r));
      if (s > zBuf[k]) break;
      k--;
      if (k < 0) {
        k = 0;
        vBuf[0] = q;
        zBuf[0] = -EDT_INF;
        zBuf[1] = EDT_INF;
        s = EDT_INF;
        break;
      }
    }
    if (s < EDT_INF) {
      k++;
      vBuf[k] = q;
      zBuf[k] = s;
      zBuf[k + 1] = EDT_INF;
    }
  }

  k = 0;
  for (let q = 0; q < n; q++) {
    while (zBuf[k + 1] < q) k++;
    const pk = vBuf[k];
    const fk = f[pk];
    if (fk >= EDT_INF * 0.5) {
      outDist[q] = EDT_INF;
      outArgP[q] = -1;
      outArgQ[q] = -1;
    } else {
      const dq = q - pk;
      outDist[q] = dq * dq + fk;
      outArgP[q] = pk;
      outArgQ[q] = fArg[pk];
    }
  }
}

// Reusable EDT scratch buffers (grown on demand; avoids per-call GC on 200k-cell grids)
let _edtCap = 0;
let _edtColDist = new Float64Array(0);
let _edtColArgY = new Int32Array(0);
let _edtLineCap = 0;
let _edtFBuf = new Float64Array(0);
let _edtFArg = new Int32Array(0);
let _edtOutDist = new Float64Array(0);
let _edtOutArgP = new Int32Array(0);
let _edtOutArgQ = new Int32Array(0);
let _edtVBuf = new Int32Array(0);
let _edtZBuf = new Float64Array(0);

/**
 * Computes exact 2D Euclidean Distance Transform with Voronoi witness `(wx, wy)`
 * from arbitrary seed potential `initPot` (e.g. 0 on target, INF elsewhere, or -(s*r)^2 for SAT).
 */
function computeWeightedEdt2D(
  w: number,
  h: number,
  initPot: Float64Array
): EdtField2D {
  const n = w * h;
  if (n > _edtCap) {
    _edtCap = n;
    _edtColDist = new Float64Array(n);
    _edtColArgY = new Int32Array(n);
  }
  const colDist = _edtColDist;
  const colArgY = _edtColArgY;
  const distSq = new Float64Array(n);
  const witnessX = new Int32Array(n);
  const witnessY = new Int32Array(n);

  const maxSide = Math.max(w, h);
  if (maxSide > _edtLineCap) {
    _edtLineCap = maxSide;
    _edtFBuf = new Float64Array(maxSide);
    _edtFArg = new Int32Array(maxSide);
    _edtOutDist = new Float64Array(maxSide);
    _edtOutArgP = new Int32Array(maxSide);
    _edtOutArgQ = new Int32Array(maxSide);
    _edtVBuf = new Int32Array(maxSide + 1);
    _edtZBuf = new Float64Array(maxSide + 2);
  }
  const fBuf = _edtFBuf;
  const fArg = _edtFArg;
  const outDist = _edtOutDist;
  const outArgP = _edtOutArgP;
  const outArgQ = _edtOutArgQ;
  const vBuf = _edtVBuf;
  const zBuf = _edtZBuf;

  // Pass 1: along rows (sequential memory reads) storing transposed (x * h + y) so Pass 2 is also sequential!
  for (let y = 0; y < h; y++) {
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      fBuf[x] = initPot[rowOff + x];
      fArg[x] = x;
    }
    edt1DParabolaLowerEnvelope(fBuf, fArg, w, outDist, outArgP, outArgQ, vBuf, zBuf);
    for (let x = 0; x < w; x++) {
      const tIdx = x * h + y;
      colDist[tIdx] = outDist[x];
      colArgY[tIdx] = outArgQ[x];
    }
  }

  // Pass 2: along columns (sequential reads from transposed colDist)
  for (let x = 0; x < w; x++) {
    const colOff = x * h;
    for (let y = 0; y < h; y++) {
      fBuf[y] = colDist[colOff + y];
      fArg[y] = colArgY[colOff + y];
    }
    edt1DParabolaLowerEnvelope(fBuf, fArg, h, outDist, outArgP, outArgQ, vBuf, zBuf);
    for (let y = 0; y < h; y++) {
      const idx = y * w + x;
      distSq[idx] = outDist[y];
      witnessX[idx] = outArgQ[y];
      witnessY[idx] = outArgP[y];
    }
  }

  return { w, h, distSq, witnessX, witnessY };
}

function computeDualSidedEdtWithPad(
  gw: number,
  gh: number,
  fg: Uint8Array,
  targetVal: 0 | 1
): EdtField2D {
  const pw = gw + 2;
  const ph = gh + 2;
  const pot = new Float64Array(pw * ph);
  const outsideVal = 0;
  for (let py = 0; py < ph; py++) {
    for (let px = 0; px < pw; px++) {
      const gx = px - 1;
      const gy = py - 1;
      const val =
        gx >= 0 && gx < gw && gy >= 0 && gy < gh ? fg[gy * gw + gx] : outsideVal;
      pot[py * pw + px] = val === targetVal ? 0.0 : EDT_INF;
    }
  }
  const padded = computeWeightedEdt2D(pw, ph, pot);
  const n = gw * gh;
  const distSq = new Float64Array(n);
  const witnessX = new Int32Array(n);
  const witnessY = new Int32Array(n);
  for (let gy = 0; gy < gh; gy++) {
    for (let gx = 0; gx < gw; gx++) {
      const pIdx = (gy + 1) * pw + (gx + 1);
      const oIdx = gy * gw + gx;
      distSq[oIdx] = padded.distSq[pIdx];
      // Witness coordinates in [0..gw-1, 0..gh-1] (may be -1 or gw if border air)
      witnessX[oIdx] = padded.witnessX[pIdx] - 1;
      witnessY[oIdx] = padded.witnessY[pIdx] - 1;
    }
  }
  return { w: gw, h: gh, distSq, witnessX, witnessY };
}

const AOF_DX = [1, 1, 0, -1, -1, -1, 0, 1] as const;
const AOF_DY = [0, 1, 1, 1, 0, -1, -1, -1] as const;
const INV_SQRT2 = 1 / Math.SQRT2;
const AOF_NX = [1, INV_SQRT2, 0, -INV_SQRT2, -1, -INV_SQRT2, 0, INV_SQRT2] as const;
const AOF_NY = [0, INV_SQRT2, 1, INV_SQRT2, 0, -INV_SQRT2, -1, -INV_SQRT2] as const;

function computeHamiltonJacobiAofAndSat(
  gw: number,
  gh: number,
  fg: Uint8Array,
  edtIn: EdtField2D,
  edtOut: EdtField2D
): {
  aof: Float32Array;
  medialSkeleton: Uint8Array;
  onePxAofMinFlux: number;
} {
  const n = gw * gh;
  const aof = new Float32Array(n);
  const rGrid = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    rGrid[i] = fg[i] === 1 ? Math.max(0.5, Math.sqrt(edtIn.distSq[i])) : 0;
  }

  let onePxMin = 0;
  let hasThinPx = false;
  let allMin = 0;

  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      const idx = y * gw + x;
      if (fg[idx] === 0) continue;

      let fluxSum = 0;
      for (let k = 0; k < 8; k++) {
        const qx = x + AOF_DX[k];
        const qy = y + AOF_DY[k];
        let gx = 0;
        let gy = 0;

        if (qx < 0 || qx >= gw || qy < 0 || qy >= gh) {
          // Out-of-bounds is exterior air: inward gradient points from q toward p (x, y)
          gx = x - qx;
          gy = y - qy;
        } else {
          const qIdx = qy * gw + qx;
          if (fg[qIdx] === 1) {
            const bx = edtIn.witnessX[qIdx];
            const by = edtIn.witnessY[qIdx];
            gx = qx - bx;
            gy = qy - by;
          } else {
            const bx = edtOut.witnessX[qIdx];
            const by = edtOut.witnessY[qIdx];
            gx = bx - qx;
            gy = by - qy;
          }
        }
        const len = Math.sqrt(gx * gx + gy * gy);
        if (len > 1e-9) {
          fluxSum += (gx / len) * AOF_NX[k] + (gy / len) * AOF_NY[k];
        }
      }

      const fVal = fluxSum * 0.125;
      aof[idx] = fVal;
      if (fVal < allMin) allMin = fVal;
      if (edtIn.distSq[idx] <= 2.25) {
        hasThinPx = true;
        if (fVal < onePxMin) onePxMin = fVal;
      }
    }
  }

  const onePxAofMinFlux = hasThinPx ? onePxMin : allMin;

  // SAT pruning (s_SAT = 1.32) using exact F&H Power Diagram
  const medialCand = new Uint8Array(n);
  const satPot = new Float64Array(n);
  let candCount = 0;
  for (let i = 0; i < n; i++) {
    if (fg[i] === 1 && aof[i] <= -STAGE1_AOF_TAU_FLUX) {
      medialCand[i] = 1;
      const sr = STAGE1_SAT_SCALE * rGrid[i];
      satPot[i] = -(sr * sr);
      candCount++;
    } else {
      satPot[i] = EDT_INF;
    }
  }

  const medialSkeleton = new Uint8Array(n);
  if (candCount === 0) {
    return { aof, medialSkeleton, onePxAofMinFlux };
  }

  const satPower = computeWeightedEdt2D(gw, gh, satPot);
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      const idx = y * gw + x;
      if (medialCand[idx] === 0) continue;
      const qx = satPower.witnessX[idx];
      const qy = satPower.witnessY[idx];
      if (qx >= 0 && qx < gw && qy >= 0 && qy < gh) {
        const qIdx = qy * gw + qx;
        const rq = rGrid[qIdx];
        const rp = rGrid[idx];
        const d = Math.hypot(x - qx, y - qy);
        // Prune bristle/noise spike if strictly subsumed inside a larger scaled medial ball
        if (rq > rp * 1.15 && STAGE1_SAT_SCALE * rq - d > STAGE1_SAT_SCALE * rp) {
          continue;
        }
      }
      medialSkeleton[idx] = 1;
    }
  }

  // Homotopy-preserving simple-point thinning on medialSkeleton (Guo-Hall style pass)
  // Keep 1-px medial skeleton bridges without breaking 8-connectivity
  let changed = true;
  let pass = 0;
  while (changed && pass < 4) {
    changed = false;
    const sub = pass & 1;
    pass++;
    for (let y = 1; y < gh - 1; y++) {
      for (let x = 1; x < gw - 1; x++) {
        if (((x + y) & 1) !== sub) continue;
        const idx = y * gw + x;
        if (medialSkeleton[idx] === 0) continue;
        // Preserve 1-2px thin strokes and branch centers
        if (rGrid[idx] <= 1.5) continue;

        const p2 = medialSkeleton[(y - 1) * gw + x];
        const p3 = medialSkeleton[(y - 1) * gw + (x + 1)];
        const p4 = medialSkeleton[y * gw + (x + 1)];
        const p5 = medialSkeleton[(y + 1) * gw + (x + 1)];
        const p6 = medialSkeleton[(y + 1) * gw + x];
        const p7 = medialSkeleton[(y + 1) * gw + (x - 1)];
        const p8 = medialSkeleton[y * gw + (x - 1)];
        const p9 = medialSkeleton[(y - 1) * gw + (x - 1)];

        const b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
        if (b < 2 || b > 6) continue;

        let a = 0;
        if (p2 === 0 && p3 === 1) a++;
        if (p3 === 0 && p4 === 1) a++;
        if (p4 === 0 && p5 === 1) a++;
        if (p5 === 0 && p6 === 1) a++;
        if (p6 === 0 && p7 === 1) a++;
        if (p7 === 0 && p8 === 1) a++;
        if (p8 === 0 && p9 === 1) a++;
        if (p9 === 0 && p2 === 1) a++;
        if (a !== 1) continue;

        if (sub === 0) {
          if (p2 * p4 * p6 === 0 && p4 * p6 * p8 === 0) {
            medialSkeleton[idx] = 0;
            changed = true;
          }
        } else {
          if (p2 * p4 * p8 === 0 && p2 * p6 * p8 === 0) {
            medialSkeleton[idx] = 0;
            changed = true;
          }
        }
      }
    }
  }

  return { aof, medialSkeleton, onePxAofMinFlux };
}

// ============================================================================
// 3. MARCHING SQUARES CONTOUR EXTRACTION (FOREGROUND-CONNECTED SADDLES)
// ============================================================================

interface ContourPoint {
  x: number; // grid space [0..gw]
  y: number; // grid space [0..gh]
}

function extractBoundaryLoopsFromField(
  gw: number,
  gh: number,
  solidMask: Uint8Array,
  cellMaxAlpha: Uint8Array,
  openHeadMask: Uint8Array
): ContourPoint[][] {
  const pw = gw + 2;
  const ph = gh + 2;
  const scalar = new Float32Array(pw * ph);

  for (let gy = 0; gy < gh; gy++) {
    for (let gx = 0; gx < gw; gx++) {
      const idx = gy * gw + gx;
      const pIdx = (gy + 1) * pw + (gx + 1);
      if (solidMask[idx] === 1) {
        if (openHeadMask[idx] === 1) {
          scalar[pIdx] = 1.0;
        } else {
          // Thin 1-2px strokes keep >= 0.72 so contour stays tight on opaque pixels
          const aNorm = cellMaxAlpha[idx] / 72;
          scalar[pIdx] = Math.max(0.62, Math.min(1.0, aNorm));
        }
      } else {
        scalar[pIdx] = Math.min(0.38, cellMaxAlpha[idx] / 72);
      }
    }
  }

  const quantScale = 256;
  const edgeNext = new Map<number, number[]>();
  const edgeCoords = new Map<number, ContourPoint>();

  const ptKey = (x: number, y: number): number => {
    const qx = Math.round(x * quantScale);
    const qy = Math.round(y * quantScale);
    return qy * ((pw + 2) * quantScale) + qx;
  };

  const addSeg = (ax: number, ay: number, bx: number, by: number): void => {
    if (Math.hypot(bx - ax, by - ay) < 1e-5) return;
    const ka = ptKey(ax, ay);
    const kb = ptKey(bx, by);
    if (ka === kb) return;
    if (!edgeCoords.has(ka)) edgeCoords.set(ka, { x: ax, y: ay });
    if (!edgeCoords.has(kb)) edgeCoords.set(kb, { x: bx, y: by });
    let list = edgeNext.get(ka);
    if (!list) {
      list = [];
      edgeNext.set(ka, list);
    }
    list.push(kb);
  };

  // Grid cell [px, px+1] x [py, py+1], where pixel (gx, gy) is at (gx+1, gy+1) in padded space,
  // corresponding to grid center (gx, gy) -> subtract 1 to return to [0..gw-1, 0..gh-1] pixel-center space.
  const lerpIso = (v0: number, v1: number): number => {
    const dv = v1 - v0;
    if (Math.abs(dv) < 1e-6) return 0.5;
    const t = (0.5 - v0) / dv;
    return t < 0.05 ? 0.05 : t > 0.95 ? 0.95 : t;
  };

  for (let py = 0; py < ph - 1; py++) {
    for (let px = 0; px < pw - 1; px++) {
      const v00 = scalar[py * pw + px]; // TL
      const v10 = scalar[py * pw + (px + 1)]; // TR
      const v11 = scalar[(py + 1) * pw + (px + 1)]; // BR
      const v01 = scalar[(py + 1) * pw + px]; // BL

      const b00 = v00 >= 0.5 ? 8 : 0;
      const b10 = v10 >= 0.5 ? 4 : 0;
      const b11 = v11 >= 0.5 ? 2 : 0;
      const b01 = v01 >= 0.5 ? 1 : 0;
      const code = b00 | b10 | b11 | b01;
      if (code === 0 || code === 15) continue;

      const gx = px - 1;
      const gy = py - 1;

      // Edge midpoints:
      // top (0): (gx + t, gy)
      // right (1): (gx + 1, gy + t)
      // bottom (2): (gx + t, gy + 1)
      // left (3): (gx, gy + t)
      const topX = gx + lerpIso(v00, v10);
      const topY = gy;
      const rightX = gx + 1;
      const rightY = gy + lerpIso(v10, v11);
      const botX = gx + lerpIso(v01, v11);
      const botY = gy + 1;
      const leftX = gx;
      const leftY = gy + lerpIso(v00, v01);

      // CCW orientation around interior foreground (solid on left of directed edge):
      switch (code) {
        case 1:
          addSeg(leftX, leftY, botX, botY);
          break;
        case 2:
          addSeg(botX, botY, rightX, rightY);
          break;
        case 3:
          addSeg(leftX, leftY, rightX, rightY);
          break;
        case 4:
          addSeg(rightX, rightY, topX, topY);
          break;
        case 5:
          // Saddle TR=1 & BL=1: keep foreground 8-connected!
          addSeg(leftX, leftY, topX, topY);
          addSeg(rightX, rightY, botX, botY);
          break;
        case 6:
          addSeg(botX, botY, topX, topY);
          break;
        case 7:
          addSeg(leftX, leftY, topX, topY);
          break;
        case 8:
          addSeg(topX, topY, leftX, leftY);
          break;
        case 9:
          addSeg(topX, topY, botX, botY);
          break;
        case 10:
          // Saddle TL=1 & BR=1: keep foreground 8-connected!
          addSeg(topX, topY, rightX, rightY);
          addSeg(botX, botY, leftX, leftY);
          break;
        case 11:
          addSeg(topX, topY, rightX, rightY);
          break;
        case 12:
          addSeg(rightX, rightY, leftX, leftY);
          break;
        case 13:
          addSeg(rightX, rightY, botX, botY);
          break;
        case 14:
          addSeg(botX, botY, leftX, leftY);
          break;
      }
    }
  }

  // Chain segments into closed loops
  const loops: ContourPoint[][] = [];
  const keys = Array.from(edgeNext.keys());

  for (const startKey of keys) {
    while (true) {
      const startList = edgeNext.get(startKey);
      if (!startList || startList.length === 0) break;

      const loop: ContourPoint[] = [];
      let curKey = startKey;
      let nextKey = startList.pop()!;
      const p0 = edgeCoords.get(curKey)!;
      loop.push({ x: p0.x, y: p0.y });

      let guard = 0;
      while (nextKey !== startKey && guard++ < 100000) {
        const pt = edgeCoords.get(nextKey);
        if (!pt) break;
        loop.push({ x: pt.x, y: pt.y });
        curKey = nextKey;
        const list = edgeNext.get(curKey);
        if (!list || list.length === 0) break;
        nextKey = list.pop()!;
      }

      if (loop.length >= 3) {
        loops.push(loop);
      }
    }
  }

  return loops;
}

// ============================================================================
// 4. PSLG PLANARIZATION (SEGMENT INTERSECTION SPLITTING) & SIZING
// ============================================================================

interface PslgEdgeRec {
  a: number;
  b: number;
  tag: number; // bitmask or role tag
  splittable: boolean;
}

const TAG_SILHOUETTE = 1;
const TAG_FACIAL_PSLG = 2;
const TAG_LIP_SLIT = 4;

interface PlanarPslg {
  coordsX: number[]; // K03 isotropic space
  coordsY: number[];
  edges: PslgEdgeRec[];
  slitChainVerts: number[]; // ordered 7 vertices for Mod A / hinge (empty if Mod B or none)
  gammaSplitVerts: number[]; // ordered vertices for Mod B Gamma_split
}

function buildPlanarPslg(
  initialPtsX: number[],
  initialPtsY: number[],
  rawSegments: Array<{
    ax: number;
    ay: number;
    bx: number;
    by: number;
    tag: number;
    splittable: boolean;
  }>,
  lipSlitPtsIso: Array<{ x: number; y: number }>,
  isZeroAreaSlitMode: boolean,
  isModB: boolean,
  sMax: number
): PlanarPslg {
  const weldEps = 0.45 / Math.max(1, sMax);
  const gridCell = Math.max(1e-4, weldEps * 2.5);
  const coordsX: number[] = [];
  const coordsY: number[] = [];
  const hashMap = new Map<string, number[]>();

  const addVertex = (x: number, y: number): number => {
    const gx = Math.round(x / gridCell);
    const gy = Math.round(y / gridCell);
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const key = `${gx + dx}_${gy + dy}`;
        const list = hashMap.get(key);
        if (list) {
          for (let i = 0; i < list.length; i++) {
            const existing = list[i];
            if (Math.hypot(coordsX[existing] - x, coordsY[existing] - y) <= weldEps) {
              return existing;
            }
          }
        }
      }
    }
    const id = coordsX.length;
    coordsX.push(x);
    coordsY.push(y);
    const key = `${gx}_${gy}`;
    let list = hashMap.get(key);
    if (!list) {
      list = [];
      hashMap.set(key, list);
    }
    list.push(id);
    return id;
  };

  for (let i = 0; i < initialPtsX.length; i++) {
    addVertex(initialPtsX[i], initialPtsY[i]);
  }

  // Build initial indexed segments
  interface RawSeg {
    a: number;
    b: number;
    tag: number;
    splittable: boolean;
  }

  const segs: RawSeg[] = [];
  for (const s of rawSegments) {
    const a = addVertex(s.ax, s.ay);
    const b = addVertex(s.bx, s.by);
    if (a !== b) {
      segs.push({ a, b, tag: s.tag, splittable: s.splittable });
    }
  }

  const slitChainVerts: number[] = [];
  const gammaSplitVerts: number[] = [];
  if (lipSlitPtsIso.length >= 2) {
    for (let i = 0; i < lipSlitPtsIso.length; i++) {
      const vid = addVertex(lipSlitPtsIso[i].x, lipSlitPtsIso[i].y);
      if (isZeroAreaSlitMode) {
        if (slitChainVerts.length === 0 || slitChainVerts[slitChainVerts.length - 1] !== vid) {
          slitChainVerts.push(vid);
        }
      } else if (isModB) {
        if (gammaSplitVerts.length === 0 || gammaSplitVerts[gammaSplitVerts.length - 1] !== vid) {
          gammaSplitVerts.push(vid);
        }
      }
    }
    const chain = isZeroAreaSlitMode ? slitChainVerts : gammaSplitVerts;
    for (let i = 0; i < chain.length - 1; i++) {
      segs.push({
        a: chain[i],
        b: chain[i + 1],
        tag: isZeroAreaSlitMode ? TAG_LIP_SLIT | TAG_FACIAL_PSLG : TAG_FACIAL_PSLG,
        splittable: !isZeroAreaSlitMode,
      });
    }
  }

  // Planarization: split any strictly intersecting segment pairs
  // Use spatial bbox check and parameter collection per segment
  const segSplits: Array<Array<{ t: number; v: number }>> = segs.map(() => []);
  const nSeg = segs.length;
  const minX = new Float64Array(nSeg);
  const maxX = new Float64Array(nSeg);
  const minY = new Float64Array(nSeg);
  const maxY = new Float64Array(nSeg);
  for (let i = 0; i < nSeg; i++) {
    const s = segs[i];
    const ax = coordsX[s.a];
    const ay = coordsY[s.a];
    const bx = coordsX[s.b];
    const by = coordsY[s.b];
    minX[i] = Math.min(ax, bx) - weldEps;
    maxX[i] = Math.max(ax, bx) + weldEps;
    minY[i] = Math.min(ay, by) - weldEps;
    maxY[i] = Math.max(ay, by) + weldEps;
  }

  const segOrder = new Int32Array(nSeg);
  for (let i = 0; i < nSeg; i++) segOrder[i] = i;
  segOrder.sort((ia, ib) => minX[ia] - minX[ib]);

  for (let oi = 0; oi < nSeg; oi++) {
    const i = segOrder[oi];
    const si = segs[i];
    const ax = coordsX[si.a];
    const ay = coordsY[si.a];
    const bx = coordsX[si.b];
    const by = coordsY[si.b];
    const dx1 = bx - ax;
    const dy1 = by - ay;
    const len1Sq = dx1 * dx1 + dy1 * dy1;
    if (len1Sq < 1e-14) continue;
    const iMaxX = maxX[i];
    const iMinY = minY[i];
    const iMaxY = maxY[i];

    for (let oj = oi + 1; oj < nSeg; oj++) {
      const j = segOrder[oj];
      if (minX[j] > iMaxX) break;
      if (iMaxY < minY[j] || maxY[j] < iMinY) continue;
      const sj = segs[j];
      if (si.a === sj.a || si.a === sj.b || si.b === sj.a || si.b === sj.b) continue;

      const cx = coordsX[sj.a];
      const cy = coordsY[sj.a];
      const dx = coordsX[sj.b];
      const dy = coordsY[sj.b];
      const dx2 = dx - cx;
      const dy2 = dy - cy;

      const denom = dx1 * dy2 - dy1 * dx2;
      if (Math.abs(denom) > 1e-12) {
        const t = ((cx - ax) * dy2 - (cy - ay) * dx2) / denom;
        const u = ((cx - ax) * dy1 - (cy - ay) * dx1) / denom;
        if (t > 1e-5 && t < 1 - 1e-5 && u > 1e-5 && u < 1 - 1e-5) {
          const ix = ax + t * dx1;
          const iy = ay + t * dy1;
          const v = addVertex(ix, iy);
          if (v !== si.a && v !== si.b) segSplits[i].push({ t, v });
          if (v !== sj.a && v !== sj.b) segSplits[j].push({ t: u, v });
        }
      }
    }
  }

  // Deduplicate edges
  const edgeMap = new Map<string, PslgEdgeRec>();
  const addEdge = (a: number, b: number, tag: number, splittable: boolean): void => {
    if (a === b) return;
    const lo = a < b ? a : b;
    const hi = a < b ? b : a;
    const key = `${lo}_${hi}`;
    const prev = edgeMap.get(key);
    if (prev) {
      prev.tag |= tag;
      prev.splittable = prev.splittable && splittable;
    } else {
      edgeMap.set(key, { a: lo, b: hi, tag, splittable });
    }
  };

  for (let i = 0; i < nSeg; i++) {
    const s = segs[i];
    const splits = segSplits[i];
    if (splits.length === 0) {
      addEdge(s.a, s.b, s.tag, s.splittable);
    } else {
      splits.sort((p, q) => p.t - q.t);
      let prevV = s.a;
      for (const sp of splits) {
        if (sp.v !== prevV && sp.v !== s.b) {
          addEdge(prevV, sp.v, s.tag, s.splittable);
          prevV = sp.v;
        }
      }
      addEdge(prevV, s.b, s.tag, s.splittable);
    }
  }

  return {
    coordsX,
    coordsY,
    edges: Array.from(edgeMap.values()),
    slitChainVerts,
    gammaSplitVerts,
  };
}

// ============================================================================
// 5. DYNAMIC BOWYER-WATSON CDT + SEGMENT RECOVERY + RUPPERT REFINEMENT
// ============================================================================

class DynamicCdt {
  vx: number[] = [];
  vy: number[] = [];
  // Per triangle t: vertices tv[3*t..3*t+2] (CCW), neighbors tn[3*t..3*t+2] (tn[3*t+k] opposite vertex k)
  tv: number[] = [];
  tn: number[] = [];
  alive: Uint8Array = new Uint8Array(1024);
  triCount = 0;
  // Constrained edge key "lo_hi" -> PslgEdgeRec
  constrainedEdges = new Map<string, { tag: number; splittable: boolean }>();
  // Fast vertex -> one incident alive triangle
  vertTri: number[] = [];
  private lastTri = 0;

  constructor(initialCapTris = 4096) {
    this.alive = new Uint8Array(initialCapTris);
    // Super-triangle vertices 0, 1, 2 (CCW covering [-4, 8] x [-4, 8])
    this.vx.push(-4.0, 8.0, -4.0);
    this.vy.push(-4.0, -4.0, 8.0);
    this.vertTri.push(0, 0, 0);
    this.tv.push(0, 1, 2);
    this.tn.push(-1, -1, -1);
    this.alive[0] = 1;
    this.triCount = 1;
  }

  private ensureTriCap(needed: number): void {
    if (needed <= this.alive.length) return;
    let cap = this.alive.length;
    while (cap < needed) cap *= 2;
    const next = new Uint8Array(cap);
    next.set(this.alive);
    this.alive = next;
  }

  private allocTri(a: number, b: number, c: number, na: number, nb: number, nc: number): number {
    const t = this.triCount++;
    this.ensureTriCap(this.triCount);
    this.tv.push(a, b, c);
    this.tn.push(na, nb, nc);
    this.alive[t] = 1;
    this.vertTri[a] = t;
    this.vertTri[b] = t;
    this.vertTri[c] = t;
    return t;
  }

  edgeKey(a: number, b: number): string {
    return a < b ? `${a}_${b}` : `${b}_${a}`;
  }

  isConstrained(a: number, b: number): boolean {
    return this.constrainedEdges.has(this.edgeKey(a, b));
  }

  private setConstrainedEdge(a: number, b: number, tag: number, splittable: boolean): void {
    const key = this.edgeKey(a, b);
    const prev = this.constrainedEdges.get(key);
    if (prev) {
      prev.tag |= tag;
      prev.splittable = prev.splittable && splittable;
    } else {
      this.constrainedEdges.set(key, { tag, splittable });
    }
  }

  private replaceNeighbor(tri: number, oldNb: number, newNb: number): void {
    if (tri < 0 || this.alive[tri] === 0) return;
    const base = tri * 3;
    if (this.tn[base] === oldNb) this.tn[base] = newNb;
    else if (this.tn[base + 1] === oldNb) this.tn[base + 1] = newNb;
    else if (this.tn[base + 2] === oldNb) this.tn[base + 2] = newNb;
  }

  /** Walking point location in O(1) amortized */
  locateTriangle(px: number, py: number): number {
    let t = this.lastTri;
    if (t < 0 || t >= this.triCount || this.alive[t] === 0) {
      for (let i = this.triCount - 1; i >= 0; i--) {
        if (this.alive[i] === 1) {
          t = i;
          break;
        }
      }
    }
    const maxSteps = this.triCount + 64;
    for (let step = 0; step < maxSteps; step++) {
      const base = t * 3;
      const v0 = this.tv[base];
      const v1 = this.tv[base + 1];
      const v2 = this.tv[base + 2];

      const o0 = orient2d(this.vx[v1], this.vy[v1], this.vx[v2], this.vy[v2], px, py);
      if (o0 < -1e-13 && this.tn[base] >= 0) {
        t = this.tn[base];
        continue;
      }
      const o1 = orient2d(this.vx[v2], this.vy[v2], this.vx[v0], this.vy[v0], px, py);
      if (o1 < -1e-13 && this.tn[base + 1] >= 0) {
        t = this.tn[base + 1];
        continue;
      }
      const o2 = orient2d(this.vx[v0], this.vy[v0], this.vx[v1], this.vy[v1], px, py);
      if (o2 < -1e-13 && this.tn[base + 2] >= 0) {
        t = this.tn[base + 2];
        continue;
      }
      this.lastTri = t;
      return t;
    }

    // Exact linear fallback
    for (let i = 0; i < this.triCount; i++) {
      if (this.alive[i] === 0) continue;
      const base = i * 3;
      const v0 = this.tv[base];
      const v1 = this.tv[base + 1];
      const v2 = this.tv[base + 2];
      if (
        orient2d(this.vx[v0], this.vy[v0], this.vx[v1], this.vy[v1], px, py) >= -1e-12 &&
        orient2d(this.vx[v1], this.vy[v1], this.vx[v2], this.vy[v2], px, py) >= -1e-12 &&
        orient2d(this.vx[v2], this.vy[v2], this.vx[v0], this.vy[v0], px, py) >= -1e-12
      ) {
        this.lastTri = i;
        return i;
      }
    }
    return -1;
  }

  /** Inserts point (px, py) respecting constrained edges (if respectConstraints=true) */
  insertPoint(px: number, py: number, respectConstraints: boolean): number {
    const startT = this.locateTriangle(px, py);
    if (startT < 0) return -1;

    // Check duplicate with existing triangle vertex
    const sBase = startT * 3;
    for (let k = 0; k < 3; k++) {
      const vk = this.tv[sBase + k];
      if (Math.hypot(this.vx[vk] - px, this.vy[vk] - py) < 1e-11) {
        return vk;
      }
    }

    const vid = this.vx.length;
    this.vx.push(px);
    this.vy.push(py);
    this.vertTri.push(-1);

    // BFS cavity
    const badTris: number[] = [];
    const badSet = new Set<number>();
    const queue: number[] = [startT];
    badSet.add(startT);

    // Also include adjacent triangle if point lies right on a shared edge
    for (let k = 0; k < 3; k++) {
      const u = this.tv[sBase + ((k + 1) % 3)];
      const v = this.tv[sBase + ((k + 2) % 3)];
      if (Math.abs(orient2d(this.vx[u], this.vy[u], this.vx[v], this.vy[v], px, py)) < 1e-13) {
        const nb = this.tn[sBase + k];
        if (nb >= 0 && !badSet.has(nb) && (!respectConstraints || !this.isConstrained(u, v))) {
          badSet.add(nb);
          queue.push(nb);
        }
      }
    }

    let qh = 0;
    while (qh < queue.length) {
      const t = queue[qh++];
      badTris.push(t);
      const base = t * 3;
      for (let k = 0; k < 3; k++) {
        const nb = this.tn[base + k];
        if (nb < 0 || this.alive[nb] === 0 || badSet.has(nb)) continue;
        const u = this.tv[base + ((k + 1) % 3)];
        const v = this.tv[base + ((k + 2) % 3)];
        if (respectConstraints && this.isConstrained(u, v)) continue;

        const nbBase = nb * 3;
        const a = this.tv[nbBase];
        const b = this.tv[nbBase + 1];
        const c = this.tv[nbBase + 2];
        if (
          incircle(
            this.vx[a],
            this.vy[a],
            this.vx[b],
            this.vy[b],
            this.vx[c],
            this.vy[c],
            px,
            py
          ) > 0
        ) {
          badSet.add(nb);
          queue.push(nb);
        }
      }
    }

    // Enforce strictly star-shaped cavity from (px, py) before mutating triangles:
    // Any badSet triangle (except startT) with an exposed edge having orient2d <= 0 is peeled from badSet.
    let peeled = true;
    while (peeled) {
      peeled = false;
      for (let i = badTris.length - 1; i >= 0; i--) {
        const t = badTris[i];
        if (t === startT) continue;
        const base = t * 3;
        let badVis = false;
        for (let k = 0; k < 3; k++) {
          const nb = this.tn[base + k];
          if (nb < 0 || !badSet.has(nb)) {
            const u = this.tv[base + ((k + 1) % 3)];
            const v = this.tv[base + ((k + 2) % 3)];
            if (orient2d(this.vx[u], this.vy[u], this.vx[v], this.vy[v], px, py) <= 1e-15) {
              badVis = true;
              break;
            }
          }
        }
        if (badVis) {
          badSet.delete(t);
          badTris.splice(i, 1);
          peeled = true;
        }
      }
    }

    // Keep only component reachable from startT inside badSet
    const reachSet = new Set<number>([startT]);
    const rQueue: number[] = [startT];
    for (let rq = 0; rq < rQueue.length; rq++) {
      const t = rQueue[rq];
      const base = t * 3;
      for (let k = 0; k < 3; k++) {
        const nb = this.tn[base + k];
        if (nb >= 0 && badSet.has(nb) && !reachSet.has(nb)) {
          reachSet.add(nb);
          rQueue.push(nb);
        }
      }
    }
    badSet.clear();
    for (const t of rQueue) badSet.add(t);
    badTris.length = 0;
    for (const t of rQueue) badTris.push(t);

    // Collect directed boundary edges (u -> v in CCW order around star-shaped cavity)
    interface CavEdge {
      u: number;
      v: number;
      extTri: number;
      newTri: number;
    }
    const cavEdges: CavEdge[] = [];
    for (const t of badTris) {
      const base = t * 3;
      for (let k = 0; k < 3; k++) {
        const nb = this.tn[base + k];
        if (nb < 0 || !badSet.has(nb)) {
          cavEdges.push({
            u: this.tv[base + ((k + 1) % 3)],
            v: this.tv[base + ((k + 2) % 3)],
            extTri: nb,
            newTri: -1,
          });
        }
      }
    }

    // Abort if cavity became invalid (point practically on a boundary constrained edge)
    for (const ce of cavEdges) {
      if (orient2d(this.vx[ce.u], this.vy[ce.u], this.vx[ce.v], this.vy[ce.v], px, py) <= 1e-16) {
        this.vx.pop();
        this.vy.pop();
        this.vertTri.pop();
        return -1;
      }
    }

    for (const t of badTris) {
      this.alive[t] = 0;
    }

    // Create fan triangles (u, v, vid)
    const uToEdge = new Map<number, CavEdge>();
    for (const ce of cavEdges) {
      if (orient2d(this.vx[ce.u], this.vy[ce.u], this.vx[ce.v], this.vy[ce.v], px, py) <= 0) {
        // Degenerate collinear edge on cavity boundary (happens when point lands right on edge):
        // Note: point-on-edge splits edge cleanly when both triangles are in badSet;
        // if an edge is constrained and point fell right on it, skip zero-area fan.
        continue;
      }
      const nt = this.allocTri(ce.u, ce.v, vid, -1, -1, ce.extTri);
      ce.newTri = nt;
      this.replaceNeighbor(ce.extTri, badTris.find((bt) => {
        const b = bt * 3;
        return this.tn[b] === ce.extTri || this.tn[b + 1] === ce.extTri || this.tn[b + 2] === ce.extTri;
      }) ?? -1, nt);
      // Robust neighbor update on extTri:
      if (ce.extTri >= 0 && this.alive[ce.extTri] === 1) {
        const eb = ce.extTri * 3;
        for (let ek = 0; ek < 3; ek++) {
          const eu = this.tv[eb + ((ek + 1) % 3)];
          const ev = this.tv[eb + ((ek + 2) % 3)];
          if ((eu === ce.v && ev === ce.u) || (eu === ce.u && ev === ce.v)) {
            this.tn[eb + ek] = nt;
            break;
          }
        }
      }
      uToEdge.set(ce.u, ce);
      this.lastTri = nt;
    }

    // Link internal radial neighbors between fan triangles
    for (const ce of cavEdges) {
      if (ce.newTri < 0) continue;
      const nextCe = uToEdge.get(ce.v);
      if (nextCe && nextCe.newTri >= 0) {
        // In tri (ce.u, ce.v, vid): edge (ce.v, vid) is opposite ce.u (slot 0)
        // In tri (nextCe.u=ce.v, nextCe.v, vid): edge (vid, ce.v) is opposite nextCe.v (slot 1)
        this.tn[ce.newTri * 3 + 0] = nextCe.newTri;
        this.tn[nextCe.newTri * 3 + 1] = ce.newTri;
      }
    }

    return vid;
  }

  /** Collects all triangles touching vertex v */
  getIncidentTriangles(v: number): number[] {
    const start = this.vertTri[v];
    if (start >= 0 && this.alive[start] === 1) {
      const b = start * 3;
      if (this.tv[b] === v || this.tv[b + 1] === v || this.tv[b + 2] === v) {
        const res: number[] = [];
        const vis = new Set<number>();
        const stack = [start];
        vis.add(start);
        while (stack.length > 0) {
          const t = stack.pop()!;
          res.push(t);
          const tb = t * 3;
          for (let k = 0; k < 3; k++) {
            if (this.tv[tb + k] === v) continue;
            const nb = this.tn[tb + k];
            if (nb >= 0 && this.alive[nb] === 1 && !vis.has(nb)) {
              const nbB = nb * 3;
              if (this.tv[nbB] === v || this.tv[nbB + 1] === v || this.tv[nbB + 2] === v) {
                vis.add(nb);
                stack.push(nb);
              }
            }
          }
        }
        return res;
      }
    }
    // Linear scan fallback & repair vertTri
    const res: number[] = [];
    for (let t = 0; t < this.triCount; t++) {
      if (this.alive[t] === 0) continue;
      const tb = t * 3;
      if (this.tv[tb] === v || this.tv[tb + 1] === v || this.tv[tb + 2] === v) {
        res.push(t);
        this.vertTri[v] = t;
      }
    }
    return res;
  }

  hasEdge(a: number, b: number): boolean {
    const tris = this.getIncidentTriangles(a);
    for (const t of tris) {
      const tb = t * 3;
      if (
        this.tv[tb] === b ||
        this.tv[tb + 1] === b ||
        this.tv[tb + 2] === b
      ) {
        return true;
      }
    }
    return false;
  }

  /** Flips shared diagonal between t1 and t2 if legal and strictly convex. Returns true if flipped. */
  flipEdge(t1: number, slot1: number): boolean {
    if (this.alive[t1] === 0) return false;
    const b1 = t1 * 3;
    const t2 = this.tn[b1 + slot1];
    if (t2 < 0 || this.alive[t2] === 0) return false;

    const a = this.tv[b1 + slot1];
    const u = this.tv[b1 + ((slot1 + 1) % 3)];
    const v = this.tv[b1 + ((slot1 + 2) % 3)];
    if (this.isConstrained(u, v)) return false;

    const b2 = t2 * 3;
    let slot2 = -1;
    for (let k = 0; k < 3; k++) {
      if (this.tn[b2 + k] === t1) {
        slot2 = k;
        break;
      }
    }
    if (slot2 < 0) return false;
    const d = this.tv[b2 + slot2];

    // Strict convexity test for quad (a, u, d, v)
    if (
      orient2d(this.vx[a], this.vy[a], this.vx[u], this.vy[u], this.vx[d], this.vy[d]) <= 0 ||
      orient2d(this.vx[d], this.vy[d], this.vx[v], this.vy[v], this.vx[a], this.vy[a]) <= 0
    ) {
      return false;
    }

    const n_au = this.tn[b1 + ((slot1 + 2) % 3)]; // opposite v
    const n_va = this.tn[b1 + ((slot1 + 1) % 3)]; // opposite u
    const n_ud = this.tn[b2 + ((slot2 + 1) % 3)]; // in t2=(d, v, u), opposite v is slot2+1 -> edge (u, d)
    const n_dv = this.tn[b2 + ((slot2 + 2) % 3)]; // opposite u is slot2+2 -> edge (d, v)

    // New triangles: t1' = (a, u, d), t2' = (a, d, v)
    this.tv[b1] = a;
    this.tv[b1 + 1] = u;
    this.tv[b1 + 2] = d;
    this.tn[b1] = n_ud;
    this.tn[b1 + 1] = t2;
    this.tn[b1 + 2] = n_au;

    this.tv[b2] = a;
    this.tv[b2 + 1] = d;
    this.tv[b2 + 2] = v;
    this.tn[b2] = n_dv;
    this.tn[b2 + 1] = n_va;
    this.tn[b2 + 2] = t1;

    this.replaceNeighbor(n_ud, t2, t1);
    this.replaceNeighbor(n_va, t1, t2);
    this.vertTri[a] = t1;
    this.vertTri[u] = t1;
    this.vertTri[d] = t1;
    this.vertTri[v] = t2;
    return true;
  }

  /**
   * Recovers constrained segment (a, b) via Sloan edge-flipping on crossed edges + Lawson Delaunay restore.
   * Handles intermediate collinear vertices cleanly.
   */
  recoverSegment(a: number, b: number, tag: number, splittable: boolean): void {
    if (a === b) return;
    if (this.hasEdge(a, b)) {
      this.setConstrainedEdge(a, b, tag, splittable);
      return;
    }

    const ax = this.vx[a];
    const ay = this.vy[a];
    const bx = this.vx[b];
    const by = this.vy[b];

    // Walk from a to b collecting crossed unconstrained edges
    const crossedEdges: Array<{ u: number; v: number }> = [];
    const trisA = this.getIncidentTriangles(a);
    let curT = -1;
    let firstU = -1;
    let firstV = -1;

    for (const t of trisA) {
      const tb = t * 3;
      let ka = 0;
      if (this.tv[tb + 1] === a) ka = 1;
      else if (this.tv[tb + 2] === a) ka = 2;
      const u = this.tv[tb + ((ka + 1) % 3)];
      const v = this.tv[tb + ((ka + 2) % 3)];
      if (u === b || v === b) {
        this.setConstrainedEdge(a, b, tag, splittable);
        return;
      }
      const ou = orient2d(ax, ay, bx, by, this.vx[u], this.vy[u]);
      const ov = orient2d(ax, ay, bx, by, this.vx[v], this.vy[v]);

      // Check collinear vertex on (a, b)
      const abLen = Math.hypot(bx - ax, by - ay);
      if (Math.abs(ou) <= 1e-12 * abLen) {
        const dot = (this.vx[u] - ax) * (bx - ax) + (this.vy[u] - ay) * (by - ay);
        if (dot > 0 && dot < abLen * abLen) {
          this.recoverSegment(a, u, tag, splittable);
          this.recoverSegment(u, b, tag, splittable);
          return;
        }
      }
      if (Math.abs(ov) <= 1e-12 * abLen) {
        const dot = (this.vx[v] - ax) * (bx - ax) + (this.vy[v] - ay) * (by - ay);
        if (dot > 0 && dot < abLen * abLen) {
          this.recoverSegment(a, v, tag, splittable);
          this.recoverSegment(v, b, tag, splittable);
          return;
        }
      }

      if (ou < 0 && ov > 0) {
        curT = t;
        firstU = u;
        firstV = v;
        break;
      }
    }

    if (curT < 0) return;

    crossedEdges.push({ u: firstU, v: firstV });
    let prevT = curT;
    let edgeU = firstU;
    let edgeV = firstV;
    let guard = 0;

    while (guard++ < this.triCount + 16) {
      const pb = prevT * 3;
      let nextT = -1;
      for (let k = 0; k < 3; k++) {
        const tu = this.tv[pb + ((k + 1) % 3)];
        const tv = this.tv[pb + ((k + 2) % 3)];
        if ((tu === edgeU && tv === edgeV) || (tu === edgeV && tv === edgeU)) {
          nextT = this.tn[pb + k];
          break;
        }
      }
      if (nextT < 0 || this.alive[nextT] === 0) break;

      const nb = nextT * 3;
      let opp = -1;
      for (let k = 0; k < 3; k++) {
        const vk = this.tv[nb + k];
        if (vk !== edgeU && vk !== edgeV) {
          opp = vk;
          break;
        }
      }
      if (opp === b) break;
      if (opp < 0) break;

      const oOpp = orient2d(ax, ay, bx, by, this.vx[opp], this.vy[opp]);
      if (Math.abs(oOpp) <= 1e-13) {
        // Collinear vertex along segment -> split recovery
        this.recoverSegment(a, opp, tag, splittable);
        this.recoverSegment(opp, b, tag, splittable);
        return;
      }

      prevT = nextT;
      if (oOpp > 0) {
        // opp is on left (+), replace edgeV
        edgeV = opp;
      } else {
        edgeU = opp;
      }
      crossedEdges.push({ u: edgeU, v: edgeV });
    }

    // Sloan edge-flipping on crossedEdges queue
    const flippedEdges: Array<{ u: number; v: number }> = [];
    let stall = 0;
    while (crossedEdges.length > 0 && stall++ < crossedEdges.length * 16 + 256) {
      const ce = crossedEdges.shift()!;
      if (this.isConstrained(ce.u, ce.v)) {
        // Crossing constrained segment (already split in planarize, safety guard)
        continue;
      }
      // Locate triangle containing (ce.u, ce.v)
      const trisU = this.getIncidentTriangles(ce.u);
      let foundT = -1;
      let foundSlot = -1;
      for (const t of trisU) {
        const tb = t * 3;
        for (let k = 0; k < 3; k++) {
          const eu = this.tv[tb + ((k + 1) % 3)];
          const ev = this.tv[tb + ((k + 2) % 3)];
          if ((eu === ce.u && ev === ce.v) || (eu === ce.v && ev === ce.u)) {
            foundT = t;
            foundSlot = k;
            break;
          }
        }
        if (foundT >= 0) break;
      }
      if (foundT < 0) continue;

      const nb = this.tn[foundT * 3 + foundSlot];
      if (nb < 0 || this.alive[nb] === 0) continue;

      const aV = this.tv[foundT * 3 + foundSlot];
      let dV = -1;
      for (let k = 0; k < 3; k++) {
        if (this.tn[nb * 3 + k] === foundT) {
          dV = this.tv[nb * 3 + k];
          break;
        }
      }
      if (dV < 0) continue;

      if (!this.flipEdge(foundT, foundSlot)) {
        // Non-convex quad: push to back of queue
        crossedEdges.push(ce);
        continue;
      }

      stall = 0;
      // Check if new diagonal (aV, dV) still strictly intersects (a, b)
      if (aV !== a && aV !== b && dV !== a && dV !== b) {
        const o1 = orient2d(ax, ay, bx, by, this.vx[aV], this.vy[aV]);
        const o2 = orient2d(ax, ay, bx, by, this.vx[dV], this.vy[dV]);
        const o3 = orient2d(this.vx[aV], this.vy[aV], this.vx[dV], this.vy[dV], ax, ay);
        const o4 = orient2d(this.vx[aV], this.vy[aV], this.vx[dV], this.vy[dV], bx, by);
        if (o1 * o2 < 0 && o3 * o4 < 0) {
          crossedEdges.push({ u: aV, v: dV });
          continue;
        }
      }
      flippedEdges.push({ u: aV, v: dV });
    }

    this.setConstrainedEdge(a, b, tag, splittable);

    // Restore Delaunay property on flippedEdges (Lawson loop)
    let lawsonIter = 0;
    while (flippedEdges.length > 0 && lawsonIter++ < 256) {
      let didFlip = false;
      for (let i = 0; i < flippedEdges.length; i++) {
        const fe = flippedEdges[i];
        if (this.isConstrained(fe.u, fe.v)) continue;
        const trisU = this.getIncidentTriangles(fe.u);
        for (const t of trisU) {
          const tb = t * 3;
          let slot = -1;
          for (let k = 0; k < 3; k++) {
            const eu = this.tv[tb + ((k + 1) % 3)];
            const ev = this.tv[tb + ((k + 2) % 3)];
            if ((eu === fe.u && ev === fe.v) || (eu === fe.v && ev === fe.u)) {
              slot = k;
              break;
            }
          }
          if (slot < 0) continue;
          const nb = this.tn[tb + slot];
          if (nb < 0 || this.alive[nb] === 0) continue;
          const pA = this.tv[tb + slot];
          const pU = this.tv[tb + ((slot + 1) % 3)];
          const pV = this.tv[tb + ((slot + 2) % 3)];
          let pD = -1;
          for (let k = 0; k < 3; k++) {
            if (this.tn[nb * 3 + k] === t) {
              pD = this.tv[nb * 3 + k];
              break;
            }
          }
          if (
            pD >= 0 &&
            incircle(
              this.vx[pA],
              this.vy[pA],
              this.vx[pU],
              this.vy[pU],
              this.vx[pV],
              this.vy[pV],
              this.vx[pD],
              this.vy[pD]
            ) > 0
          ) {
            if (this.flipEdge(t, slot)) {
              flippedEdges[i] = { u: pA, v: pD };
              didFlip = true;
            }
          }
          break;
        }
      }
      if (!didFlip) break;
    }
  }

  /** Splits constrained edge (a, b) directly across its 2 incident triangles + Lawson restore (zero collinear cavity bugs) */
  splitConstrainedEdge(a: number, b: number): number {
    const key = this.edgeKey(a, b);
    const meta = this.constrainedEdges.get(key);
    if (!meta) return -1;

    // Locate triangle t1 containing directed edge (a, b) or (b, a)
    const trisA = this.getIncidentTriangles(a);
    let t1 = -1;
    let slot1 = -1;
    for (const t of trisA) {
      const tb = t * 3;
      for (let k = 0; k < 3; k++) {
        const u = this.tv[tb + ((k + 1) % 3)];
        const v = this.tv[tb + ((k + 2) % 3)];
        if ((u === a && v === b) || (u === b && v === a)) {
          t1 = t;
          slot1 = k;
          break;
        }
      }
      if (t1 >= 0) break;
    }
    if (t1 < 0) return -1;

    const b1 = t1 * 3;
    const c = this.tv[b1 + slot1];
    const u1 = this.tv[b1 + ((slot1 + 1) % 3)]; // either a or b
    const v1 = this.tv[b1 + ((slot1 + 2) % 3)]; // the other
    // In t1: (c, u1, v1) is CCW!
    const t2 = this.tn[b1 + slot1];
    const n_cu1 = this.tn[b1 + ((slot1 + 2) % 3)]; // opposite v1 -> edge (c, u1)
    const n_v1c = this.tn[b1 + ((slot1 + 1) % 3)]; // opposite u1 -> edge (v1, c)

    const mx = 0.5 * (this.vx[a] + this.vx[b]);
    const my = 0.5 * (this.vy[a] + this.vy[b]);
    const m = this.vx.length;
    this.vx.push(mx);
    this.vy.push(my);
    this.vertTri.push(t1);

    this.constrainedEdges.delete(key);
    this.constrainedEdges.set(this.edgeKey(a, m), { tag: meta.tag, splittable: meta.splittable });
    this.constrainedEdges.set(this.edgeKey(m, b), { tag: meta.tag, splittable: meta.splittable });

    const flipQueue: Array<{ u: number; v: number }> = [];

    if (t2 >= 0 && this.alive[t2] === 1) {
      const b2 = t2 * 3;
      let slot2 = -1;
      for (let k = 0; k < 3; k++) {
        if (this.tn[b2 + k] === t1) {
          slot2 = k;
          break;
        }
      }
      if (slot2 >= 0) {
        const d = this.tv[b2 + slot2];
        // In t2 (CCW): edge opposite d is (v1, u1)
        const n_v1d = this.tn[b2 + ((slot2 + 2) % 3)]; // opposite u1 -> edge (v1, d)
        const n_du1 = this.tn[b2 + ((slot2 + 1) % 3)]; // opposite v1 -> edge (d, u1)

        // Reuse t1 = (c, u1, m), t2 = (d, m, u1)
        // Alloc t3 = (c, m, v1), t4 = (d, v1, m)
        const t3 = this.allocTri(c, m, v1, -1, n_v1c, -1);
        const t4 = this.allocTri(d, v1, m, -1, -1, n_v1d);

        this.tv[b1] = c;
        this.tv[b1 + 1] = u1;
        this.tv[b1 + 2] = m;
        this.tn[b1] = t2;     // opposite c -> (u1, m)
        this.tn[b1 + 1] = t3; // opposite u1 -> (m, c)
        this.tn[b1 + 2] = n_cu1; // opposite m -> (c, u1)

        this.tv[b2] = d;
        this.tv[b2 + 1] = m;
        this.tv[b2 + 2] = u1;
        this.tn[b2] = t1;     // opposite d -> (m, u1)
        this.tn[b2 + 1] = n_du1; // opposite m -> (u1, d)
        this.tn[b2 + 2] = t4; // opposite u1 -> (d, m)

        // Fix t3=(c,m,v1): opposite c is (m,v1)=t4, opposite m is (v1,c)=n_v1c, opposite v1 is (c,m)=t1
        this.tn[t3 * 3 + 0] = t4;
        this.tn[t3 * 3 + 1] = n_v1c;
        this.tn[t3 * 3 + 2] = t1;

        // Fix t4=(d,v1,m): opposite d is (v1,m)=t3, opposite v1 is (m,d)=t2, opposite m is (d,v1)=n_v1d
        this.tn[t4 * 3 + 0] = t3;
        this.tn[t4 * 3 + 1] = t2;
        this.tn[t4 * 3 + 2] = n_v1d;

        this.replaceNeighbor(n_v1c, t1, t3);
        this.replaceNeighbor(n_v1d, t2, t4);
        this.vertTri[c] = t1;
        this.vertTri[u1] = t1;
        this.vertTri[v1] = t3;
        this.vertTri[d] = t2;
        this.vertTri[m] = t1;

        flipQueue.push({ u: c, v: u1 }, { u: v1, v: c }, { u: v1, v: d }, { u: d, v: u1 });
      }
    } else {
      // Boundary edge with only t1: split t1 into (c, u1, m) and (c, m, v1)
      const t3 = this.allocTri(c, m, v1, -1, n_v1c, t1);
      this.tv[b1] = c;
      this.tv[b1 + 1] = u1;
      this.tv[b1 + 2] = m;
      this.tn[b1] = -1;
      this.tn[b1 + 1] = t3;
      this.tn[b1 + 2] = n_cu1;
      this.replaceNeighbor(n_v1c, t1, t3);
      this.vertTri[c] = t1;
      this.vertTri[u1] = t1;
      this.vertTri[v1] = t3;
      this.vertTri[m] = t1;
      flipQueue.push({ u: c, v: u1 }, { u: v1, v: c });
    }

    // Legalize outer unconstrained edges via Lawson flip
    for (let iter = 0; iter < 64 && flipQueue.length > 0; iter++) {
      const fe = flipQueue.shift()!;
      if (this.isConstrained(fe.u, fe.v)) continue;
      const trisU = this.getIncidentTriangles(fe.u);
      for (const t of trisU) {
        const tb = t * 3;
        let slot = -1;
        for (let k = 0; k < 3; k++) {
          const eu = this.tv[tb + ((k + 1) % 3)];
          const ev = this.tv[tb + ((k + 2) % 3)];
          if ((eu === fe.u && ev === fe.v) || (eu === fe.v && ev === fe.u)) {
            slot = k;
            break;
          }
        }
        if (slot < 0) continue;
        const nb = this.tn[tb + slot];
        if (nb < 0 || this.alive[nb] === 0) continue;
        const pA = this.tv[tb + slot];
        const pU = this.tv[tb + ((slot + 1) % 3)];
        const pV = this.tv[tb + ((slot + 2) % 3)];
        let pD = -1;
        for (let k = 0; k < 3; k++) {
          if (this.tn[nb * 3 + k] === t) {
            pD = this.tv[nb * 3 + k];
            break;
          }
        }
        if (
          pD >= 0 &&
          incircle(
            this.vx[pA],
            this.vy[pA],
            this.vx[pU],
            this.vy[pU],
            this.vx[pV],
            this.vy[pV],
            this.vx[pD],
            this.vy[pD]
          ) > 0
        ) {
          this.flipEdge(t, slot);
        }
        break;
      }
    }

    return m;
  }
}

// ============================================================================
// 6. GEOMETRY HELPERS (ANGLES, CIRCUMCENTER, POLYGONS, COORDINATE TRANSFORMS)
// ============================================================================

function computeMinTriangleAngleDeg(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number
): number {
  const ab2 = (bx - ax) * (bx - ax) + (by - ay) * (by - ay);
  const bc2 = (cx - bx) * (cx - bx) + (cy - by) * (cy - by);
  const ca2 = (ax - cx) * (ax - cx) + (ay - cy) * (ay - cy);
  if (ab2 < 1e-18 || bc2 < 1e-18 || ca2 < 1e-18) return 0;

  const ab = Math.sqrt(ab2);
  const bc = Math.sqrt(bc2);
  const ca = Math.sqrt(ca2);

  const cosA = Math.max(-1, Math.min(1, (ab2 + ca2 - bc2) / (2 * ab * ca)));
  const cosB = Math.max(-1, Math.min(1, (ab2 + bc2 - ca2) / (2 * ab * bc)));
  const cosC = Math.max(-1, Math.min(1, (bc2 + ca2 - ab2) / (2 * bc * ca)));

  const minRad = Math.min(Math.acos(cosA), Math.acos(cosB), Math.acos(cosC));
  return (minRad * 180) / Math.PI;
}

function computeCircumcenter(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number
): { x: number; y: number } | null {
  const dx1 = bx - ax;
  const dy1 = by - ay;
  const dx2 = cx - ax;
  const dy2 = cy - ay;
  const d = 2 * (dx1 * dy2 - dy1 * dx2);
  if (Math.abs(d) < 1e-16) return null;
  const len1 = dx1 * dx1 + dy1 * dy1;
  const len2 = dx2 * dx2 + dy2 * dy2;
  const ux = (dy2 * len1 - dy1 * len2) / d;
  const uy = (dx1 * len2 - dx2 * len1) / d;
  return { x: ax + ux, y: ay + uy };
}

function pointInPolygonUV(px: number, py: number, polyUV: Float32Array): boolean {
  const n = Math.floor(polyUV.length / 2);
  if (n < 3) return false;
  let inside = false;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = polyUV[i * 2];
    const yi = polyUV[i * 2 + 1];
    const xj = polyUV[j * 2];
    const yj = polyUV[j * 2 + 1];
    const intersect =
      yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-20) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function distToSegmentSq(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number
): number {
  const dx = bx - ax;
  const dy = by - ay;
  const l2 = dx * dx + dy * dy;
  if (l2 < 1e-18) return (px - ax) * (px - ax) + (py - ay) * (py - ay);
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / l2));
  const qx = ax + t * dx;
  const qy = ay + t * dy;
  return (px - qx) * (px - qx) + (py - qy) * (py - qy);
}

function sampleBilinearMask(
  mask: Uint8Array,
  w: number,
  h: number,
  u: number,
  v: number
): number {
  const fx = u * w - 0.5;
  const fy = v * h - 0.5;
  const x0 = Math.max(0, Math.min(w - 1, Math.floor(fx)));
  const y0 = Math.max(0, Math.min(h - 1, Math.floor(fy)));
  const x1 = Math.min(w - 1, x0 + 1);
  const y1 = Math.min(h - 1, y0 + 1);
  const tx = Math.max(0, Math.min(1, fx - x0));
  const ty = Math.max(0, Math.min(1, fy - y0));

  const m00 = mask[y0 * w + x0];
  const m10 = mask[y0 * w + x1];
  const m01 = mask[y1 * w + x0];
  const m11 = mask[y1 * w + x1];
  const top = m00 + (m10 - m00) * tx;
  const bot = m01 + (m11 - m01) * tx;
  return top + (bot - top) * ty;
}

function sampleBilinearAlpha(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  u: number,
  v: number
): number {
  const fx = u * w - 0.5;
  const fy = v * h - 0.5;
  const x0 = Math.max(0, Math.min(w - 1, Math.floor(fx)));
  const y0 = Math.max(0, Math.min(h - 1, Math.floor(fy)));
  const x1 = Math.min(w - 1, x0 + 1);
  const y1 = Math.min(h - 1, y0 + 1);
  const tx = Math.max(0, Math.min(1, fx - x0));
  const ty = Math.max(0, Math.min(1, fy - y0));

  const a00 = rgba[(y0 * w + x0) * 4 + 3];
  const a10 = rgba[(y0 * w + x1) * 4 + 3];
  const a01 = rgba[(y1 * w + x0) * 4 + 3];
  const a11 = rgba[(y1 * w + x1) * 4 + 3];
  const top = a00 + (a10 - a00) * tx;
  const bot = a01 + (a11 - a01) * tx;
  return top + (bot - top) * ty;
}

function resamplePolylineUV(
  pts: Array<{ x: number; y: number }>,
  targetCount: number
): Array<{ x: number; y: number }> {
  if (pts.length === 0 || targetCount <= 0) return [];
  if (pts.length === 1 || targetCount === 1) return [{ ...pts[0] }];

  const cumLen = new Float64Array(pts.length);
  let total = 0;
  for (let i = 1; i < pts.length; i++) {
    total += Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
    cumLen[i] = total;
  }
  if (total < 1e-9) {
    const out: Array<{ x: number; y: number }> = [];
    for (let i = 0; i < targetCount; i++) out.push({ ...pts[0] });
    return out;
  }

  const out: Array<{ x: number; y: number }> = [];
  for (let i = 0; i < targetCount; i++) {
    const targetD = (total * i) / (targetCount - 1);
    let seg = 0;
    while (seg < pts.length - 2 && cumLen[seg + 1] < targetD) seg++;
    const segLen = Math.max(1e-12, cumLen[seg + 1] - cumLen[seg]);
    const t = Math.max(0, Math.min(1, (targetD - cumLen[seg]) / segLen));
    out.push({
      x: pts[seg].x + (pts[seg + 1].x - pts[seg].x) * t,
      y: pts[seg].y + (pts[seg + 1].y - pts[seg].y) * t,
    });
  }
  return out;
}

// ============================================================================
// 7. MAIN ENTRYPOINT: buildStage1ConformingCdt
// ============================================================================

export function buildStage1ConformingCdt(input: Stage1CdtInput): Stage1CdtMeshOutput {
  const W = Math.max(1, input.width | 0);
  const H = Math.max(1, input.height | 0);
  const rgba = input.rgba;
  const facePlan = input.facePlan;
  const facialProfile = input.facialProfile;
  const SMax = Math.max(W, H);

  // Empty guard
  if (!rgba || rgba.length < W * H * 4) {
    return {
      vertexCount: 0,
      headVertexCount: 0,
      restUV: new Float32Array(0),
      triangles: new Uint16Array(0),
      triangleRole: new Uint8Array(0),
      isZeroAreaSlit: new Uint8Array(0),
      faceMetaUint16: new Uint16Array(0),
      psdDataFloat32: new Float32Array(0),
      rEdtIso: new Float32Array(0),
      slitTwinPairs: [],
      corUV: new Float32Array(0),
      airWebbingTriangles: 0,
      minTriangleAngleDeg: 0,
      openHeadTriangleCount: 0,
      onePxAofMinFlux: 0,
    };
  }

  // K04 & K03 isotropic mapping
  const uvToIsoX = (u: number): number => (u - 0.5) * (W / SMax);
  const uvToIsoY = (v: number): number => (v - 0.5) * (H / SMax);
  const isoToU = (xIso: number): number => 0.5 + xIso * (SMax / W);
  const isoToV = (yIso: number): number => 0.5 + yIso * (SMax / H);

  // Analysis grid (1:1 up to 384px, else 384px max side with max-alpha cell pooling)
  const gridScale = SMax <= 384 ? 1.0 : 384 / SMax;
  const gw = Math.max(1, Math.round(W * gridScale));
  const gh = Math.max(1, Math.round(H * gridScale));
  const cellMaxAlpha = new Uint8Array(gw * gh);

  for (let sy = 0; sy < H; sy++) {
    const gy = Math.min(gh - 1, Math.floor((sy * gh) / H));
    const sRow = sy * W;
    const gRow = gy * gw;
    for (let sx = 0; sx < W; sx++) {
      const gx = Math.min(gw - 1, Math.floor((sx * gw) / W));
      const a = rgba[(sRow + sx) * 4 + 3];
      if (a > cellMaxAlpha[gRow + gx]) cellMaxAlpha[gRow + gx] = a;
    }
  }

  const fg = new Uint8Array(gw * gh);
  let fgCount = 0;
  for (let i = 0; i < gw * gh; i++) {
    if (cellMaxAlpha[i] > 36) {
      fg[i] = 1;
      fgCount++;
    }
  }
  if (fgCount < 4) {
    for (let i = 0; i < gw * gh; i++) {
      if (cellMaxAlpha[i] >= 4) {
        fg[i] = 1;
        fgCount++;
      }
    }
  }

  if (fgCount === 0) {
    return {
      vertexCount: 0,
      headVertexCount: 0,
      restUV: new Float32Array(0),
      triangles: new Uint16Array(0),
      triangleRole: new Uint8Array(0),
      isZeroAreaSlit: new Uint8Array(0),
      faceMetaUint16: new Uint16Array(0),
      psdDataFloat32: new Float32Array(0),
      rEdtIso: new Float32Array(0),
      slitTwinPairs: [],
      corUV: new Float32Array(0),
      airWebbingTriangles: 0,
      minTriangleAngleDeg: 0,
      openHeadTriangleCount: 0,
      onePxAofMinFlux: 0,
    };
  }

  // Dual-sided F&H EDT + AOF + SAT pruning
  const edtIn = computeDualSidedEdtWithPad(gw, gh, fg, 0);
  const edtOut = computeDualSidedEdtWithPad(gw, gh, fg, 1);
  const { medialSkeleton, onePxAofMinFlux } = computeHamiltonJacobiAofAndSat(
    gw,
    gh,
    fg,
    edtIn,
    edtOut
  );

  const pxPerCell = SMax / Math.max(gw, gh);
  const gridToU = (gx: number): number => (gx + 0.5) / gw;
  const gridToV = (gy: number): number => (gy + 0.5) / gh;
  const uToGridX = (u: number): number => Math.max(0, Math.min(gw - 1, Math.floor(u * gw)));
  const vToGridY = (v: number): number => Math.max(0, Math.min(gh - 1, Math.floor(v * gh)));

  // openHead reconstruction (Guard 5A)
  const isTransparentLineart =
    Boolean(facePlan.isTransparentLineart) || Boolean(facialProfile.isTransparentLineart);
  const meshSolidMask = new Uint8Array(fg);
  const openHeadMask = new Uint8Array(gw * gh);

  const hb = facePlan.headBoundsUV;
  const hx0 = Math.max(0, Math.floor(hb.minU * gw));
  const hx1 = Math.min(gw - 1, Math.ceil(hb.maxU * gw));
  const hy0 = Math.max(0, Math.floor(hb.minV * gh));
  const hy1 = Math.min(gh - 1, Math.ceil(hb.maxV * gh));

  if (isTransparentLineart) {
    // 4-connected flood fill from image borders across fg === 0
    const extAir = new Uint8Array(gw * gh);
    const bfsQ = new Int32Array(gw * gh);
    let qh = 0;
    let qt = 0;
    for (let x = 0; x < gw; x++) {
      if (fg[x] === 0 && extAir[x] === 0) {
        extAir[x] = 1;
        bfsQ[qt++] = x;
      }
      const bIdx = (gh - 1) * gw + x;
      if (fg[bIdx] === 0 && extAir[bIdx] === 0) {
        extAir[bIdx] = 1;
        bfsQ[qt++] = bIdx;
      }
    }
    for (let y = 0; y < gh; y++) {
      const lIdx = y * gw;
      if (fg[lIdx] === 0 && extAir[lIdx] === 0) {
        extAir[lIdx] = 1;
        bfsQ[qt++] = lIdx;
      }
      const rIdx = y * gw + (gw - 1);
      if (fg[rIdx] === 0 && extAir[rIdx] === 0) {
        extAir[rIdx] = 1;
        bfsQ[qt++] = rIdx;
      }
    }
    while (qh < qt) {
      const cur = bfsQ[qh++];
      const cx = cur % gw;
      const cy = (cur - cx) / gw;
      if (cx > 0 && fg[cur - 1] === 0 && extAir[cur - 1] === 0) {
        extAir[cur - 1] = 1;
        bfsQ[qt++] = cur - 1;
      }
      if (cx + 1 < gw && fg[cur + 1] === 0 && extAir[cur + 1] === 0) {
        extAir[cur + 1] = 1;
        bfsQ[qt++] = cur + 1;
      }
      if (cy > 0 && fg[cur - gw] === 0 && extAir[cur - gw] === 0) {
        extAir[cur - gw] = 1;
        bfsQ[qt++] = cur - gw;
      }
      if (cy + 1 < gh && fg[cur + gw] === 0 && extAir[cur + gw] === 0) {
        extAir[cur + gw] = 1;
        bfsQ[qt++] = cur + gw;
      }
    }

    let enclosedHeadPx = 0;
    for (let y = hy0; y <= hy1; y++) {
      for (let x = hx0; x <= hx1; x++) {
        const idx = y * gw + x;
        if (fg[idx] === 0 && extAir[idx] === 0) {
          openHeadMask[idx] = 1;
          meshSolidMask[idx] = 1;
          enclosedHeadPx++;
        }
      }
    }

    // Fallback for open-contour sketch head with stroke gap
    if (enclosedHeadPx < 16) {
      const cx = Math.max(1, (hb.centerU || 0.5 * (hb.minU + hb.maxU)) * gw);
      const cy = Math.max(1, (hb.centerV || 0.5 * (hb.minV + hb.maxV)) * gh);
      const rx = Math.max(4, (hx1 - hx0) * 0.44);
      const ry = Math.max(4, (hy1 - hy0) * 0.44);
      for (let y = hy0; y <= hy1; y++) {
        const dy = (y - cy) / ry;
        for (let x = hx0; x <= hx1; x++) {
          const dx = (x - cx) / rx;
          if (dx * dx + dy * dy <= 0.88) {
            const idx = y * gw + x;
            if (fg[idx] === 0) {
              openHeadMask[idx] = 1;
              meshSolidMask[idx] = 1;
            }
          }
        }
      }
    }
  }

  // Dual EDT on meshSolidMask so openHead vertices get smooth interior radius & outward normal
  const solidEdtIn = isTransparentLineart
    ? computeDualSidedEdtWithPad(gw, gh, meshSolidMask, 0)
    : edtIn;

  // Compute figure bounds in grid coords
  let figMinX = gw;
  let figMaxX = -1;
  let figMinY = gh;
  let figMaxY = -1;
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      if (meshSolidMask[y * gw + x] === 1) {
        if (x < figMinX) figMinX = x;
        if (x > figMaxX) figMaxX = x;
        if (y < figMinY) figMinY = y;
        if (y > figMaxY) figMaxY = y;
      }
    }
  }
  const figWpx = Math.max(8, (figMaxX - figMinX + 1) * pxPerCell);
  const figHpx = Math.max(8, (figMaxY - figMinY + 1) * pxPerCell);

  // Local sizing function h(u, v) in isotropic K03 units
  const isExtremeAspectStrip =
    Math.max(W / Math.max(1, H), H / Math.max(1, W)) > 2.5 && Math.min(W, H) <= 48;
  const headWpx = Math.max(8, (hb.maxU - hb.minU) * W);
  const headHpx = Math.max(8, (hb.maxV - hb.minV) * H);
  const headDensityTarget =
    Math.min(headWpx, headHpx) < 120
      ? STAGE1_HEAD_MIN_GRID_DENSITY + 12
      : STAGE1_HEAD_MIN_GRID_DENSITY + 2;
  const hStripPx = Math.max(2.5, Math.min(8.0, Math.min(figWpx, figHpx) / 4.0));
  const hHeadPx = isExtremeAspectStrip
    ? hStripPx
    : Math.max(1.2, Math.min(11.0, Math.min(headWpx, headHpx) / headDensityTarget));
  const isLargeCanvas = !isExtremeAspectStrip && SMax > 400;
  const hBodyPx = isExtremeAspectStrip
    ? hStripPx
    : isLargeCanvas
      ? Math.max(4.0, Math.min(28.0, Math.max(figWpx, figHpx) / 26))
      : Math.max(4.0, Math.min(20.0, Math.max(figWpx, figHpx) / 34));

  const isInsideHeadBoundsUV = (u: number, v: number, padUV = 0.0): boolean =>
    u >= hb.minU - padUV && u <= hb.maxU + padUV && v >= hb.minV - padUV && v <= hb.maxV + padUV;

  const localRadiusPx = (gx: number, gy: number): number => {
    // Use max interior radius in a 5x5 neighborhood so thick-body boundaries report their true local thickness
    // (whereas 1-2 px stick limbs stay <= 2.2 px across the entire 5x5 neighborhood).
    let maxSq = 0;
    for (let dy = -2; dy <= 2; dy++) {
      const ny = gy + dy;
      if (ny < 0 || ny >= gh) continue;
      const row = ny * gw;
      for (let dx = -2; dx <= 2; dx++) {
        const nx = gx + dx;
        if (nx < 0 || nx >= gw) continue;
        const d2 = solidEdtIn.distSq[row + nx];
        if (d2 > maxSq) maxSq = d2;
      }
    }
    return Math.sqrt(maxSq) * pxPerCell;
  };

  const targetEdgeLenIso = (u: number, v: number): number => {
    if (isExtremeAspectStrip) {
      return hStripPx / SMax;
    }
    const gx = uToGridX(u);
    const gy = vToGridY(v);
    const idx = gy * gw + gx;
    const rPx = localRadiusPx(gx, gy);
    if (isInsideHeadBoundsUV(u, v, 2 / SMax)) {
      if (fg[idx] === 1 && rPx <= 2.2 && isTransparentLineart) {
        return Math.max(0.95, Math.min(hHeadPx, 1.5)) / SMax;
      }
      return hHeadPx / SMax;
    }
    if (rPx > 0 && rPx <= 2.4) {
      // 1-2 px stick limbs: h_min_limb <= r_px (bounded >= 0.85 px to match strip width)
      const hLimbPx = Math.max(0.85, Math.min(1.4, rPx));
      return hLimbPx / SMax;
    }
    return hBodyPx / SMax;
  };

  // Extract boundary contour loops via Marching Squares
  const rawLoops = extractBoundaryLoopsFromField(gw, gh, meshSolidMask, cellMaxAlpha, openHeadMask);

  // Simplify & resample contour loops (preserving 1-2 px stick limbs without self-collapse)
  const rawSegments: Array<{
    ax: number;
    ay: number;
    bx: number;
    by: number;
    tag: number;
    splittable: boolean;
  }> = [];

  for (const loop of rawLoops) {
    if (loop.length < 3) continue;

    // Compute signed area in grid coords (>0 = outer foreground loop, <0 = interior air hole loop)
    let loopSignedArea = 0;
    for (let i = 0; i < loop.length; i++) {
      const p0 = loop[i];
      const p1 = loop[(i + 1) % loop.length];
      loopSignedArea += p0.x * p1.y - p1.x * p0.y;
    }
    loopSignedArea *= 0.5;
    const isHoleLoop = loopSignedArea < 0;

    // Adaptive RDP simplification preserving thin limbs & concave notches (no air bridging)
    const rdpSimplify = (pts: ContourPoint[], start: number, end: number, out: ContourPoint[]): void => {
      if (end <= start + 1) return;
      const ax = pts[start].x;
      const ay = pts[start].y;
      const bx = pts[end].x;
      const by = pts[end].y;
      const dx = bx - ax;
      const dy = by - ay;
      const len = Math.hypot(dx, dy);

      let maxD = -1;
      let maxIdx = -1;
      for (let i = start + 1; i < end; i++) {
        const px = pts[i].x;
        const py = pts[i].y;
        const d =
          len > 1e-6
            ? Math.abs(dy * px - dx * py + bx * ay - by * ax) / len
            : Math.hypot(px - ax, py - ay);
        if (d > maxD) {
          maxD = d;
          maxIdx = i;
        }
      }

      if (maxIdx > start && maxIdx < end) {
        const mx = Math.max(0, Math.min(gw - 1, Math.round(pts[maxIdx].x)));
        const my = Math.max(0, Math.min(gh - 1, Math.round(pts[maxIdx].y)));
        const rGrid = localRadiusPx(mx, my) / pxPerCell;
        const eps = rGrid > 2.4 ? Math.max(0.32, Math.min(0.72, Math.max(gw, gh) / 560)) : 0.28;
        if (maxD > eps) {
          rdpSimplify(pts, start, maxIdx, out);
          out.push(pts[maxIdx]);
          rdpSimplify(pts, maxIdx, end, out);
        }
      }
    };

    const simplified: ContourPoint[] = [loop[0]];
    const midIdx = loop.length >> 1;
    rdpSimplify(loop, 0, midIdx, simplified);
    simplified.push(loop[midIdx]);
    rdpSimplify(loop, midIdx, loop.length - 1, simplified);
    if (simplified.length < 3) {
      if (isHoleLoop && loop.length >= 3) {
        // Preserve tiny interior air hole loops (e.g. 1-cell pinholes) so CDT never webs across them
        simplified.length = 0;
        if (loop.length <= 6) {
          for (const pt of loop) simplified.push(pt);
        } else {
          for (let k = 0; k < 4; k++) {
            simplified.push(loop[Math.floor((k * loop.length) / 4)]);
          }
        }
      } else {
        continue;
      }
    }

    // Prune shallow turns (< 24 deg) that create obtuse boundary ear triangles (< 25 deg)
    const pruned: ContourPoint[] = [];
    for (let i = 0; i < simplified.length; i++) {
      const prev = simplified[(i - 1 + simplified.length) % simplified.length];
      const cur = simplified[i];
      const next = simplified[(i + 1) % simplified.length];
      const v1x = cur.x - prev.x;
      const v1y = cur.y - prev.y;
      const v2x = next.x - cur.x;
      const v2y = next.y - cur.y;
      const l1 = Math.hypot(v1x, v1y);
      const l2 = Math.hypot(v2x, v2y);
      if (l1 > 1e-6 && l2 > 1e-6) {
        const cosT = (v1x * v2x + v1y * v2y) / (l1 * l2);
        // If turn angle < 22 deg and combined chord <= 3.5 cells, drop redundant vertex
        if (cosT > 0.927 && l1 + l2 < 4.5) continue;
      }
      pruned.push(cur);
    }
    const baseLoop = pruned.length >= 3 ? pruned : simplified;

    // Decimate segments shorter than local target edge length while preserving sharp turns & concave notches
    const decimated: ContourPoint[] = [];
    const emitDecimatedSpan = (startIdx: number, endIdx: number, isClosing: boolean): void => {
      const pStart = baseLoop[startIdx];
      const pEnd = baseLoop[endIdx % baseLoop.length];
      const spanEnd = isClosing ? baseLoop.length : endIdx;
      let maxD = -1;
      let bestK = -1;
      for (let k = startIdx + 1; k < spanEnd; k++) {
        const pk = baseLoop[k];
        const dx = pEnd.x - pStart.x;
        const dy = pEnd.y - pStart.y;
        const l2 = dx * dx + dy * dy;
        let d: number;
        if (l2 < 1e-12) {
          d = Math.hypot(pk.x - pStart.x, pk.y - pStart.y);
        } else {
          const t = Math.max(0, Math.min(1, ((pk.x - pStart.x) * dx + (pk.y - pStart.y) * dy) / l2));
          d = Math.hypot(pk.x - (pStart.x + t * dx), pk.y - (pStart.y + t * dy));
        }
        if (d > maxD) {
          maxD = d;
          bestK = k;
        }
      }
      if (bestK > startIdx && maxD > 0.85) {
        const mx = Math.max(0, Math.min(gw - 1, Math.round(0.5 * (pStart.x + pEnd.x))));
        const my = Math.max(0, Math.min(gh - 1, Math.round(0.5 * (pStart.y + pEnd.y))));
        const midIsAir = meshSolidMask[my * gw + mx] === 0;
        if (midIsAir || maxD > 1.45) {
          const d1 = Math.hypot(baseLoop[bestK].x - pStart.x, baseLoop[bestK].y - pStart.y);
          const d2 = Math.hypot(pEnd.x - baseLoop[bestK].x, pEnd.y - baseLoop[bestK].y);
          if (Math.min(d1, d2) >= 0.85 || maxD > 1.35) {
            emitDecimatedSpan(startIdx, bestK, false);
            emitDecimatedSpan(bestK, endIdx, isClosing);
            return;
          }
        }
      }
      if (!isClosing) {
        decimated.push(pEnd);
      }
    };

    decimated.push(baseLoop[0]);
    let lastDecIdx = 0;
    for (let i = 1; i < baseLoop.length; i++) {
      const last = decimated[decimated.length - 1];
      const cur = baseLoop[i];
      const next = baseLoop[(i + 1) % baseLoop.length];
      const u = gridToU(cur.x);
      const v = gridToV(cur.y);
      const hIso = targetEdgeLenIso(u, v);
      const gx = Math.max(0, Math.min(gw - 1, Math.round(cur.x)));
      const gy = Math.max(0, Math.min(gh - 1, Math.round(cur.y)));
      const rGrid = localRadiusPx(gx, gy) / pxPerCell;
      const minStepGrid =
        rGrid > 2.4
          ? Math.max(1.6, ((hIso * SMax) / pxPerCell) * 0.55)
          : Math.max(0.75, ((hIso * SMax) / pxPerCell) * 0.72);
      const dPrev = Math.hypot(cur.x - last.x, cur.y - last.y);

      const v1x = cur.x - last.x;
      const v1y = cur.y - last.y;
      const v2x = next.x - cur.x;
      const v2y = next.y - cur.y;
      const l1 = Math.hypot(v1x, v1y);
      const l2 = Math.hypot(v2x, v2y);
      let isSharpTurn = false;
      if (l1 > 1e-6 && l2 > 1e-6) {
        const cosT = (v1x * v2x + v1y * v2y) / (l1 * l2);
        if (cosT < 0.78) isSharpTurn = true;
      }

      const sharpMin = rGrid > 2.4 ? Math.max(1.2, minStepGrid * 0.65) : 0.70;
      if (dPrev >= minStepGrid || (isSharpTurn && dPrev >= sharpMin)) {
        emitDecimatedSpan(lastDecIdx, i, false);
        lastDecIdx = i;
      }
    }
    if (lastDecIdx < baseLoop.length - 1) {
      emitDecimatedSpan(lastDecIdx, 0, true);
    }
    if (isHoleLoop && baseLoop.length <= 6) {
      decimated.length = 0;
      for (const pt of baseLoop) decimated.push(pt);
    }
    if (decimated.length < 3) {
      if (isHoleLoop && baseLoop.length >= 3) {
        decimated.length = 0;
        for (const pt of baseLoop) decimated.push(pt);
      } else {
        continue;
      }
    }
    // Drop closing point if too close to start
    const first = decimated[0];
    const last = decimated[decimated.length - 1];
    if (Math.hypot(last.x - first.x, last.y - first.y) < 0.35 && decimated.length > 3) {
      decimated.pop();
    }

    // Resample overly long edges
    for (let i = 0; i < decimated.length; i++) {
      const p0 = decimated[i];
      const p1 = decimated[(i + 1) % decimated.length];
      const u0 = gridToU(p0.x);
      const v0 = gridToV(p0.y);
      const u1 = gridToU(p1.x);
      const v1 = gridToV(p1.y);
      const ax = uvToIsoX(u0);
      const ay = uvToIsoY(v0);
      const bx = uvToIsoX(u1);
      const by = uvToIsoY(v1);
      const lenIso = Math.hypot(bx - ax, by - ay);
      const hMid = targetEdgeLenIso(0.5 * (u0 + u1), 0.5 * (v0 + v1));
      const divs = Math.max(1, Math.min(16, Math.ceil(lenIso / Math.max(hMid * 1.55, 0.8 / SMax))));
      for (let d = 0; d < divs; d++) {
        const t0 = d / divs;
        const t1 = (d + 1) / divs;
        rawSegments.push({
          ax: ax + (bx - ax) * t0,
          ay: ay + (by - ay) * t0,
          bx: ax + (bx - ax) * t1,
          by: ay + (by - ay) * t1,
          tag: TAG_SILHOUETTE,
          splittable: true,
        });
      }
    }
  }

  // Facial PSLG loops (eyes, brows, rigid accessories, bangs, Mod B mouth box)
  const isModB = facialProfile.mouthRealityMode === 'B_open_cavity';
  const hasSlitPairs = facePlan.lipSlitPairsUV.length >= 2;
  const isZeroAreaSlitMode = hasSlitPairs && !isModB;

  const accessoryLoops: Float32Array[] = [];
  const bangsLoops: Float32Array[] = [];
  const browLoops: Float32Array[] = [];
  const eyeLoops: Array<{ role: FacePartRole; pts: Float32Array }> = [];
  const mouthCavLoops: Float32Array[] = [];

  // For hat/horns rigid accessories, their outer top/left/right boundaries coincide with the silhouette;
  // only the interior brim line (v = maxV) separates role=4 hat/horns from role=0 skin without grazing slivers.
  const expandedRigidBoxes = facePlan.rigidAccessoryBoxesUV.map((box) => {
    if (box.kind === 'hat' || box.kind === 'horns') {
      const padU = 1.5 / W;
      const padV = 1.5 / H;
      return {
        ...box,
        minU: Math.max(0, box.minU - padU),
        minV: Math.max(0, box.minV - padV),
        maxU: Math.min(1, box.maxU + padU),
        maxV: box.maxV,
      };
    }
    return box;
  });

  for (const loop of facePlan.pslgLoops) {
    let pts = loop.pointsUV;
    const nPts = Math.floor(pts.length / 2);
    if (nPts < 2 || (loop.closed && nPts < 3)) continue;

    // Skip open Mod A/hinge role=3 polyline here because we insert the exact 7-pair slit chain below
    if (loop.role === 3 && !loop.closed && isZeroAreaSlitMode) continue;

    let isHatOrHornsSep = false;
    if (loop.role === 4) {
      if (nPts === 4 && loop.closed) {
        const minU = Math.min(pts[0], pts[2], pts[4], pts[6]);
        const maxU = Math.max(pts[0], pts[2], pts[4], pts[6]);
        const minV = Math.min(pts[1], pts[3], pts[5], pts[7]);
        const match = expandedRigidBoxes.find(
          (b) =>
            (b.kind === 'hat' || b.kind === 'horns') &&
            Math.abs(b.minU - (minU - 1.5 / W)) < 3 / W &&
            Math.abs(b.maxU - (maxU + 1.5 / W)) < 3 / W &&
            Math.abs(b.minV - (minV - 1.5 / H)) < 3 / H
        );
        if (match) {
          // Insert interior horizontal brim separator for hat (skip redundant horns box edge when hat exists)
          const hasHat = expandedRigidBoxes.some((b) => b.kind === 'hat');
          if (match.kind === 'hat' || !hasHat) {
            pts = new Float32Array([match.minU, match.maxV, match.maxU, match.maxV]);
          } else {
            pts = new Float32Array(0);
          }
          isHatOrHornsSep = true;
        }
      }
      if (!isHatOrHornsSep) accessoryLoops.push(pts);
    }
    else if (loop.role === 6 && loop.closed) {
      // Expand outer top/side corners of bangs slightly (0.85 px) so they meet the outer hair silhouette cleanly
      // without creating a 0.35 px parallel sliver along the temples/crown, while preserving the lower forehead fringe.
      let bMinU = 1, bMaxU = 0, bMinV = 1;
      for (let i = 0; i < nPts; i++) {
        const u = pts[i * 2], v = pts[i * 2 + 1];
        if (u < bMinU) bMinU = u;
        if (u > bMaxU) bMaxU = u;
        if (v < bMinV) bMinV = v;
      }
      const adj = new Float32Array(pts.length);
      for (let i = 0; i < nPts; i++) {
        let u = pts[i * 2];
        let v = pts[i * 2 + 1];
        if (Math.abs(u - bMinU) < 1.0 / W) u = Math.max(0, u - 0.85 / W);
        else if (Math.abs(u - bMaxU) < 1.0 / W) u = Math.min(1, u + 0.85 / W);
        if (Math.abs(v - bMinV) < 1.0 / H) v = Math.max(0, v - 0.85 / H);
        adj[i * 2] = u;
        adj[i * 2 + 1] = v;
      }
      pts = adj;
      bangsLoops.push(pts);
    }
    else if (loop.role === 7) browLoops.push(pts);
    else if (loop.role === 1 || loop.role === 2) eyeLoops.push({ role: loop.role, pts });
    else if (loop.role === 3 && loop.closed) mouthCavLoops.push(pts);

    const nLoopPts = Math.floor(pts.length / 2);
    const segCount = !isHatOrHornsSep && loop.closed ? nLoopPts : nLoopPts - 1;
    for (let i = 0; i < segCount; i++) {
      const j = (i + 1) % nLoopPts;
      const u0 = pts[i * 2];
      const v0 = pts[i * 2 + 1];
      const u1 = pts[j * 2];
      const v1 = pts[j * 2 + 1];
      const ax = uvToIsoX(u0);
      const ay = uvToIsoY(v0);
      const bx = uvToIsoX(u1);
      const by = uvToIsoY(v1);
      const lenIso = Math.hypot(bx - ax, by - ay);
      if (lenIso < 1e-6) continue;
      const hMid = Math.max(hHeadPx / SMax, 1.5 / SMax);
      const divs = Math.max(1, Math.min(16, Math.ceil(lenIso / (hMid * 1.4))));
      for (let d = 0; d < divs; d++) {
        const t0 = d / divs;
        const t1 = (d + 1) / divs;
        rawSegments.push({
          ax: ax + (bx - ax) * t0,
          ay: ay + (by - ay) * t0,
          bx: ax + (bx - ax) * t1,
          by: ay + (by - ay) * t1,
          tag: TAG_FACIAL_PSLG,
          splittable: true,
        });
      }
    }
  }

  // Build lip slit / Gamma_split iso polyline
  let lipSlitPtsIso: Array<{ x: number; y: number }> = [];
  if (hasSlitPairs) {
    const rawPts = facePlan.lipSlitPairsUV.map((p) => ({
      x: uvToIsoX(p.upper.x),
      y: uvToIsoY(p.upper.y),
    }));
    // Ensure left-to-right ordering so +y (lower jaw) corresponds consistently to orient2d > 0
    if (rawPts[rawPts.length - 1].x < rawPts[0].x) rawPts.reverse();
    lipSlitPtsIso = isZeroAreaSlitMode ? resamplePolylineUV(rawPts, 7) : rawPts;
  }

  // Planarization of all PSLG segments
  const planar = buildPlanarPslg(
    [],
    [],
    rawSegments,
    lipSlitPtsIso,
    isZeroAreaSlitMode,
    isModB,
    SMax
  );

  // Build spatial segment grid for fast O(1) interior Steiner clearance checks
  const clearGridRes = 24;
  const clearBuckets: number[][] = Array.from({ length: clearGridRes * clearGridRes }, () => []);
  const isoToClearCellX = (xIso: number): number =>
    Math.max(0, Math.min(clearGridRes - 1, Math.floor((xIso + 0.5) * clearGridRes)));
  const isoToClearCellY = (yIso: number): number =>
    Math.max(0, Math.min(clearGridRes - 1, Math.floor((yIso + 0.5) * clearGridRes)));
  for (let i = 0; i < planar.edges.length; i++) {
    const e = planar.edges[i];
    const x0 = planar.coordsX[e.a];
    const y0 = planar.coordsY[e.a];
    const x1 = planar.coordsX[e.b];
    const y1 = planar.coordsY[e.b];
    const gx0 = isoToClearCellX(Math.min(x0, x1));
    const gx1 = isoToClearCellX(Math.max(x0, x1));
    const gy0 = isoToClearCellY(Math.min(y0, y1));
    const gy1 = isoToClearCellY(Math.max(y0, y1));
    for (let gy = gy0; gy <= gy1; gy++) {
      for (let gx = gx0; gx <= gx1; gx++) {
        clearBuckets[gy * clearGridRes + gx].push(i);
      }
    }
  }
  const clearEdgeStamp = new Int32Array(planar.edges.length);
  let clearQueryId = 0;

  const minSteinerClearance = (xIso: number, yIso: number, hLocalIso: number): boolean => {
    const thresh = hLocalIso * 0.42;
    const threshSq = thresh * thresh;
    const gx0 = isoToClearCellX(xIso - thresh);
    const gx1 = isoToClearCellX(xIso + thresh);
    const gy0 = isoToClearCellY(yIso - thresh);
    const gy1 = isoToClearCellY(yIso + thresh);
    clearQueryId++;
    for (let gy = gy0; gy <= gy1; gy++) {
      for (let gx = gx0; gx <= gx1; gx++) {
        const bucket = clearBuckets[gy * clearGridRes + gx];
        for (let bi = 0; bi < bucket.length; bi++) {
          const ei = bucket[bi];
          if (clearEdgeStamp[ei] === clearQueryId) continue;
          clearEdgeStamp[ei] = clearQueryId;
          const e = planar.edges[ei];
          const d2 = distToSegmentSq(
            xIso,
            yIso,
            planar.coordsX[e.a],
            planar.coordsY[e.a],
            planar.coordsX[e.b],
            planar.coordsY[e.b]
          );
          if (d2 < threshSq) return false;
        }
      }
    }
    return true;
  };

  // Seed interior Steiner points:
  // 1) Head >= 24x24 minimum UV grid density (Guard 10A, FC-12)
  const steinerX: number[] = [];
  const steinerY: number[] = [];
  const headCols = isExtremeAspectStrip
    ? Math.max(2, Math.round(headWpx / hHeadPx))
    : Math.max(headDensityTarget, Math.ceil(headWpx / hHeadPx));
  const headRows = isExtremeAspectStrip
    ? Math.max(2, Math.round(headHpx / hHeadPx))
    : Math.max(headDensityTarget, Math.ceil(headHpx / hHeadPx));
  const headGridDu = (hb.maxU - hb.minU) / headCols;
  const headGridDv = (hb.maxV - hb.minV) / headRows;
  const headStepIso = Math.min(headGridDu * (W / SMax), headGridDv * (H / SMax));

  for (let r = 0; r <= headRows; r++) {
    const v = hb.minV + (r + 0.5 * (r < headRows ? 0 : -0.2)) * headGridDv;
    if (v < hb.minV || v > hb.maxV) continue;
    for (let c = 0; c <= headCols; c++) {
      const u = hb.minU + (c + ((r & 1) * 0.25)) * headGridDu;
      if (u < hb.minU || u > hb.maxU) continue;
      const gx = uToGridX(u);
      const gy = vToGridY(v);
      const idx = gy * gw + gx;
      if (meshSolidMask[idx] !== 1) continue;
      const xIso = uvToIsoX(u);
      const yIso = uvToIsoY(v);
      if (minSteinerClearance(xIso, yIso, headStepIso)) {
        steinerX.push(xIso);
        steinerY.push(yIso);
      }
    }
  }

  // 2) Body staggered interior points outside head
  const bodyDu = hBodyPx / W;
  const bodyDv = hBodyPx / H;
  const figMinU = figMinX / gw;
  const figMaxU = (figMaxX + 1) / gw;
  const figMinV = figMinY / gh;
  const figMaxV = (figMaxY + 1) / gh;
  const bodyStepIso = hBodyPx / SMax;

  let rowIdx = 0;
  for (let v = figMinV + bodyDv * 0.5; v < figMaxV; v += bodyDv * 0.866) {
    const offsetU = (rowIdx & 1) * bodyDu * 0.5;
    rowIdx++;
    for (let u = figMinU + offsetU + bodyDu * 0.5; u < figMaxU; u += bodyDu) {
      if (isInsideHeadBoundsUV(u, v, 0.004)) continue;
      const gx = uToGridX(u);
      const gy = vToGridY(v);
      const idx = gy * gw + gx;
      if (meshSolidMask[idx] !== 1) continue;
      // Keep >= 3 px socket clearance / thin-limb margin from boundary
      const rPx = Math.sqrt(solidEdtIn.distSq[idx]) * pxPerCell;
      if (rPx < 2.1) continue;
      const xIso = uvToIsoX(u);
      const yIso = uvToIsoY(v);
      if (minSteinerClearance(xIso, yIso, bodyStepIso)) {
        steinerX.push(xIso);
        steinerY.push(yIso);
      }
    }
  }

  // Also include medial skeleton seeds in moderately thick limbs/joints with socket clearance >= 3.0 px
  const medialStepPx = isLargeCanvas ? Math.max(4.0, hBodyPx * 1.1) : Math.max(3.0, hBodyPx * 0.85);
  const medialCellStride = Math.max(2, Math.round(medialStepPx / pxPerCell));
  for (let gy = 1; gy < gh - 1; gy += medialCellStride) {
    for (let gx = 1; gx < gw - 1; gx += medialCellStride) {
      const idx = gy * gw + gx;
      if (medialSkeleton[idx] === 0) continue;
      const rPx = Math.sqrt(solidEdtIn.distSq[idx]) * pxPerCell;
      if (rPx < 3.0) continue;
      const u = gridToU(gx);
      const v = gridToV(gy);
      if (isInsideHeadBoundsUV(u, v, 0.004)) continue;
      const xIso = uvToIsoX(u);
      const yIso = uvToIsoY(v);
      if (minSteinerClearance(xIso, yIso, 2.8 / SMax)) {
        steinerX.push(xIso);
        steinerY.push(yIso);
      }
    }
  }

  // =========================================================================
  // BUILD BOWYER-WATSON CDT & RECOVER CONSTRAINED PSLG SEGMENTS
  // =========================================================================
  const cdt = new DynamicCdt(4096);
  const pslgToCdtVert = new Int32Array(planar.coordsX.length).fill(-1);

  // Insert all PSLG vertices first
  for (let i = 0; i < planar.coordsX.length; i++) {
    pslgToCdtVert[i] = cdt.insertPoint(planar.coordsX[i], planar.coordsY[i], false);
  }
  // Insert Steiner points
  const maxTotalVerts = 50000;
  for (let i = 0; i < steinerX.length && cdt.vx.length < maxTotalVerts; i++) {
    cdt.insertPoint(steinerX[i], steinerY[i], false);
  }

  // Recover all constrained segments
  for (const e of planar.edges) {
    const va = pslgToCdtVert[e.a];
    const vb = pslgToCdtVert[e.b];
    if (va >= 0 && vb >= 0 && va !== vb) {
      cdt.recoverSegment(va, vb, e.tag, e.splittable);
    }
  }

  // Helper: checks if triangle barycenter is solid interior (or openHead)
  const isTriangleSolidCenter = (t: number): boolean => {
    const b = t * 3;
    const v0 = cdt.tv[b];
    const v1 = cdt.tv[b + 1];
    const v2 = cdt.tv[b + 2];
    if (v0 < 3 || v1 < 3 || v2 < 3) return false;
    const cu = isoToU((cdt.vx[v0] + cdt.vx[v1] + cdt.vx[v2]) / 3);
    const cv = isoToV((cdt.vy[v0] + cdt.vy[v1] + cdt.vy[v2]) / 3);
    if (cu < 0 || cu > 1 || cv < 0 || cv > 1) return false;
    const gx = uToGridX(cu);
    const gy = vToGridY(cv);
    const idx = gy * gw + gx;
    const isOpenHeadCell = (cuVal: number, cvVal: number, cellIdx: number): boolean =>
      isTransparentLineart &&
      (openHeadMask[cellIdx] === 1 || sampleBilinearMask(openHeadMask, gw, gh, cuVal, cvVal) >= 0.5);

    if (isOpenHeadCell(cu, cv, idx)) return true;
    if (meshSolidMask[idx] === 1) {
      // On very thin diagonal strokes, verify bilinear alpha >= 4 or nearby solid cell
      if (sampleBilinearAlpha(rgba, W, H, cu, cv) >= 4) return true;
    }
    // Check if inside an explicit facial PSLG loop (e.g. eye/mouth/hat inside openHead)
    if (isTransparentLineart && isInsideHeadBoundsUV(cu, cv, 0.002)) {
      for (const el of eyeLoops) {
        if (pointInPolygonUV(cu, cv, el.pts)) return true;
      }
    }
    return false;
  };

  // O(T) Dual-Graph BFS Exterior Air Culling
  const computeExteriorAirMask = (peelPasses = 8): Uint8Array => {
    const isExt = new Uint8Array(cdt.triCount);
    const q = new Int32Array(cdt.triCount);
    let qh = 0;
    let qt = 0;

    // Seed 1: all triangles touching super-triangle vertices 0,1,2
    for (let t = 0; t < cdt.triCount; t++) {
      if (cdt.alive[t] === 0) {
        isExt[t] = 1;
        continue;
      }
      const b = t * 3;
      if (cdt.tv[b] < 3 || cdt.tv[b + 1] < 3 || cdt.tv[b + 2] < 3) {
        isExt[t] = 1;
        q[qt++] = t;
      }
    }

    // BFS across unconstrained (and non-silhouette) dual edges
    while (qh < qt) {
      const t = q[qh++];
      const b = t * 3;
      for (let k = 0; k < 3; k++) {
        const nb = cdt.tn[b + k];
        if (nb < 0 || cdt.alive[nb] === 0 || isExt[nb] === 1) continue;
        const u = cdt.tv[b + ((k + 1) % 3)];
        const v = cdt.tv[b + ((k + 2) % 3)];
        const cMeta = cdt.constrainedEdges.get(cdt.edgeKey(u, v));
        if (cMeta && (cMeta.tag & TAG_SILHOUETTE) !== 0) continue;
        isExt[nb] = 1;
        q[qt++] = nb;
      }
    }

    // Seed 2: interior air hole pockets bounded by silhouette loops (component-level air fraction > 0.65)
    const compVis = new Uint8Array(cdt.triCount);
    for (let t = 0; t < cdt.triCount; t++) {
      if (cdt.alive[t] === 0 || isExt[t] === 1 || compVis[t] === 1) continue;
      const compTris: number[] = [];
      let cqH = 0;
      let cqT = 0;
      compVis[t] = 1;
      q[cqT++] = t;
      let solidArea = 0;
      let airArea = 0;

      while (cqH < cqT) {
        const cur = q[cqH++];
        compTris.push(cur);
        const cb = cur * 3;
        const a = cdt.tv[cb];
        const b = cdt.tv[cb + 1];
        const c = cdt.tv[cb + 2];
        const area2 = Math.abs(
          (cdt.vx[b] - cdt.vx[a]) * (cdt.vy[c] - cdt.vy[a]) -
          (cdt.vy[b] - cdt.vy[a]) * (cdt.vx[c] - cdt.vx[a])
        );
        if (isTriangleSolidCenter(cur)) solidArea += area2;
        else airArea += area2;

        for (let k = 0; k < 3; k++) {
          const nb = cdt.tn[cb + k];
          if (nb < 0 || cdt.alive[nb] === 0 || isExt[nb] === 1 || compVis[nb] === 1) continue;
          const u = cdt.tv[cb + ((k + 1) % 3)];
          const v = cdt.tv[cb + ((k + 2) % 3)];
          const cMeta = cdt.constrainedEdges.get(cdt.edgeKey(u, v));
          if (cMeta && (cMeta.tag & TAG_SILHOUETTE) !== 0) continue;
          compVis[nb] = 1;
          q[cqT++] = nb;
        }
      }

      const tot = solidArea + airArea;
      if (tot <= 1e-18 || airArea / tot > 0.65) {
        for (let i = 0; i < compTris.length; i++) {
          isExt[compTris[i]] = 1;
        }
      }
    }

    // Seed 3: boundary peel for concave air slivers or zero-area collinear boundary ears touching exterior
    for (let pass = 0; pass < peelPasses; pass++) {
      let peeledAny = false;
      for (let t = 0; t < cdt.triCount; t++) {
        if (cdt.alive[t] === 0 || isExt[t] === 1) continue;
        const tb = t * 3;
        let touchesExt = false;
        for (let k = 0; k < 3; k++) {
          const nb = cdt.tn[tb + k];
          if (nb < 0 || isExt[nb] === 1) {
            touchesExt = true;
            break;
          }
        }
        if (!touchesExt) continue;
        const v0 = cdt.tv[tb];
        const v1 = cdt.tv[tb + 1];
        const v2 = cdt.tv[tb + 2];
        const ang = computeMinTriangleAngleDeg(
          cdt.vx[v0],
          cdt.vy[v0],
          cdt.vx[v1],
          cdt.vy[v1],
          cdt.vx[v2],
          cdt.vy[v2]
        );
        if (ang < 1.5 || !isTriangleSolidCenter(t)) {
          isExt[t] = 1;
          peeledAny = true;
        }
      }
      if (!peeledAny) break;
    }

    return isExt;
  };

  // =========================================================================
  // RUPPERT / CHEW CIRCUMCENTER + UNGOR OFF-CENTER REFINEMENT (>= 25.0°)
  // =========================================================================
  const minSegLenIso = 0.65 / SMax;
  const maxSteinerRefinement = 2000;
  let refinementAdded = 0;
  let extMask = computeExteriorAirMask(2);

  for (let round = 0; round < 36 && refinementAdded < maxSteinerRefinement; round++) {
    const batchTris: number[] = [];
    const minEdgeThreshSq = (minSegLenIso * 0.55) * (minSegLenIso * 0.55);
    for (let t = 0; t < cdt.triCount && batchTris.length < 96; t++) {
      if (cdt.alive[t] === 0 || extMask[t] === 1) continue;
      const b = t * 3;
      const v0 = cdt.tv[b];
      const v1 = cdt.tv[b + 1];
      const v2 = cdt.tv[b + 2];
      const ax = cdt.vx[v0];
      const ay = cdt.vy[v0];
      const bx = cdt.vx[v1];
      const by = cdt.vy[v1];
      const cx = cdt.vx[v2];
      const cy = cdt.vy[v2];
      const l01Sq = (bx - ax) * (bx - ax) + (by - ay) * (by - ay);
      const l12Sq = (cx - bx) * (cx - bx) + (cy - by) * (cy - by);
      const l20Sq = (ax - cx) * (ax - cx) + (ay - cy) * (ay - cy);
      if (l01Sq < minEdgeThreshSq || l12Sq < minEdgeThreshSq || l20Sq < minEdgeThreshSq) continue;
      if (computeMinTriangleAngleDeg(ax, ay, bx, by, cx, cy) < STAGE1_MIN_TRIANGLE_ANGLE_DEG + 0.05) {
        batchTris.push(t);
      }
    }

    if (batchTris.length === 0) break;

    let madeProgress = false;
    for (const t of batchTris) {
      if (cdt.alive[t] === 0 || refinementAdded >= maxSteinerRefinement) continue;
      const b = t * 3;
      const v0 = cdt.tv[b];
      const v1 = cdt.tv[b + 1];
      const v2 = cdt.tv[b + 2];
      const ax = cdt.vx[v0];
      const ay = cdt.vy[v0];
      const bx = cdt.vx[v1];
      const by = cdt.vy[v1];
      const cx = cdt.vx[v2];
      const cy = cdt.vy[v2];
      if (computeMinTriangleAngleDeg(ax, ay, bx, by, cx, cy) >= STAGE1_MIN_TRIANGLE_ANGLE_DEG + 0.15) {
        continue;
      }

      const l01 = Math.hypot(bx - ax, by - ay);
      const l12 = Math.hypot(cx - bx, cy - by);
      const l20 = Math.hypot(ax - cx, ay - cy);
      const minEdge = Math.min(l01, l12, l20);
      const maxEdge = Math.max(l01, l12, l20);

      // Compute candidate Steiner point: circumcenter, or Ungor off-center if triangle is needle/obtuse or cc outside
      let sx = 0;
      let sy = 0;
      let hasCandidate = false;
      const cc = computeCircumcenter(ax, ay, bx, by, cx, cy);
      if (cc) {
        sx = cc.x;
        sy = cc.y;
        hasCandidate = true;
      }

      // Check encroachment ONLY on true diametral circle (dot < -eps) of splittable constrained edges >= 1.8 * minSegLenIso
      let encroachedU = -1;
      let encroachedV = -1;
      let minEncroachDistSq = Infinity;
      const checkEncroachEdge = (eu: number, ev: number): void => {
        if (!hasCandidate) return;
        const cMeta = cdt.constrainedEdges.get(cdt.edgeKey(eu, ev));
        if (!cMeta || !cMeta.splittable) return;
        const segLen = Math.hypot(cdt.vx[ev] - cdt.vx[eu], cdt.vy[ev] - cdt.vy[eu]);
        if (segLen < minSegLenIso * 2.0) return;
        const dot =
          (cdt.vx[eu] - sx) * (cdt.vx[ev] - sx) +
          (cdt.vy[eu] - sy) * (cdt.vy[ev] - sy);
        if (dot < -(segLen * segLen * 0.02)) {
          const d2 = distToSegmentSq(sx, sy, cdt.vx[eu], cdt.vy[eu], cdt.vx[ev], cdt.vy[ev]);
          if (d2 < minEncroachDistSq) {
            minEncroachDistSq = d2;
            encroachedU = eu;
            encroachedV = ev;
          }
        }
      };

      for (let k = 0; k < 3; k++) {
        checkEncroachEdge(cdt.tv[b + ((k + 1) % 3)], cdt.tv[b + ((k + 2) % 3)]);
        const nb = cdt.tn[b + k];
        if (nb >= 0 && cdt.alive[nb] === 1) {
          const nbB = nb * 3;
          for (let nk = 0; nk < 3; nk++) {
            checkEncroachEdge(cdt.tv[nbB + ((nk + 1) % 3)], cdt.tv[nbB + ((nk + 2) % 3)]);
          }
        }
      }

      if (encroachedU >= 0) {
        const mv = cdt.splitConstrainedEdge(encroachedU, encroachedV);
        if (mv >= 0) {
          refinementAdded++;
          madeProgress = true;
          continue;
        }
      }

      // Check if cc lies strictly inside solid domain and isn't too close to any vertex/constraint
      let inserted = false;
      const isSafeSteiner = (px: number, py: number, locT: number): { ok: boolean; splitU: number; splitV: number } => {
        const lb = locT * 3;
        for (let k = 0; k < 3; k++) {
          const vk = cdt.tv[lb + k];
          if (Math.hypot(px - cdt.vx[vk], py - cdt.vy[vk]) < minSegLenIso * 0.60) {
            return { ok: false, splitU: -1, splitV: -1 };
          }
          const eu = cdt.tv[lb + ((k + 1) % 3)];
          const ev = cdt.tv[lb + ((k + 2) % 3)];
          const cMeta = cdt.constrainedEdges.get(cdt.edgeKey(eu, ev));
          if (cMeta) {
            const segL = Math.hypot(cdt.vx[ev] - cdt.vx[eu], cdt.vy[ev] - cdt.vy[eu]);
            const d2 = distToSegmentSq(px, py, cdt.vx[eu], cdt.vy[eu], cdt.vx[ev], cdt.vy[ev]);
            const minClear = cMeta.splittable
              ? Math.max(minSegLenIso * 0.60, Math.min(segL * 0.24, 0.8 / SMax))
              : Math.max(minSegLenIso * 0.70, segL * 0.34);
            if (d2 < minClear * minClear) {
              return {
                ok: false,
                splitU: cMeta.splittable && segL >= minSegLenIso * 1.9 ? eu : -1,
                splitV: ev,
              };
            }
          }
        }
        // Also enforce clearance from non-splittable lip slit edges even across adjacent triangles
        for (let i = 0; i < planar.slitChainVerts.length - 1; i++) {
          const va = pslgToCdtVert[planar.slitChainVerts[i]];
          const vb = pslgToCdtVert[planar.slitChainVerts[i + 1]];
          if (va >= 0 && vb >= 0) {
            const segL = Math.hypot(cdt.vx[vb] - cdt.vx[va], cdt.vy[vb] - cdt.vy[va]);
            const d2 = distToSegmentSq(px, py, cdt.vx[va], cdt.vy[va], cdt.vx[vb], cdt.vy[vb]);
            if (d2 < Math.pow(segL * 0.35, 2)) {
              return { ok: false, splitU: -1, splitV: -1 };
            }
          }
        }
        return { ok: true, splitU: -1, splitV: -1 };
      };

      if (hasCandidate) {
        const ccU = isoToU(sx);
        const ccV = isoToV(sy);
        if (ccU >= 0 && ccU <= 1 && ccV >= 0 && ccV <= 1) {
          const loc = cdt.locateTriangle(sx, sy);
          if (loc >= 0 && extMask[loc] === 0) {
            const safe = isSafeSteiner(sx, sy, loc);
            if (safe.ok) {
              const nv = cdt.insertPoint(sx, sy, true);
              if (nv >= 0) {
                refinementAdded++;
                madeProgress = true;
                inserted = true;
              }
            } else if (safe.splitU >= 0) {
              const mv = cdt.splitConstrainedEdge(safe.splitU, safe.splitV);
              if (mv >= 0) {
                refinementAdded++;
                madeProgress = true;
                inserted = true;
              }
            }
          }
        }
      }

      // Ungor off-center Steiner point inside triangle t when circumcenter was outside/rejected
      if (!inserted) {
        let su = v0;
        let sv = v1;
        let sw = v2;
        if (l12 <= l01 && l12 <= l20) {
          su = v1;
          sv = v2;
          sw = v0;
        } else if (l20 <= l01 && l20 <= l12) {
          su = v2;
          sv = v0;
          sw = v1;
        }
        const midX = 0.5 * (cdt.vx[su] + cdt.vx[sv]);
        const midY = 0.5 * (cdt.vy[su] + cdt.vy[sv]);
        const dirX = cdt.vx[sw] - midX;
        const dirY = cdt.vy[sw] - midY;
        const dirLen = Math.hypot(dirX, dirY);
        if (dirLen > minSegLenIso * 1.4 && maxEdge > minSegLenIso * 1.8) {
          const step = Math.min(dirLen * 0.50, Math.max(dirLen * 0.33, minEdge * 0.90));
          const ox = midX + (dirX / dirLen) * step;
          const oy = midY + (dirY / dirLen) * step;
          const locO = cdt.locateTriangle(ox, oy);
          if (locO >= 0 && extMask[locO] === 0) {
            const safeO = isSafeSteiner(ox, oy, locO);
            if (safeO.ok) {
              const nv = cdt.insertPoint(ox, oy, true);
              if (nv >= 0) {
                refinementAdded++;
                madeProgress = true;
                inserted = true;
              }
            } else if (safeO.splitU >= 0) {
              const mv = cdt.splitConstrainedEdge(safeO.splitU, safeO.splitV);
              if (mv >= 0) {
                refinementAdded++;
                madeProgress = true;
                inserted = true;
              }
            }
          }
        }
      }
    }

    if (!madeProgress) break;
    extMask = computeExteriorAirMask(2);
  }

  // Post-Ruppert interior unconstrained vertex Laplacian angle smoothing + legal edge flips
  const constrainedVerts = new Uint8Array(cdt.vx.length);
  for (const key of cdt.constrainedEdges.keys()) {
    const sep = key.indexOf('_');
    const a = Number(key.slice(0, sep));
    const b = Number(key.slice(sep + 1));
    if (a < constrainedVerts.length) constrainedVerts[a] = 1;
    if (b < constrainedVerts.length) constrainedVerts[b] = 1;
  }

  for (let pass = 0; pass < 3; pass++) {
    // 1) Legal angle-improving flips on interior unconstrained edges
    for (let t = 0; t < cdt.triCount; t++) {
      if (cdt.alive[t] === 0 || extMask[t] === 1) continue;
      const b = t * 3;
      const ang1 = computeMinTriangleAngleDeg(
        cdt.vx[cdt.tv[b]],
        cdt.vy[cdt.tv[b]],
        cdt.vx[cdt.tv[b + 1]],
        cdt.vy[cdt.tv[b + 1]],
        cdt.vx[cdt.tv[b + 2]],
        cdt.vy[cdt.tv[b + 2]]
      );
      if (ang1 >= STAGE1_MIN_TRIANGLE_ANGLE_DEG) continue;
      for (let k = 0; k < 3; k++) {
        const nb = cdt.tn[b + k];
        if (nb < 0 || cdt.alive[nb] === 0 || extMask[nb] === 1) continue;
        const u = cdt.tv[b + ((k + 1) % 3)];
        const v = cdt.tv[b + ((k + 2) % 3)];
        if (cdt.isConstrained(u, v)) continue;

        const nbB = nb * 3;
        const ang2 = computeMinTriangleAngleDeg(
          cdt.vx[cdt.tv[nbB]],
          cdt.vy[cdt.tv[nbB]],
          cdt.vx[cdt.tv[nbB + 1]],
          cdt.vy[cdt.tv[nbB + 1]],
          cdt.vx[cdt.tv[nbB + 2]],
          cdt.vy[cdt.tv[nbB + 2]]
        );
        const beforeMin = Math.min(ang1, ang2);

        const aV = cdt.tv[b + k];
        let dV = -1;
        for (let nk = 0; nk < 3; nk++) {
          if (cdt.tn[nbB + nk] === t) {
            dV = cdt.tv[nbB + nk];
            break;
          }
        }
        if (dV < 0) continue;
        if (
          orient2d(cdt.vx[aV], cdt.vy[aV], cdt.vx[u], cdt.vy[u], cdt.vx[dV], cdt.vy[dV]) <= 0 ||
          orient2d(cdt.vx[dV], cdt.vy[dV], cdt.vx[v], cdt.vy[v], cdt.vx[aV], cdt.vy[aV]) <= 0
        ) {
          continue;
        }
        const afterMin = Math.min(
          computeMinTriangleAngleDeg(
            cdt.vx[aV],
            cdt.vy[aV],
            cdt.vx[u],
            cdt.vy[u],
            cdt.vx[dV],
            cdt.vy[dV]
          ),
          computeMinTriangleAngleDeg(
            cdt.vx[aV],
            cdt.vy[aV],
            cdt.vx[dV],
            cdt.vy[dV],
            cdt.vx[v],
            cdt.vy[v]
          )
        );
        if (afterMin > beforeMin + 0.1) {
          cdt.flipEdge(t, k);
          break;
        }
      }
    }

    // 2) Safe 1-ring angle-maximizing smoothing on unconstrained interior vertices
    for (let v = 3; v < cdt.vx.length; v++) {
      if (constrainedVerts[v] === 1) continue;
      const tris = cdt.getIncidentTriangles(v);
      if (tris.length < 3) continue;
      let touchesExt = false;
      let curMinAng = 180;
      let sumX = 0;
      let sumY = 0;
      let cnt = 0;

      for (const t of tris) {
        if (extMask[t] === 1) {
          touchesExt = true;
          break;
        }
        const tb = t * 3;
        const v0 = cdt.tv[tb];
        const v1 = cdt.tv[tb + 1];
        const v2 = cdt.tv[tb + 2];
        const ang = computeMinTriangleAngleDeg(
          cdt.vx[v0],
          cdt.vy[v0],
          cdt.vx[v1],
          cdt.vy[v1],
          cdt.vx[v2],
          cdt.vy[v2]
        );
        if (ang < curMinAng) curMinAng = ang;
        for (let k = 0; k < 3; k++) {
          const vk = cdt.tv[tb + k];
          if (vk !== v) {
            sumX += cdt.vx[vk];
            sumY += cdt.vy[vk];
            cnt++;
          }
        }
      }
      if (touchesExt || cnt === 0 || curMinAng >= 32) continue;

      const nx = sumX / cnt;
      const ny = sumY / cnt;
      const oldX = cdt.vx[v];
      const oldY = cdt.vy[v];
      cdt.vx[v] = nx;
      cdt.vy[v] = ny;

      let newMinAng = 180;
      let valid = true;
      for (const t of tris) {
        const tb = t * 3;
        const v0 = cdt.tv[tb];
        const v1 = cdt.tv[tb + 1];
        const v2 = cdt.tv[tb + 2];
        if (orient2d(cdt.vx[v0], cdt.vy[v0], cdt.vx[v1], cdt.vy[v1], cdt.vx[v2], cdt.vy[v2]) <= 0) {
          valid = false;
          break;
        }
        const ang = computeMinTriangleAngleDeg(
          cdt.vx[v0],
          cdt.vy[v0],
          cdt.vx[v1],
          cdt.vy[v1],
          cdt.vx[v2],
          cdt.vy[v2]
        );
        if (ang < newMinAng) newMinAng = ang;
      }
      if (!valid || newMinAng <= curMinAng) {
        cdt.vx[v] = oldX;
        cdt.vy[v] = oldY;
      }
    }
  }

  // Final exterior mask
  extMask = computeExteriorAirMask();

  // =========================================================================
  // COLLECT SURVIVING TRIANGLES, ASSIGN HOMOGENEOUS ROLES & UNZIP MOD A SLIT
  // =========================================================================
  const splitV =
    isModB && lipSlitPtsIso.length > 0
      ? isoToV(lipSlitPtsIso.reduce((acc, p) => acc + p.y, 0) / lipSlitPtsIso.length)
      : facePlan.upperTeethBoxUV
        ? facePlan.upperTeethBoxUV.maxV
        : 1.0;

  const classifyTriangleRole = (cu: number, cv: number): FacePartRole => {
    for (const box of expandedRigidBoxes) {
      if (cu >= box.minU && cu <= box.maxU && cv >= box.minV && cv <= box.maxV) {
        return 4;
      }
    }
    for (const acc of accessoryLoops) {
      if (pointInPolygonUV(cu, cv, acc)) return 4;
    }
    for (const bg of bangsLoops) {
      if (pointInPolygonUV(cu, cv, bg)) return 6;
    }
    if (isModB) {
      for (const mc of mouthCavLoops) {
        if (pointInPolygonUV(cu, cv, mc)) {
          // Guard 8B: upper_teeth above Gamma_split -> SKIN_SHELL (0), cavity below -> MOUTH_CAVITY (3)
          return cv <= splitV ? 0 : 3;
        }
      }
    }
    for (const el of eyeLoops) {
      if (pointInPolygonUV(cu, cv, el.pts)) return el.role;
    }
    return 0;
  };

  interface TriItem {
    a: number;
    b: number;
    c: number;
    role: FacePartRole;
    isSlit: 0 | 1;
    isOpenHead: boolean;
  }

  const keptTris: TriItem[] = [];
  for (let t = 0; t < cdt.triCount; t++) {
    if (cdt.alive[t] === 0 || extMask[t] === 1) continue;
    const tb = t * 3;
    const a = cdt.tv[tb];
    const b = cdt.tv[tb + 1];
    const c = cdt.tv[tb + 2];
    if (a < 3 || b < 3 || c < 3) continue;

    // Ensure CCW winding
    let v0 = a;
    let v1 = b;
    let v2 = c;
    if (orient2d(cdt.vx[v0], cdt.vy[v0], cdt.vx[v1], cdt.vy[v1], cdt.vx[v2], cdt.vy[v2]) < 0) {
      v1 = c;
      v2 = b;
    }

    const cu = isoToU((cdt.vx[v0] + cdt.vx[v1] + cdt.vx[v2]) / 3);
    const cv = isoToV((cdt.vy[v0] + cdt.vy[v1] + cdt.vy[v2]) / 3);
    const gx = uToGridX(cu);
    const gy = vToGridY(cv);
    const isOpenHead =
      isTransparentLineart &&
      (openHeadMask[gy * gw + gx] === 1 || sampleBilinearMask(openHeadMask, gw, gh, cu, cv) >= 0.5);

    keptTris.push({
      a: v0,
      b: v1,
      c: v2,
      role: classifyTriangleRole(cu, cv),
      isSlit: 0,
      isOpenHead,
    });
  }

  // Compact active vertices
  const cdtToOutVert = new Int32Array(cdt.vx.length).fill(-1);
  const outX: number[] = [];
  const outY: number[] = [];

  const mapCdtVert = (cvIdx: number): number => {
    let ov = cdtToOutVert[cvIdx];
    if (ov >= 0) return ov;
    ov = outX.length;
    cdtToOutVert[cvIdx] = ov;
    outX.push(cdt.vx[cvIdx]);
    outY.push(cdt.vy[cvIdx]);
    return ov;
  };

  for (const tri of keptTris) {
    tri.a = mapCdtVert(tri.a);
    tri.b = mapCdtVert(tri.b);
    tri.c = mapCdtVert(tri.c);
  }

  // Safe thick-region micro-edge collapse (< 1.45 px) for grazing PSLG/silhouette slivers (< 25 deg)
  {
    const protectedSlitVerts = new Uint8Array(outX.length);
    for (const pIdx of planar.slitChainVerts) {
      const cIdx = pslgToCdtVert[pIdx];
      if (cIdx >= 0 && cdtToOutVert[cIdx] >= 0) protectedSlitVerts[cdtToOutVert[cIdx]] = 1;
    }
    for (const pIdx of planar.gammaSplitVerts) {
      const cIdx = pslgToCdtVert[pIdx];
      if (cIdx >= 0 && cdtToOutVert[cIdx] >= 0) protectedSlitVerts[cdtToOutVert[cIdx]] = 1;
    }

    const triAlive = new Uint8Array(keptTris.length).fill(1);
    const maxCollapseLenIso = 1.95 / SMax;
    const collapseVertTris: number[][] = Array.from({ length: outX.length }, () => []);
    for (let tj = 0; tj < keptTris.length; tj++) {
      const tt = keptTris[tj];
      collapseVertTris[tt.a].push(tj);
      collapseVertTris[tt.b].push(tj);
      collapseVertTris[tt.c].push(tj);
    }

    for (let pass = 0; pass < 6; pass++) {
      let collapsedAny = false;
      for (let ti = 0; ti < keptTris.length; ti++) {
        if (triAlive[ti] === 0) continue;
        const tri = keptTris[ti];
        const ang = computeMinTriangleAngleDeg(
          outX[tri.a],
          outY[tri.a],
          outX[tri.b],
          outY[tri.b],
          outX[tri.c],
          outY[tri.c]
        );
        if (ang >= STAGE1_MIN_TRIANGLE_ANGLE_DEG) continue;

        const pairs: Array<[number, number, number]> = [
          [tri.a, tri.b, Math.hypot(outX[tri.b] - outX[tri.a], outY[tri.b] - outY[tri.a])],
          [tri.b, tri.c, Math.hypot(outX[tri.c] - outX[tri.b], outY[tri.c] - outY[tri.b])],
          [tri.c, tri.a, Math.hypot(outX[tri.a] - outX[tri.c], outY[tri.a] - outY[tri.c])],
        ];
        pairs.sort((p1, p2) => p1[2] - p2[2]);

        for (const [u, v, elen] of pairs) {
          if (elen > maxCollapseLenIso) break;
          if (protectedSlitVerts[u] === 1 || protectedSlitVerts[v] === 1) continue;
          const midU = isoToU(0.5 * (outX[u] + outX[v]));
          const midV = isoToV(0.5 * (outY[u] + outY[v]));
          if (localRadiusPx(uToGridX(midU), vToGridY(midV)) < 1.75) continue;

          // Collect all alive triangles touching u or v via O(1) vertex-triangle adjacency
          const starU: number[] = [];
          const starV: number[] = [];
          const shared: number[] = [];
          let oldStarMin = 180;
          const seenTris = new Set<number>();
          for (const tj of collapseVertTris[u]) {
            if (triAlive[tj] === 0 || seenTris.has(tj)) continue;
            seenTris.add(tj);
            const tt = keptTris[tj];
            const hasU = tt.a === u || tt.b === u || tt.c === u;
            if (!hasU) continue;
            const hasV = tt.a === v || tt.b === v || tt.c === v;
            const ta = computeMinTriangleAngleDeg(
              outX[tt.a], outY[tt.a], outX[tt.b], outY[tt.b], outX[tt.c], outY[tt.c]
            );
            if (ta < oldStarMin) oldStarMin = ta;
            if (hasV) shared.push(tj);
            else starU.push(tj);
          }
          for (const tj of collapseVertTris[v]) {
            if (triAlive[tj] === 0 || seenTris.has(tj)) continue;
            seenTris.add(tj);
            const tt = keptTris[tj];
            const hasV = tt.a === v || tt.b === v || tt.c === v;
            if (!hasV) continue;
            const ta = computeMinTriangleAngleDeg(
              outX[tt.a], outY[tt.a], outX[tt.b], outY[tt.b], outX[tt.c], outY[tt.c]
            );
            if (ta < oldStarMin) oldStarMin = ta;
            starV.push(tj);
          }
          if (shared.length === 0) continue;

          // Try collapsing edge to u, v, or midpoint
          const candidates: Array<[number, number]> = [
            [outX[u], outY[u]],
            [outX[v], outY[v]],
            [0.5 * (outX[u] + outX[v]), 0.5 * (outY[u] + outY[v])],
          ];
          let bestCand: [number, number] | null = null;
          let bestCandMin = oldStarMin + 0.05;

          for (const [cx, cy] of candidates) {
            let valid = true;
            let candMin = 180;
            for (const tj of [...starU, ...starV]) {
              const tt = keptTris[tj];
              const ax = tt.a === u || tt.a === v ? cx : outX[tt.a];
              const ay = tt.a === u || tt.a === v ? cy : outY[tt.a];
              const bx = tt.b === u || tt.b === v ? cx : outX[tt.b];
              const by = tt.b === u || tt.b === v ? cy : outY[tt.b];
              const ccx = tt.c === u || tt.c === v ? cx : outX[tt.c];
              const ccy = tt.c === u || tt.c === v ? cy : outY[tt.c];
              if (orient2d(ax, ay, bx, by, ccx, ccy) <= 1e-13) {
                valid = false;
                break;
              }
              if (!tt.isOpenHead) {
                const cu = isoToU((ax + bx + ccx) / 3);
                const cv = isoToV((ay + by + ccy) / 3);
                const cgx = uToGridX(cu);
                const cgy = vToGridY(cv);
                if (meshSolidMask[cgy * gw + cgx] === 0 && sampleBilinearAlpha(rgba, W, H, cu, cv) < 4) {
                  valid = false;
                  break;
                }
              }
              const ta = computeMinTriangleAngleDeg(ax, ay, bx, by, ccx, ccy);
              if (ta < candMin) candMin = ta;
            }
            if (valid && candMin > bestCandMin) {
              bestCandMin = candMin;
              bestCand = [cx, cy];
            }
          }

          if (bestCand) {
            outX[u] = bestCand[0];
            outY[u] = bestCand[1];
            for (const tj of shared) triAlive[tj] = 0;
            for (const tj of starV) {
              const tt = keptTris[tj];
              if (tt.a === v) tt.a = u;
              if (tt.b === v) tt.b = u;
              if (tt.c === v) tt.c = u;
              collapseVertTris[u].push(tj);
            }
            collapsedAny = true;
            break;
          }
        }
      }
      if (!collapsedAny) break;
    }

    // Filter dead collapsed triangles and re-compact vertices
    const activeTris = keptTris.filter((_, i) => triAlive[i] === 1);
    if (activeTris.length < keptTris.length) {
      const oldToNew = new Int32Array(outX.length).fill(-1);
      const nextX: number[] = [];
      const nextY: number[] = [];
      const remapV = (ov: number): number => {
        let nv = oldToNew[ov];
        if (nv >= 0) return nv;
        nv = nextX.length;
        oldToNew[ov] = nv;
        nextX.push(outX[ov]);
        nextY.push(outY[ov]);
        return nv;
      };
      for (const tt of activeTris) {
        tt.a = remapV(tt.a);
        tt.b = remapV(tt.b);
        tt.c = remapV(tt.c);
      }
      // Update cdtToOutVert so slitChainVerts mapping below stays exact
      for (let ci = 0; ci < cdtToOutVert.length; ci++) {
        const ov = cdtToOutVert[ci];
        if (ov >= 0) cdtToOutVert[ci] = oldToNew[ov];
      }
      keptTris.length = 0;
      for (const tt of activeTris) keptTris.push(tt);
      outX.length = 0;
      outY.length = 0;
      for (let i = 0; i < nextX.length; i++) {
        outX.push(nextX[i]);
        outY.push(nextY[i]);
      }
    }
  }

  // Final micro-relaxation for any remaining triangle slightly under 25.0 deg (preserves boundary & slit constraints)
  {
    const boundaryOrSlitVert = new Uint8Array(outX.length);
    for (const pIdx of planar.slitChainVerts) {
      const cIdx = pslgToCdtVert[pIdx];
      if (cIdx >= 0 && cdtToOutVert[cIdx] >= 0) boundaryOrSlitVert[cdtToOutVert[cIdx]] = 1;
    }
    for (const pIdx of planar.gammaSplitVerts) {
      const cIdx = pslgToCdtVert[pIdx];
      if (cIdx >= 0 && cdtToOutVert[cIdx] >= 0) boundaryOrSlitVert[cdtToOutVert[cIdx]] = 1;
    }
    // Count directed edges to detect outer boundary vertices (edges appearing once)
    const edgeUseCount = new Map<string, number>();
    for (const tt of keptTris) {
      const es: Array<[number, number]> = [[tt.a, tt.b], [tt.b, tt.c], [tt.c, tt.a]];
      for (const [ea, eb] of es) {
        const k = ea < eb ? `${ea}_${eb}` : `${eb}_${ea}`;
        edgeUseCount.set(k, (edgeUseCount.get(k) ?? 0) + 1);
      }
    }
    for (const [k, cnt] of edgeUseCount.entries()) {
      if (cnt === 1) {
        const sep = k.indexOf('_');
        boundaryOrSlitVert[Number(k.slice(0, sep))] = 1;
        boundaryOrSlitVert[Number(k.slice(sep + 1))] = 1;
      }
    }

    const relaxVertTris: number[][] = Array.from({ length: outX.length }, () => []);
    for (let tj = 0; tj < keptTris.length; tj++) {
      const tt = keptTris[tj];
      relaxVertTris[tt.a].push(tj);
      relaxVertTris[tt.b].push(tj);
      relaxVertTris[tt.c].push(tj);
    }

    for (let pass = 0; pass < 4; pass++) {
      let improved = false;
      for (let ti = 0; ti < keptTris.length; ti++) {
        const tri = keptTris[ti];
        const ang = computeMinTriangleAngleDeg(
          outX[tri.a], outY[tri.a], outX[tri.b], outY[tri.b], outX[tri.c], outY[tri.c]
        );
        if (ang >= STAGE1_MIN_TRIANGLE_ANGLE_DEG) continue;

        for (const v of [tri.a, tri.b, tri.c]) {
          if (boundaryOrSlitVert[v] === 1) continue;
          const star = relaxVertTris[v];
          let curMin = 180;
          let sx = 0;
          let sy = 0;
          let nCnt = 0;
          let vRole: number = -1;
          let mixedRole = false;
          for (const tj of star) {
            const tt = keptTris[tj];
            if (vRole < 0) vRole = tt.role;
            else if (tt.role !== vRole) mixedRole = true;
            const ta = computeMinTriangleAngleDeg(
              outX[tt.a], outY[tt.a], outX[tt.b], outY[tt.b], outX[tt.c], outY[tt.c]
            );
            if (ta < curMin) curMin = ta;
            for (const vk of [tt.a, tt.b, tt.c]) {
              if (vk !== v) {
                sx += outX[vk];
                sy += outY[vk];
                nCnt++;
              }
            }
          }
          if (mixedRole || nCnt === 0) continue;
          const cx = sx / nCnt;
          const cy = sy / nCnt;
          const oldX = outX[v];
          const oldY = outY[v];
          for (const alpha of [0.25, 0.5, 0.75, 1.0]) {
            const nx = oldX + (cx - oldX) * alpha;
            const ny = oldY + (cy - oldY) * alpha;
            let valid = true;
            let newMin = 180;
            for (const tj of star) {
              const tt = keptTris[tj];
              const ax = tt.a === v ? nx : outX[tt.a];
              const ay = tt.a === v ? ny : outY[tt.a];
              const bx = tt.b === v ? nx : outX[tt.b];
              const by = tt.b === v ? ny : outY[tt.b];
              const ccx = tt.c === v ? nx : outX[tt.c];
              const ccy = tt.c === v ? ny : outY[tt.c];
              if (orient2d(ax, ay, bx, by, ccx, ccy) <= 1e-13) {
                valid = false;
                break;
              }
              if (!tt.isOpenHead) {
                const cu = isoToU((ax + bx + ccx) / 3);
                const cv = isoToV((ay + by + ccy) / 3);
                const cgx = uToGridX(cu);
                const cgy = vToGridY(cv);
                if (meshSolidMask[cgy * gw + cgx] === 0 && sampleBilinearAlpha(rgba, W, H, cu, cv) < 4) {
                  valid = false;
                  break;
                }
              }
              const ta = computeMinTriangleAngleDeg(ax, ay, bx, by, ccx, ccy);
              if (ta < newMin) newMin = ta;
            }
            if (valid && newMin > curMin + 0.05) {
              outX[v] = nx;
              outY[v] = ny;
              curMin = newMin;
              improved = true;
            }
          }
        }
      }
      if (!improved) break;
    }
  }

  // Topological unzip for Mod A / D / beak_hinge / muzzle_jaw_hinge 7-pair lip slit
  const slitTwinPairs: Array<{ plusVert: number; minusVert: number; isCorner: boolean }> = [];
  if (isZeroAreaSlitMode && planar.slitChainVerts.length >= 3) {
    const outChain: number[] = [];
    for (const pIdx of planar.slitChainVerts) {
      const cIdx = pslgToCdtVert[pIdx];
      if (cIdx >= 0 && cdtToOutVert[cIdx] >= 0) {
        outChain.push(cdtToOutVert[cIdx]);
      }
    }

    if (outChain.length >= 3) {
      const nChain = outChain.length;
      const plusVerts = outChain.slice();
      const minusVerts = outChain.slice();

      for (let q = 1; q < nChain - 1; q++) {
        const pv = plusVerts[q];
        const mv = outX.length;
        outX.push(outX[pv]);
        outY.push(outY[pv]);
        minusVerts[q] = mv;
      }

      const slitPosMap = new Map<number, number>();
      for (let q = 1; q < nChain - 1; q++) {
        slitPosMap.set(plusVerts[q], q);
      }

      // Rewire lower-side (-y in Y-up / +y in Y-down -> orient2d > 0) triangles to minusVerts
      for (const tri of keptTris) {
        const hasQ1 = slitPosMap.get(tri.a);
        const hasQ2 = slitPosMap.get(tri.b);
        const hasQ3 = slitPosMap.get(tri.c);
        if (hasQ1 === undefined && hasQ2 === undefined && hasQ3 === undefined) continue;

        const cx = (outX[tri.a] + outX[tri.b] + outX[tri.c]) / 3;
        const cy = (outY[tri.a] + outY[tri.b] + outY[tri.c]) / 3;

        // Find nearest segment along outChain to classify side cleanly
        const qRef = (hasQ1 ?? hasQ2 ?? hasQ3)!;
        const prevP = Math.max(0, qRef - 1);
        const nextP = Math.min(nChain - 1, qRef + 1);
        const pPrev = plusVerts[prevP];
        const pNext = plusVerts[nextP];
        const side = orient2d(outX[pPrev], outY[pPrev], outX[pNext], outY[pNext], cx, cy);
        if (side > 0) {
          if (hasQ1 !== undefined) tri.a = minusVerts[hasQ1];
          if (hasQ2 !== undefined) tri.b = minusVerts[hasQ2];
          if (hasQ3 !== undefined) tri.c = minusVerts[hasQ3];
        }
      }

      // Emit zero-area MOUTH_CAVITY (role=3, isZeroAreaSlit=1) triangles bridging twin pairs (CCW when opened)
      for (let q = 0; q < nChain - 1; q++) {
        if (q === 0) {
          keptTris.push({
            a: plusVerts[0],
            b: plusVerts[1],
            c: minusVerts[1],
            role: 3,
            isSlit: 1,
            isOpenHead: false,
          });
        } else if (q === nChain - 2) {
          keptTris.push({
            a: plusVerts[q],
            b: plusVerts[nChain - 1],
            c: minusVerts[q],
            role: 3,
            isSlit: 1,
            isOpenHead: false,
          });
        } else {
          keptTris.push({
            a: plusVerts[q],
            b: plusVerts[q + 1],
            c: minusVerts[q + 1],
            role: 3,
            isSlit: 1,
            isOpenHead: false,
          });
          keptTris.push({
            a: plusVerts[q],
            b: minusVerts[q + 1],
            c: minusVerts[q],
            role: 3,
            isSlit: 1,
            isOpenHead: false,
          });
        }
      }

      for (let q = 0; q < nChain; q++) {
        slitTwinPairs.push({
          plusVert: plusVerts[q],
          minusVert: minusVerts[q],
          isCorner: q === 0 || q === nChain - 1,
        });
      }
    }
  }

  // Primary vertex count before optional BACK_SHELL_HEAD
  const primaryVertexCount = outX.length;

  // Assign vertex FacePartRole and headVertIdPlus1
  const vertRole = new Uint8Array(primaryVertexCount);
  // Check brow overlay vertices by proximity to browLoops
  const browEpsIsoSq = (2.2 / SMax) * (2.2 / SMax);
  for (let v = 0; v < primaryVertexCount; v++) {
    const u = isoToU(outX[v]);
    const vxIso = outX[v];
    const vyIso = outY[v];
    let assigned = false;
    for (const br of browLoops) {
      const nBr = Math.floor(br.length / 2);
      for (let i = 0; i < nBr - 1; i++) {
        const d2 = distToSegmentSq(
          vxIso,
          vyIso,
          uvToIsoX(br[i * 2]),
          uvToIsoY(br[i * 2 + 1]),
          uvToIsoX(br[(i + 1) * 2]),
          uvToIsoY(br[(i + 1) * 2 + 1])
        );
        if (d2 <= browEpsIsoSq) {
          vertRole[v] = 7;
          assigned = true;
          break;
        }
      }
      if (assigned) break;
    }
    void u;
  }

  // Assign vertex roles from incident triangles (higher specificity non-zero roles take precedence)
  const rolePriority = (r: FacePartRole): number => {
    switch (r) {
      case 4:
        return 7;
      case 7:
        return 6;
      case 6:
        return 5;
      case 3:
        return 4;
      case 1:
      case 2:
        return 3;
      case 5:
        return 2;
      default:
        return 1;
    }
  };
  for (const tri of keptTris) {
    const r = tri.role;
    const p = rolePriority(r);
    if (p > rolePriority(vertRole[tri.a] as FacePartRole)) vertRole[tri.a] = r;
    if (p > rolePriority(vertRole[tri.b] as FacePartRole)) vertRole[tri.b] = r;
    if (p > rolePriority(vertRole[tri.c] as FacePartRole)) vertRole[tri.c] = r;
  }

  // Reconcile any boundary-pinched triangle whose 3 vertices were all promoted to higher-priority roles
  for (const tri of keptTris) {
    if (tri.isSlit === 1) continue;
    const rA = vertRole[tri.a] as FacePartRole;
    const rB = vertRole[tri.b] as FacePartRole;
    const rC = vertRole[tri.c] as FacePartRole;
    if (rA !== tri.role && rB !== tri.role && rC !== tri.role) {
      if (rA === rB || rA === rC) tri.role = rA;
      else if (rB === rC) tri.role = rB;
      else {
        const pA = rolePriority(rA);
        const pB = rolePriority(rB);
        const pC = rolePriority(rC);
        tri.role = pA <= pB && pA <= pC ? rA : pB <= pC ? rB : rC;
      }
    }
  }

  // Mark head vertices (`headVertIdPlus1 > 0` for head assembly, `0` for RIGID_ACCESSORY role 4)
  const headVertIdPlus1Arr = new Uint16Array(primaryVertexCount);
  let headVertexCount = 0;
  for (let v = 0; v < primaryVertexCount; v++) {
    if (vertRole[v] === 4) {
      headVertIdPlus1Arr[v] = 0;
      continue;
    }
    const u = isoToU(outX[v]);
    const valV = isoToV(outY[v]);
    const inHead =
      isInsideHeadBoundsUV(u, valV, 0.006) ||
      vertRole[v] === 1 ||
      vertRole[v] === 2 ||
      vertRole[v] === 3 ||
      vertRole[v] === 6 ||
      vertRole[v] === 7;
    if (inHead && headVertexCount < 65534) {
      headVertexCount++;
      headVertIdPlus1Arr[v] = headVertexCount;
    }
  }

  // Optional Level 2 BACK_SHELL_HEAD (role = 5) twin extrusion
  if (input.emitBackShellHead) {
    const primaryTriCount = keptTris.length;
    const backVertMap = new Int32Array(primaryVertexCount).fill(-1);
    for (let t = 0; t < primaryTriCount; t++) {
      const tri = keptTris[t];
      if (tri.isSlit === 1) continue;
      if (
        headVertIdPlus1Arr[tri.a] > 0 &&
        headVertIdPlus1Arr[tri.b] > 0 &&
        headVertIdPlus1Arr[tri.c] > 0
      ) {
        const getBackV = (pv: number): number => {
          let bv = backVertMap[pv];
          if (bv >= 0) return bv;
          bv = outX.length;
          backVertMap[pv] = bv;
          outX.push(outX[pv]);
          outY.push(outY[pv]);
          return bv;
        };
        const ba = getBackV(tri.a);
        const bb = getBackV(tri.b);
        const bc = getBackV(tri.c);
        keptTris.push({
          a: ba,
          b: bb,
          c: bc,
          role: 5,
          isSlit: 0,
          isOpenHead: tri.isOpenHead,
        });
      }
    }
  }

  const vertexCount = outX.length;
  const triCount = keptTris.length;
  const restUV = new Float32Array(vertexCount * 2);
  const triangles = new Uint16Array(triCount * 3);
  const triangleRole = new Uint8Array(triCount);
  const isZeroAreaSlit = new Uint8Array(triCount);
  const faceMetaUint16 = new Uint16Array(vertexCount * 2);
  const psdDataFloat32 = new Float32Array(vertexCount * 4);
  const rEdtIso = new Float32Array(vertexCount);
  const corUV = new Float32Array(vertexCount * 2).fill(-1);

  const figCxIso = uvToIsoX(gridToU(0.5 * (figMinX + figMaxX)));
  const figCyIso = uvToIsoY(gridToV(0.5 * (figMinY + figMaxY)));
  const maxRefRIso = Math.max(0.05, Math.min(figWpx, figHpx) * 0.25 / SMax);

  for (let v = 0; v < vertexCount; v++) {
    const u = Math.max(0, Math.min(1, isoToU(outX[v])));
    const vv = Math.max(0, Math.min(1, isoToV(outY[v])));
    restUV[v * 2] = u;
    restUV[v * 2 + 1] = vv;

    if (v < primaryVertexCount) {
      faceMetaUint16[v * 2] = headVertIdPlus1Arr[v];
      faceMetaUint16[v * 2 + 1] = vertRole[v];
    } else {
      // BACK_SHELL_HEAD twin copies primary headVertIdPlus1
      // Find matching primary vertex by exact coordinate? Look up via primaryVertexCount scan or store directly:
      // Let's preserve exact headVertIdPlus1 from primary match:
      faceMetaUint16[v * 2] = 0;
      faceMetaUint16[v * 2 + 1] = 5;
    }

    const gx = uToGridX(u);
    const gy = vToGridY(vv);
    const gIdx = gy * gw + gx;
    const dInGrid = Math.sqrt(solidEdtIn.distSq[gIdx]);
    const rIsoVal =
      meshSolidMask[gIdx] === 1
        ? (Math.max(0.5, dInGrid) * pxPerCell) / SMax
        : 0;
    rEdtIso[v] = rIsoVal;

    // Outward Voronoi normal nPerpRest = normalize(witness_air - p)
    let nx = solidEdtIn.witnessX[gIdx] - gx;
    let ny = solidEdtIn.witnessY[gIdx] - gy;
    if (meshSolidMask[gIdx] === 0) {
      nx = gx - edtOut.witnessX[gIdx];
      ny = gy - edtOut.witnessY[gIdx];
    }
    let nLen = Math.hypot(nx, ny);
    if (nLen < 1e-6) {
      nx = outX[v] - figCxIso;
      ny = outY[v] - figCyIso;
      nLen = Math.hypot(nx, ny);
    }
    if (nLen > 1e-6) {
      nx /= nLen;
      ny /= nLen;
    } else {
      nx = 0;
      ny = -1;
    }

    // Smooth signed bell weight in [-1, 1]
    const normR = Math.max(0, Math.min(1, rIsoVal / maxRefRIso));
    const bell = 0.5 * (1 + Math.cos(Math.PI * normR));
    const vRole = faceMetaUint16[v * 2 + 1];
    const sign = vRole === 3 || vRole === 5 ? -1 : 1;
    const signedBell = sign * bell;

    const pOff = v * 4;
    psdDataFloat32[pOff] = rIsoVal;
    psdDataFloat32[pOff + 1] = signedBell;
    psdDataFloat32[pOff + 2] = nx;
    psdDataFloat32[pOff + 3] = ny;
  }

  // Copy primary headVertIdPlus1 onto BACK_SHELL_HEAD twins if emitted
  if (input.emitBackShellHead && vertexCount > primaryVertexCount) {
    const primaryCoordMap = new Map<string, number>();
    for (let pv = 0; pv < primaryVertexCount; pv++) {
      if (headVertIdPlus1Arr[pv] > 0) {
        primaryCoordMap.set(`${outX[pv]}_${outY[pv]}`, headVertIdPlus1Arr[pv]);
      }
    }
    for (let bv = primaryVertexCount; bv < vertexCount; bv++) {
      const hid = primaryCoordMap.get(`${outX[bv]}_${outY[bv]}`) ?? 0;
      faceMetaUint16[bv * 2] = hid;
      faceMetaUint16[bv * 2 + 1] = 5;
    }
  }

  let minTriangleAngleDeg = 180;
  let openHeadTriangleCount = 0;
  let airWebbingTriangles = 0;

  for (let t = 0; t < triCount; t++) {
    const tri = keptTris[t];
    triangles[t * 3] = tri.a;
    triangles[t * 3 + 1] = tri.b;
    triangles[t * 3 + 2] = tri.c;
    triangleRole[t] = tri.role;
    isZeroAreaSlit[t] = tri.isSlit;

    if (tri.isOpenHead) openHeadTriangleCount++;

    if (tri.isSlit === 0) {
      const ang = computeMinTriangleAngleDeg(
        outX[tri.a],
        outY[tri.a],
        outX[tri.b],
        outY[tri.b],
        outX[tri.c],
        outY[tri.c]
      );
      if (ang < minTriangleAngleDeg) minTriangleAngleDeg = ang;

      if (!tri.isOpenHead) {
        const cu = (restUV[tri.a * 2] + restUV[tri.b * 2] + restUV[tri.c * 2]) / 3;
        const cv = (restUV[tri.a * 2 + 1] + restUV[tri.b * 2 + 1] + restUV[tri.c * 2 + 1]) / 3;
        const gx = uToGridX(cu);
        const gy = vToGridY(cv);
        if (meshSolidMask[gy * gw + gx] === 0 && sampleBilinearAlpha(rgba, W, H, cu, cv) < 4) {
          airWebbingTriangles++;
        }
      }
    }
  }

  if (triCount === 0) minTriangleAngleDeg = 0;

  return {
    vertexCount,
    headVertexCount,
    restUV,
    triangles,
    triangleRole,
    isZeroAreaSlit,
    faceMetaUint16,
    psdDataFloat32,
    rEdtIso,
    slitTwinPairs,
    corUV,
    airWebbingTriangles,
    minTriangleAngleDeg,
    openHeadTriangleCount,
    onePxAofMinFlux,
  };
}

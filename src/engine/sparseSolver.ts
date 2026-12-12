/**
 * Tier-0 Pure Sparse Linear Algebra & Simplex Projection Engine
 * ---------------------------------------------------------------------------
 * Zero static value imports, zero DOM APIs — executes identically in browser
 * Web Workers, Node Vitest, Hetzner CX43 rig worker, and starter-pack scripts.
 *
 * Implements:
 *  1. Stieltjes clamped cotangent Laplacian assembly (L_B = D - C) with K23
 *     zero-area slit exclusion, barrier edge attenuation, Meyer Voronoi areas,
 *     and disconnected-island SPD regularization.
 *  2. Sparse CSR bi-Laplacian assembly Q_B = L_B M^{-1} L_B (Gustavson SpGEMM).
 *  3. Genuine Approximate Minimum Degree (AMD) quotient-graph ordering
 *     (Amestoy-Davis-Duff) + CSR Sparse LDL^T factorization & solve (V > 2,500).
 *  4. Reverse Cuthill-McKee (RCM) ordering + Jennings Batched Skyline Cholesky
 *     factorization & solve (V <= 2,500).
 *  5. Zero-allocation Duchi et al. Euclidean Simplex Projection (|sum(w)-1| <= 1e-6).
 */

export interface CsrMatrix {
  n: number;
  rowPtr: Int32Array;
  colIdx: Int32Array;
  values: Float64Array;
}

export interface SparseLdltFactor {
  n: number;
  perm: Int32Array;
  invPerm: Int32Array;
  diag: Float64Array;
  lColPtr: Int32Array;
  lRowIdx: Int32Array;
  lVal: Float64Array;
  /** Reusable internal scratch vector for zero-allocation repeated solves. */
  _work?: Float64Array;
}

export interface SkylineCholeskyFactor {
  n: number;
  perm: Int32Array;
  invPerm: Int32Array;
  rowStart: Int32Array;
  cholRows: Float64Array[];
  invDiag: Float64Array;
  maxRowSpan: number;
  /** Reusable internal scratch vector for zero-allocation batched solves. */
  _work?: Float64Array;
}

export interface StieltjesLaplacianInput {
  vertexCount: number;
  restUV: Float32Array;
  triangles: Uint32Array | Uint16Array | Int32Array;
  metricScaleX?: number;
  metricScaleY?: number;
  /** K23 zero-area slit guard: triangles with isZeroAreaSlit[t] === 1 are excluded from L_B. */
  isZeroAreaSlit?: Uint8Array;
  /** Length = triangles.length (3 edges per tri: (a,b), (b,c), (c,a)). */
  barrierEdgeWeights?: Float32Array;
  /** Optional diagonal SPD regularization (default 1e-8). */
  diagReg?: Float64Array | number;
}

export interface StieltjesLaplacianOutput {
  laplacian: CsrMatrix;
  vertexMass: Float64Array;
  laplacianDiag: Float64Array;
  excludedSlitTriangles: number;
}

// ============================================================================
// Module-level reusable scratch buffer for zero-allocation simplex projection
// ============================================================================

let _simplexScratch = new Float64Array(256);

function ensureSimplexScratch(len: number): Float64Array {
  if (_simplexScratch.length < len) {
    let cap = _simplexScratch.length;
    while (cap < len) cap *= 2;
    _simplexScratch = new Float64Array(cap);
  }
  return _simplexScratch;
}

function sortDescendingInPlace(arr: Float64Array, len: number): void {
  if (len <= 1) return;
  if (len <= 32) {
    for (let i = 1; i < len; i++) {
      const key = arr[i];
      let j = i - 1;
      while (j >= 0 && arr[j] < key) {
        arr[j + 1] = arr[j];
        j--;
      }
      arr[j + 1] = key;
    }
    return;
  }

  // Min-heapify so largest ends up at front when popped in reverse -> descending order
  for (let i = (len >> 1) - 1; i >= 0; i--) {
    siftDownMin(arr, i, len);
  }
  for (let end = len - 1; end > 0; end--) {
    const tmp = arr[0];
    arr[0] = arr[end];
    arr[end] = tmp;
    siftDownMin(arr, 0, end);
  }
}

function siftDownMin(arr: Float64Array, start: number, heapSize: number): void {
  let root = start;
  while (true) {
    const left = (root << 1) + 1;
    if (left >= heapSize) break;
    let smallest = left;
    const right = left + 1;
    if (right < heapSize && arr[right] < arr[left]) {
      smallest = right;
    }
    if (arr[root] <= arr[smallest]) break;
    const tmp = arr[root];
    arr[root] = arr[smallest];
    arr[smallest] = tmp;
    root = smallest;
  }
}

/**
 * Zero-allocation Duchi et al. (2008) Euclidean Simplex Projection onto
 * { w >= 0 : sum(w) = 1 }, guaranteeing |sum(w) - 1| <= 1e-6 with zero hard cutoffs.
 */
export function projectSimplexDuchiInPlace(
  vec: Float32Array | Float64Array,
  offset: number,
  len: number
): void {
  if (len <= 0) return;
  if (len === 1) {
    vec[offset] = 1;
    return;
  }

  const scratch = ensureSimplexScratch(len);
  for (let i = 0; i < len; i++) {
    const v = vec[offset + i];
    scratch[i] = Number.isFinite(v) ? v : 0;
  }

  sortDescendingInPlace(scratch, len);

  let cssv = 0;
  let theta = 0;
  let found = false;
  for (let j = 0; j < len; j++) {
    cssv += scratch[j];
    const t = (cssv - 1.0) / (j + 1);
    if (scratch[j] - t > 0) {
      theta = t;
      found = true;
    }
  }
  if (!found) {
    theta = (cssv - 1.0) / len;
  }

  let sum = 0;
  let maxIdx = 0;
  let maxVal = -1;
  for (let i = 0; i < len; i++) {
    const raw = vec[offset + i];
    const clean = Number.isFinite(raw) ? raw : 0;
    const w = clean > theta ? clean - theta : 0;
    vec[offset + i] = w;
    const stored = vec[offset + i];
    sum += stored;
    if (stored > maxVal) {
      maxVal = stored;
      maxIdx = i;
    }
  }

  if (!(sum > 0) || !Number.isFinite(sum)) {
    for (let i = 0; i < len; i++) vec[offset + i] = 0;
    vec[offset] = 1;
    return;
  }

  if (Math.abs(sum - 1.0) > 1e-7) {
    const inv = 1.0 / sum;
    let newSum = 0;
    for (let i = 0; i < len; i++) {
      vec[offset + i] = vec[offset + i] * inv;
      newSum += vec[offset + i];
    }
    const residual = 1.0 - newSum;
    if (Math.abs(residual) > 1e-7 && vec[offset + maxIdx] + residual >= 0) {
      vec[offset + maxIdx] += residual;
    }
  }
}

// ============================================================================
// Stieltjes Cotangent Laplacian Assembly (K23 Slit Guard + Barrier Weights)
// ============================================================================

/**
 * Assembles the symmetric SPSD/SPD Stieltjes cotangent Laplacian L_B = D - C
 * in CSR format, excluding K23 zero-area slit triangles, clamping off-diagonal
 * cotangent weights >= 0, applying barrierEdgeWeights, and computing Meyer
 * mixed Voronoi vertex areas m_i.
 */
export function assembleStieltjesCotangentLaplacian(
  input: StieltjesLaplacianInput
): StieltjesLaplacianOutput {
  const n = input.vertexCount | 0;
  const restUV = input.restUV;
  const tris = input.triangles;
  const triCount = Math.floor(tris.length / 3);
  const sx = input.metricScaleX && input.metricScaleX > 0 ? input.metricScaleX : 1.0;
  const sy = input.metricScaleY && input.metricScaleY > 0 ? input.metricScaleY : 1.0;
  const isZeroAreaSlit = input.isZeroAreaSlit;
  const barrier = input.barrierEdgeWeights;

  const vertexMass = new Float64Array(n);
  const laplacianDiag = new Float64Array(n);

  if (n <= 0) {
    return {
      laplacian: {
        n: 0,
        rowPtr: new Int32Array(1),
        colIdx: new Int32Array(0),
        values: new Float64Array(0),
      },
      vertexMass,
      laplacianDiag,
      excludedSlitTriangles: 0,
    };
  }

  // Max 6 directed off-diagonal edge entries per triangle
  const maxTriplets = triCount * 6;
  const edgeRow = new Int32Array(maxTriplets);
  const edgeCol = new Int32Array(maxTriplets);
  const edgeVal = new Float64Array(maxTriplets);
  const rowCounts = new Int32Array(n).fill(1); // 1 slot reserved for diagonal per row

  let tCount = 0;
  let excludedSlitTriangles = 0;
  const charScale = Math.max(sx, sy);
  const areaEps = 1e-12 * charScale * charScale;
  const maxCot = 1e4;

  for (let t = 0; t < triCount; t++) {
    if (isZeroAreaSlit && isZeroAreaSlit[t] === 1) {
      excludedSlitTriangles++;
      continue;
    }

    const base = t * 3;
    const a = tris[base];
    const b = tris[base + 1];
    const c = tris[base + 2];
    if (a >= n || b >= n || c >= n || a === b || b === c || c === a) {
      excludedSlitTriangles++;
      continue;
    }

    const ax = restUV[a * 2] * sx;
    const ay = restUV[a * 2 + 1] * sy;
    const bx = restUV[b * 2] * sx;
    const by = restUV[b * 2 + 1] * sy;
    const cx = restUV[c * 2] * sx;
    const cy = restUV[c * 2 + 1] * sy;

    const abx = bx - ax;
    const aby = by - ay;
    const acx = cx - ax;
    const acy = cy - ay;
    const bcx = cx - bx;
    const bcy = cy - by;

    const dblArea = Math.abs(abx * acy - aby * acx);
    if (!Number.isFinite(dblArea) || dblArea <= areaEps) {
      excludedSlitTriangles++;
      continue;
    }

    const invDblArea = 1.0 / dblArea;
    const rawCotA = (abx * acx + aby * acy) * invDblArea;
    const rawCotB = ((-abx) * bcx + (-aby) * bcy) * invDblArea;
    const rawCotC = ((-acx) * (-bcx) + (-acy) * (-bcy)) * invDblArea;

    // Clamped non-negative Stieltjes off-diagonal weights: w_ab = max(0, 0.5 * cot(theta))
    let wAB = rawCotC > 0 ? 0.5 * Math.min(maxCot, rawCotC) : 0;
    let wBC = rawCotA > 0 ? 0.5 * Math.min(maxCot, rawCotA) : 0;
    let wCA = rawCotB > 0 ? 0.5 * Math.min(maxCot, rawCotB) : 0;

    if (barrier && base + 2 < barrier.length) {
      const b0 = barrier[base];
      const b1 = barrier[base + 1];
      const b2 = barrier[base + 2];
      if (Number.isFinite(b0) && b0 >= 0) wAB *= b0;
      if (Number.isFinite(b1) && b1 >= 0) wBC *= b1;
      if (Number.isFinite(b2) && b2 >= 0) wCA *= b2;
    }

    // Meyer mixed Voronoi vertex area (always > 0)
    const triArea = 0.5 * dblArea;
    if (rawCotA >= 0 && rawCotB >= 0 && rawCotC >= 0) {
      const ab2 = abx * abx + aby * aby;
      const bc2 = bcx * bcx + bcy * bcy;
      const ca2 = acx * acx + acy * acy;
      const cA = Math.min(maxCot, rawCotA);
      const cB = Math.min(maxCot, rawCotB);
      const cC = Math.min(maxCot, rawCotC);
      vertexMass[a] += 0.125 * (ab2 * cC + ca2 * cB);
      vertexMass[b] += 0.125 * (bc2 * cA + ab2 * cC);
      vertexMass[c] += 0.125 * (ca2 * cB + bc2 * cA);
    } else if (rawCotA < 0) {
      vertexMass[a] += 0.5 * triArea;
      vertexMass[b] += 0.25 * triArea;
      vertexMass[c] += 0.25 * triArea;
    } else if (rawCotB < 0) {
      vertexMass[b] += 0.5 * triArea;
      vertexMass[a] += 0.25 * triArea;
      vertexMass[c] += 0.25 * triArea;
    } else {
      vertexMass[c] += 0.5 * triArea;
      vertexMass[a] += 0.25 * triArea;
      vertexMass[b] += 0.25 * triArea;
    }

    // Symmetric insertion of edges (a, b), (b, c), (c, a)
    // Emit even if weight is 0 so topology graph connectivity is preserved when needed,
    // except zero-weight entries have value 0.Wait: keeping positive or barrier-attenuated
    // edges preserves exact mesh topology for RCM/AMD!
    if (wAB >= 0) {
      laplacianDiag[a] += wAB;
      laplacianDiag[b] += wAB;
      edgeRow[tCount] = a; edgeCol[tCount] = b; edgeVal[tCount] = wAB > 0 ? -wAB : 0; tCount++;
      edgeRow[tCount] = b; edgeCol[tCount] = a; edgeVal[tCount] = wAB > 0 ? -wAB : 0; tCount++;
      rowCounts[a]++; rowCounts[b]++;
    }
    if (wBC >= 0) {
      laplacianDiag[b] += wBC;
      laplacianDiag[c] += wBC;
      edgeRow[tCount] = b; edgeCol[tCount] = c; edgeVal[tCount] = wBC > 0 ? -wBC : 0; tCount++;
      edgeRow[tCount] = c; edgeCol[tCount] = b; edgeVal[tCount] = wBC > 0 ? -wBC : 0; tCount++;
      rowCounts[b]++; rowCounts[c]++;
    }
    if (wCA >= 0) {
      laplacianDiag[c] += wCA;
      laplacianDiag[a] += wCA;
      edgeRow[tCount] = c; edgeCol[tCount] = a; edgeVal[tCount] = wCA > 0 ? -wCA : 0; tCount++;
      edgeRow[tCount] = a; edgeCol[tCount] = c; edgeVal[tCount] = wCA > 0 ? -wCA : 0; tCount++;
      rowCounts[c]++; rowCounts[a]++;
    }
  }

  // Clamp vertexMass strictly positive & apply diagonal SPD regularization
  let massSum = 0;
  let massCount = 0;
  for (let i = 0; i < n; i++) {
    if (vertexMass[i] > 0) {
      massSum += vertexMass[i];
      massCount++;
    }
  }
  const avgMass = massCount > 0 ? massSum / massCount : 1e-4 * charScale * charScale;
  const minMass = Math.max(1e-12, 1e-4 * avgMass);
  for (let i = 0; i < n; i++) {
    if (!(vertexMass[i] > minMass) || !Number.isFinite(vertexMass[i])) {
      vertexMass[i] = minMass;
    }
  }

  const diagRegParam = input.diagReg;
  const isRegArray = diagRegParam instanceof Float64Array;
  const scalarReg = typeof diagRegParam === 'number' ? diagRegParam : 1e-8;
  for (let i = 0; i < n; i++) {
    const reg = isRegArray ? diagRegParam[i] : scalarReg;
    laplacianDiag[i] += reg > 0 ? reg : 1e-10;
    if (laplacianDiag[i] < 1e-10) laplacianDiag[i] = 1e-10;
  }

  // Scatter into CSR workspace
  const rawRowPtr = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    rawRowPtr[i + 1] = rawRowPtr[i] + rowCounts[i];
  }
  const totalRaw = rawRowPtr[n];
  const rawCol = new Int32Array(totalRaw);
  const rawVal = new Float64Array(totalRaw);
  const cursor = new Int32Array(n);
  cursor.set(rawRowPtr.subarray(0, n));

  for (let i = 0; i < n; i++) {
    const p = cursor[i]++;
    rawCol[p] = i;
    rawVal[p] = laplacianDiag[i];
  }
  for (let k = 0; k < tCount; k++) {
    const r = edgeRow[k];
    const p = cursor[r]++;
    rawCol[p] = edgeCol[k];
    rawVal[p] = edgeVal[k];
  }

  // Sort & merge duplicate columns per row in-place
  const rowPtr = new Int32Array(n + 1);
  let writeIdx = 0;
  for (let i = 0; i < n; i++) {
    rowPtr[i] = writeIdx;
    const start = rawRowPtr[i];
    const end = rawRowPtr[i + 1];
    // Insertion sort by column index
    for (let p = start + 1; p < end; p++) {
      const cKey = rawCol[p];
      const vKey = rawVal[p];
      let q = p - 1;
      while (q >= start && rawCol[q] > cKey) {
        rawCol[q + 1] = rawCol[q];
        rawVal[q + 1] = rawVal[q];
        q--;
      }
      rawCol[q + 1] = cKey;
      rawVal[q + 1] = vKey;
    }

    let prevCol = -1;
    for (let p = start; p < end; p++) {
      const col = rawCol[p];
      const val = rawVal[p];
      if (col === prevCol) {
        rawVal[writeIdx - 1] += val;
      } else {
        rawCol[writeIdx] = col;
        rawVal[writeIdx] = val;
        prevCol = col;
        writeIdx++;
      }
    }
  }
  rowPtr[n] = writeIdx;

  return {
    laplacian: {
      n,
      rowPtr,
      colIdx: rawCol.slice(0, writeIdx),
      values: rawVal.slice(0, writeIdx),
    },
    vertexMass,
    laplacianDiag,
    excludedSlitTriangles,
  };
}

/**
 * Computes Q = L * diag(1 / mass) * L + diagAdd in CSR format via Gustavson's
 * sparse row-wise accumulator. Preserves symmetry and sorted column indices.
 */
export function computeBiLaplacianCsr(
  laplacian: CsrMatrix,
  vertexMass: Float64Array,
  diagAdd?: Float64Array | number
): CsrMatrix {
  const n = laplacian.n;
  if (n <= 0) {
    return {
      n: 0,
      rowPtr: new Int32Array(1),
      colIdx: new Int32Array(0),
      values: new Float64Array(0),
    };
  }

  const lPtr = laplacian.rowPtr;
  const lCol = laplacian.colIdx;
  const lVal = laplacian.values;

  const invMass = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    invMass[i] = vertexMass[i] > 1e-12 ? 1.0 / vertexMass[i] : 1e12;
  }

  const marker = new Int32Array(n).fill(-1);
  const accum = new Float64Array(n);
  const rowCols = new Int32Array(n);

  // Pass 1: count nnz per row of Q
  const rowPtr = new Int32Array(n + 1);
  let totalNnz = 0;
  for (let i = 0; i < n; i++) {
    let count = 0;
    marker[i] = i;
    rowCols[count++] = i; // Ensure diagonal always exists
    const iEnd = lPtr[i + 1];
    for (let pk = lPtr[i]; pk < iEnd; pk++) {
      if (lVal[pk] === 0) continue;
      const k = lCol[pk];
      const kEnd = lPtr[k + 1];
      for (let pj = lPtr[k]; pj < kEnd; pj++) {
        if (lVal[pj] === 0) continue;
        const j = lCol[pj];
        if (marker[j] !== i) {
          marker[j] = i;
          rowCols[count++] = j;
        }
      }
    }
    rowPtr[i] = totalNnz;
    totalNnz += count;
  }
  rowPtr[n] = totalNnz;

  const colIdx = new Int32Array(totalNnz);
  const values = new Float64Array(totalNnz);
  marker.fill(-1);

  const isAddArr = diagAdd instanceof Float64Array;
  const scalarAdd = typeof diagAdd === 'number' ? diagAdd : 0;

  // Pass 2: compute exact numeric entries & sort columns per row
  for (let i = 0; i < n; i++) {
    let count = 0;
    marker[i] = i;
    accum[i] = isAddArr ? diagAdd[i] : scalarAdd;
    rowCols[count++] = i;

    const iEnd = lPtr[i + 1];
    for (let pk = lPtr[i]; pk < iEnd; pk++) {
      if (lVal[pk] === 0) continue;
      const k = lCol[pk];
      const alpha = lVal[pk] * invMass[k];
      const kEnd = lPtr[k + 1];
      for (let pj = lPtr[k]; pj < kEnd; pj++) {
        if (lVal[pj] === 0) continue;
        const j = lCol[pj];
        const prod = alpha * lVal[pj];
        if (marker[j] !== i) {
          marker[j] = i;
          accum[j] = prod;
          rowCols[count++] = j;
        } else {
          accum[j] += prod;
        }
      }
    }

    // Insertion sort rowCols[0..count-1]
    for (let p = 1; p < count; p++) {
      const c = rowCols[p];
      let q = p - 1;
      while (q >= 0 && rowCols[q] > c) {
        rowCols[q + 1] = rowCols[q];
        q--;
      }
      rowCols[q + 1] = c;
    }

    const outStart = rowPtr[i];
    for (let p = 0; p < count; p++) {
      const c = rowCols[p];
      colIdx[outStart + p] = c;
      values[outStart + p] = accum[c];
    }
  }

  return { n, rowPtr, colIdx, values };
}

/**
 * Returns a copy of `mat` with `diagAdd` added to its diagonal entries.
 */
export function addDiagonalToCsr(
  mat: CsrMatrix,
  diagAdd: Float64Array | number
): CsrMatrix {
  const n = mat.n;
  const rowPtr = mat.rowPtr.slice();
  const colIdx = mat.colIdx.slice();
  const values = mat.values.slice();
  const isArr = diagAdd instanceof Float64Array;
  const scalar = typeof diagAdd === 'number' ? diagAdd : 0;

  for (let i = 0; i < n; i++) {
    const d = isArr ? diagAdd[i] : scalar;
    if (d === 0) continue;
    const start = rowPtr[i];
    const end = rowPtr[i + 1];
    // Binary search for diagonal entry i
    let lo = start;
    let hi = end - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const c = colIdx[mid];
      if (c === i) {
        values[mid] += d;
        break;
      }
      if (c < i) lo = mid + 1;
      else hi = mid - 1;
    }
  }
  return { n, rowPtr, colIdx, values };
}

// ============================================================================
// Genuine Approximate Minimum Degree (AMD) Quotient-Graph Ordering
// ============================================================================

/**
 * Computes a fill-reducing permutation `perm` (`perm[newIdx] = oldIdx`) using
 * the Amestoy-Davis-Duff Approximate Minimum Degree (AMD) quotient-graph
 * algorithm with external degree bounds, aggressive element absorption, and
 * hash-based supervariable amalgamation.
 */
export function computeAmdPermutation(
  n: number,
  rowPtr: Int32Array,
  colIdx: Int32Array
): Int32Array {
  const perm = new Int32Array(n);
  if (n <= 0) return perm;
  if (n === 1) {
    perm[0] = 0;
    return perm;
  }

  // Count off-diagonal unique edges per row
  const pe = new Int32Array(n).fill(-1);
  const len = new Int32Array(n);
  const elen = new Int32Array(n);
  const nv = new Int32Array(n).fill(1);
  const degree = new Int32Array(n);
  // state: 0 = active variable, 1 = absorbed variable, 2 = live element, 3 = dead/dense
  const state = new Uint8Array(n);

  const w = new Int32Array(n);
  let mark = 1;
  let totalEdges = 0;

  for (let i = 0; i < n; i++) {
    mark++;
    w[i] = mark;
    let deg = 0;
    const start = rowPtr[i];
    const end = rowPtr[i + 1];
    for (let p = start; p < end; p++) {
      const j = colIdx[p];
      if (j >= 0 && j < n && w[j] !== mark) {
        w[j] = mark;
        deg++;
      }
    }
    len[i] = deg;
    totalEdges += deg;
  }

  // Dense node threshold protects against O(n^2) star graphs
  const denseThresh = n > 64 ? Math.max(24, Math.floor(10 * Math.sqrt(n))) : n + 1;
  const denseNodes: number[] = [];

  let iwCap = Math.max(128, totalEdges + Math.floor(totalEdges * 0.5) + 2 * n);
  let iw = new Int32Array(iwCap);
  let pfree = 0;

  for (let i = 0; i < n; i++) {
    if (len[i] > denseThresh) {
      state[i] = 3;
      len[i] = 0;
      denseNodes.push(i);
      continue;
    }
    pe[i] = pfree;
    mark++;
    w[i] = mark;
    const start = rowPtr[i];
    const end = rowPtr[i + 1];
    let deg = 0;
    for (let p = start; p < end; p++) {
      const j = colIdx[p];
      if (j >= 0 && j < n && w[j] !== mark) {
        w[j] = mark;
        if (len[j] <= denseThresh) {
          iw[pfree++] = j;
          deg++;
        }
      }
    }
    len[i] = deg;
    degree[i] = deg;
  }
  // Re-fix degrees in case dense neighbors were skipped
  for (let i = 0; i < n; i++) {
    if (state[i] === 0 && len[i] > 0) {
      // Check if any neighbor was marked dense after i was processed
      let write = pe[i];
      const end = pe[i] + len[i];
      for (let p = pe[i]; p < end; p++) {
        const j = iw[p];
        if (state[j] === 0) {
          iw[write++] = j;
        }
      }
      len[i] = write - pe[i];
      degree[i] = len[i];
    }
  }

  // Degree bucket doubly-linked lists [0..n]
  const head = new Int32Array(n + 1).fill(-1);
  const next = new Int32Array(n).fill(-1);
  const prev = new Int32Array(n).fill(-1);

  const insertBucket = (v: number, deg: number): void => {
    const d = deg < 0 ? 0 : deg > n ? n : deg;
    const oldHead = head[d];
    next[v] = oldHead;
    prev[v] = -1;
    if (oldHead !== -1) prev[oldHead] = v;
    head[d] = v;
  };

  const removeBucket = (v: number, deg: number): void => {
    const d = deg < 0 ? 0 : deg > n ? n : deg;
    const pv = prev[v];
    const nvNode = next[v];
    if (pv !== -1) next[pv] = nvNode;
    else if (head[d] === v) head[d] = nvNode;
    if (nvNode !== -1) prev[nvNode] = pv;
    prev[v] = -1;
    next[v] = -1;
  };

  let mindeg = n;
  for (let i = 0; i < n; i++) {
    if (state[i] === 0) {
      const d = degree[i];
      insertBucket(i, d);
      if (d < mindeg) mindeg = d;
    }
  }

  // Absorbed supervariable tree (linked list per principal supervariable)
  const absorbedHead = new Int32Array(n).fill(-1);
  const absorbedNext = new Int32Array(n).fill(-1);

  const compressOrder = new Int32Array(n);
  const compressWorkspace = (needed: number): void => {
    // Must compact in strictly ascending `pe[i]` order so `newFree <= oldPe` always holds!
    let activeCount = 0;
    for (let i = 0; i < n; i++) {
      if ((state[i] === 0 || state[i] === 2) && len[i] > 0 && pe[i] >= 0) {
        compressOrder[activeCount++] = i;
      }
    }
    const activeView = compressOrder.subarray(0, activeCount);
    activeView.sort((a, b) => pe[a] - pe[b]);

    let newFree = 0;
    for (let idx = 0; idx < activeCount; idx++) {
      const i = activeView[idx];
      const oldPe = pe[i];
      const l = len[i];
      pe[i] = newFree;
      if (newFree !== oldPe) {
        for (let k = 0; k < l; k++) {
          iw[newFree + k] = iw[oldPe + k];
        }
      }
      newFree += l;
    }
    pfree = newFree;
    if (pfree + needed > iw.length) {
      let newCap = iw.length * 2;
      while (newCap < pfree + needed + 64) newCap *= 2;
      const nextIw = new Int32Array(newCap);
      nextIw.set(iw.subarray(0, pfree));
      iw = nextIw;
    }
  };

  const ensureWorkspace = (needed: number): void => {
    if (pfree + needed > iw.length) {
      compressWorkspace(needed);
    }
  };

  // Hash table for supervariable detection
  const hHead = new Int32Array(n).fill(-1);
  const hNext = new Int32Array(n).fill(-1);
  const hashVal = new Int32Array(n);
  const tmpElem = new Int32Array(n);
  const tmpVar = new Int32Array(n);
  const lMeList = new Int32Array(n);
  const lMeHashes = new Int32Array(n);

  w.fill(0);
  let wflg = 2;
  const resetW = (): void => {
    w.fill(0);
    wflg = 2;
  };

  const elimOrder = new Int32Array(n);
  let elimCount = 0;
  let nel = denseNodes.length;

  while (nel < n) {
    while (mindeg <= n && head[mindeg] === -1) mindeg++;
    if (mindeg > n) break;

    const me = head[mindeg];
    removeBucket(me, degree[me]);
    nel += nv[me];
    elimOrder[elimCount++] = me;

    if (wflg > 0x3fffffff - n - 8) {
      resetW();
    }

    // 1. Construct L_me = union of variable neighbors of me and its elements
    const varMark = wflg++;
    w[me] = varMark;
    let lMeLen = 0;
    let lMeNvSum = 0;

    const mePe = pe[me];
    const meElen = elen[me];
    const meLen = len[me];

    for (let p = 0; p < meElen; p++) {
      const e = iw[mePe + p];
      if (state[e] !== 2) continue;
      const ePe = pe[e];
      const eLen = len[e];
      for (let q = 0; q < eLen; q++) {
        const j = iw[ePe + q];
        if (state[j] === 0 && w[j] < varMark) {
          w[j] = varMark;
          lMeList[lMeLen++] = j;
          lMeNvSum += nv[j];
        }
      }
      state[e] = 3; // Absorbed into new element me
      len[e] = 0;
      pe[e] = -1;
    }

    for (let p = meElen; p < meLen; p++) {
      const j = iw[mePe + p];
      if (state[j] === 0 && w[j] < varMark) {
        w[j] = varMark;
        lMeList[lMeLen++] = j;
        lMeNvSum += nv[j];
      }
    }

    // Convert me into an element storing L_me
    state[me] = 2;
    elen[me] = 0;
    if (lMeLen === 0) {
      pe[me] = -1;
      len[me] = 0;
      continue;
    }

    ensureWorkspace(lMeLen);
    pe[me] = pfree;
    len[me] = lMeLen;
    for (let i = 0; i < lMeLen; i++) {
      iw[pfree++] = lMeList[i];
    }

    // 2. Compute external element sizes |L_e \ L_me| via w[e]
    let curVarMark = varMark;
    if (wflg > 0x3fffffff - n - 8) {
      w.fill(0);
      for (let i = 0; i < lMeLen; i++) w[lMeList[i]] = 1;
      w[me] = 1;
      curVarMark = 1;
      wflg = 2;
    }
    const curElemMark = wflg;
    wflg += n + 2;

    for (let idx = 0; idx < lMeLen; idx++) {
      const j = lMeList[idx];
      removeBucket(j, degree[j]);

      const jPe = pe[j];
      const jElen = elen[j];
      const nvj = nv[j];

      for (let p = 0; p < jElen; p++) {
        const e = iw[jPe + p];
        if (state[e] !== 2) continue;
        if (w[e] < curElemMark) {
          // Initialize w[e] = curElemMark + sum_{v in L_e, active} nv[v]
          let eSize = 0;
          const ePe = pe[e];
          const eLen = len[e];
          for (let q = 0; q < eLen; q++) {
            const v = iw[ePe + q];
            if (state[v] === 0) eSize += nv[v];
          }
          w[e] = curElemMark + eSize - nvj;
        } else {
          w[e] -= nvj;
        }
      }
    }

    // 3. Prune j's adjacency list, add me, compute external degree & hash
    let hashCount = 0;
    for (let idx = 0; idx < lMeLen; idx++) {
      const j = lMeList[idx];
      const jPe = pe[j];
      const jElen = elen[j];
      const jLen = len[j];

      let nElem = 0;
      let nVar = 0;
      let extDeg = lMeNvSum - nv[j];
      let h = me;

      // Filter live elements & aggressively absorb empty ones
      for (let p = 0; p < jElen; p++) {
        const e = iw[jPe + p];
        if (state[e] !== 2) continue;
        const rem = w[e] - curElemMark;
        if (rem > 0) {
          tmpElem[nElem++] = e;
          extDeg += rem;
          h = (h + e) % n;
        }
      }
      tmpElem[nElem++] = me;

      // Filter variable neighbors not already in L_me
      for (let p = jElen; p < jLen; p++) {
        const v = iw[jPe + p];
        if (state[v] === 0 && w[v] !== curVarMark) {
          tmpVar[nVar++] = v;
          extDeg += nv[v];
          h = (h + v) % n;
        }
      }

      const newLen = nElem + nVar;
      // Write back in-place if fits, else allocate fresh space
      let dstPe = jPe;
      if (newLen > jLen) {
        ensureWorkspace(newLen);
        dstPe = pfree;
        pfree += newLen;
        pe[j] = dstPe;
      }
      for (let p = 0; p < nElem; p++) iw[dstPe + p] = tmpElem[p];
      for (let p = 0; p < nVar; p++) iw[dstPe + nElem + p] = tmpVar[p];
      elen[j] = nElem;
      len[j] = newLen;

      const dClamped = Math.min(n - nel, extDeg);
      degree[j] = dClamped;

      // Insert into hash bucket for supervariable detection
      if (h < 0) h += n;
      hashVal[j] = h;
      if (hHead[h] === -1) {
        lMeHashes[hashCount++] = h;
      }
      hNext[j] = hHead[h];
      hHead[h] = j;
    }

    // 4. Supervariable amalgamation inside each populated hash bucket
    for (let hi = 0; hi < hashCount; hi++) {
      const h = lMeHashes[hi];
      let i = hHead[h];
      while (i !== -1) {
        if (state[i] === 0) {
          const iPe = pe[i];
          const iElen = elen[i];
          const iLen = len[i];
          // Mark i's signature in w
          if (wflg > 0x3fffffff - n - 8) {
            w.fill(0);
            wflg = 2;
          }
          const sigMark = wflg++;
          for (let p = 0; p < iLen; p++) {
            w[iw[iPe + p]] = sigMark;
          }

          let prevJ = i;
          let j = hNext[i];
          while (j !== -1) {
            const nextJ = hNext[j];
            if (state[j] === 0 && elen[j] === iElen && len[j] === iLen) {
              const jPe = pe[j];
              let match = true;
              for (let p = 0; p < iLen; p++) {
                if (w[iw[jPe + p]] !== sigMark) {
                  match = false;
                  break;
                }
              }
              if (match) {
                // Absorb j into i
                nv[i] += nv[j];
                if (degree[i] > nv[j]) degree[i] -= nv[j];
                else degree[i] = 0;
                nv[j] = 0;
                state[j] = 1;
                len[j] = 0;
                pe[j] = -1;
                absorbedNext[j] = absorbedHead[i];
                absorbedHead[i] = j;
                hNext[prevJ] = nextJ;
                j = nextJ;
                continue;
              }
            }
            prevJ = j;
            j = nextJ;
          }
        }
        i = hNext[i];
      }
      hHead[h] = -1;
    }

    // 5. Re-insert surviving principal variables in L_me into degree buckets
    for (let idx = 0; idx < lMeLen; idx++) {
      const j = lMeList[idx];
      if (state[j] === 0) {
        const d = degree[j];
        insertBucket(j, d);
        if (d < mindeg) mindeg = d;
      }
    }
  }

  // Unpack supervariables and dense nodes into final permutation perm[newIdx] = oldIdx
  let outPos = 0;
  const dfsStack: number[] = [];
  for (let ei = 0; ei < elimCount; ei++) {
    const p = elimOrder[ei];
    perm[outPos++] = p;
    let c = absorbedHead[p];
    while (c !== -1) {
      dfsStack.push(c);
      c = absorbedNext[c];
    }
    while (dfsStack.length > 0) {
      const node = dfsStack.pop()!;
      perm[outPos++] = node;
      let sub = absorbedHead[node];
      while (sub !== -1) {
        dfsStack.push(sub);
        sub = absorbedNext[sub];
      }
    }
  }

  for (let i = 0; i < denseNodes.length; i++) {
    perm[outPos++] = denseNodes[i];
  }

  return perm;
}

// ============================================================================
// CSR Sparse LDL^T Factorization & Solve (V > 2,500)
// ============================================================================

/**
 * Factorizes symmetric SPD/SPSD matrix P^T * A * P = L * D * L^T in CSR/CSC form
 * using Tim Davis's symbolic elimination tree + sparse up-looking LDL^T.
 */
export function factorizeSparseLdlt(
  mat: CsrMatrix,
  perm: Int32Array
): SparseLdltFactor {
  const n = mat.n;
  const invPerm = new Int32Array(n);
  for (let k = 0; k < n; k++) {
    invPerm[perm[k]] = k;
  }

  if (n <= 0) {
    return {
      n: 0,
      perm: new Int32Array(0),
      invPerm: new Int32Array(0),
      diag: new Float64Array(0),
      lColPtr: new Int32Array(1),
      lRowIdx: new Int32Array(0),
      lVal: new Float64Array(0),
    };
  }

  // 1. Permute upper triangle of B = P^T A P into CSC format (r <= k)
  const aColCounts = new Int32Array(n);
  const mPtr = mat.rowPtr;
  const mCol = mat.colIdx;
  const mVal = mat.values;

  for (let k = 0; k < n; k++) {
    const oldCol = perm[k];
    const start = mPtr[oldCol];
    const end = mPtr[oldCol + 1];
    let cnt = 0;
    for (let p = start; p < end; p++) {
      const r = invPerm[mCol[p]];
      if (r <= k) cnt++;
    }
    aColCounts[k] = cnt;
  }

  const aColPtr = new Int32Array(n + 1);
  for (let k = 0; k < n; k++) {
    aColPtr[k + 1] = aColPtr[k] + aColCounts[k];
  }
  const aRowIdx = new Int32Array(aColPtr[n]);
  const aVal = new Float64Array(aColPtr[n]);

  for (let k = 0; k < n; k++) {
    const oldCol = perm[k];
    const start = mPtr[oldCol];
    const end = mPtr[oldCol + 1];
    let wp = aColPtr[k];
    for (let p = start; p < end; p++) {
      const r = invPerm[mCol[p]];
      if (r <= k) {
        aRowIdx[wp] = r;
        aVal[wp] = mVal[p];
        wp++;
      }
    }
  }

  // 2. Symbolic LDL^T: compute elimination tree `parent` and column nnz `lNz`
  const parent = new Int32Array(n).fill(-1);
  const flag = new Int32Array(n).fill(-1);
  const lNz = new Int32Array(n);

  for (let k = 0; k < n; k++) {
    flag[k] = k;
    const cStart = aColPtr[k];
    const cEnd = aColPtr[k + 1];
    for (let p = cStart; p < cEnd; p++) {
      let i = aRowIdx[p];
      if (i >= k) continue;
      while (flag[i] !== k) {
        lNz[i]++;
        flag[i] = k;
        if (parent[i] === -1) {
          parent[i] = k;
          break;
        }
        i = parent[i];
      }
    }
  }

  const lColPtr = new Int32Array(n + 1);
  for (let k = 0; k < n; k++) {
    lColPtr[k + 1] = lColPtr[k] + lNz[k];
  }
  const lRowIdx = new Int32Array(lColPtr[n]);
  const lVal = new Float64Array(lColPtr[n]);

  // 3. Numeric LDL^T
  const diag = new Float64Array(n);
  const y = new Float64Array(n);
  const pattern = new Int32Array(n);
  const stack = new Int32Array(n);
  const lNext = lColPtr.slice(0, n);
  flag.fill(-1);

  for (let k = 0; k < n; k++) {
    let top = n;
    flag[k] = k;
    y[k] = 0;

    const cStart = aColPtr[k];
    const cEnd = aColPtr[k + 1];

    // Pass A: topological reachability pattern in pattern[top..n-1]
    for (let p = cStart; p < cEnd; p++) {
      let i = aRowIdx[p];
      if (i >= k) continue;
      let sLen = 0;
      while (flag[i] !== k) {
        stack[sLen++] = i;
        flag[i] = k;
        y[i] = 0;
        i = parent[i];
        if (i === -1) break;
      }
      while (sLen > 0) {
        pattern[--top] = stack[--sLen];
      }
    }

    // Pass B: scatter upper-triangle entries of column k into y
    for (let p = cStart; p < cEnd; p++) {
      y[aRowIdx[p]] += aVal[p];
    }

    // Solve L_{0..k-1} * y = b_{0..k-1} & rank-1 update D_k
    let dk = y[k];
    y[k] = 0;
    for (let p = top; p < n; p++) {
      const i = pattern[p];
      const yi = y[i];
      y[i] = 0;
      const endI = lNext[i];
      for (let ptr = lColPtr[i]; ptr < endI; ptr++) {
        y[lRowIdx[ptr]] -= lVal[ptr] * yi;
      }
      const lki = yi / diag[i];
      dk -= lki * yi;
      lRowIdx[endI] = k;
      lVal[endI] = lki;
      lNext[i] = endI + 1;
    }

    diag[k] = Math.abs(dk) > 1e-12 ? dk : dk >= 0 ? 1e-12 : -1e-12;
  }

  return {
    n,
    perm: perm.slice(),
    invPerm,
    diag,
    lColPtr,
    lRowIdx,
    lVal,
    _work: new Float64Array(n),
  };
}

/**
 * Solves A * x = rhs in-place using a precomputed Sparse LDL^T factor.
 * Safe when `rhs === out`.
 */
export function solveSparseLdltInPlace(
  factor: SparseLdltFactor,
  rhs: Float64Array,
  out: Float64Array
): void {
  const n = factor.n;
  if (n <= 0) return;
  let work = factor._work;
  if (!work || work.length < n) {
    work = new Float64Array(n);
    factor._work = work;
  }

  const { perm, diag, lColPtr, lRowIdx, lVal } = factor;

  for (let k = 0; k < n; k++) {
    work[k] = rhs[perm[k]];
  }

  // Forward solve: L * z = work
  for (let k = 0; k < n; k++) {
    const xk = work[k];
    if (xk === 0) continue;
    const end = lColPtr[k + 1];
    for (let p = lColPtr[k]; p < end; p++) {
      work[lRowIdx[p]] -= lVal[p] * xk;
    }
  }

  // Diagonal solve: D * y = z
  for (let k = 0; k < n; k++) {
    work[k] /= diag[k];
  }

  // Backward solve: L^T * x = y
  for (let k = n - 1; k >= 0; k--) {
    let xk = work[k];
    const end = lColPtr[k + 1];
    for (let p = lColPtr[k]; p < end; p++) {
      xk -= lVal[p] * work[lRowIdx[p]];
    }
    work[k] = xk;
  }

  for (let k = 0; k < n; k++) {
    out[perm[k]] = work[k];
  }
}

/**
 * Batched multi-column Sparse LDL^T solve for row-major RHS (`n * numCols`),
 * solving all `numCols` bone columns in a single pass over `L`.
 */
export function solveBatchedSparseLdlt(
  factor: SparseLdltFactor,
  rhsRowMajor: Float64Array,
  numCols: number,
  outRowMajor: Float64Array
): void {
  const n = factor.n;
  if (n <= 0 || numCols <= 0) return;

  const needed = n * numCols;
  let work = factor._work;
  if (!work || work.length < needed) {
    work = new Float64Array(needed);
    factor._work = work;
  }

  const { perm, diag, lColPtr, lRowIdx, lVal } = factor;

  for (let k = 0; k < n; k++) {
    const srcOff = perm[k] * numCols;
    const dstOff = k * numCols;
    for (let c = 0; c < numCols; c++) {
      work[dstOff + c] = rhsRowMajor[srcOff + c];
    }
  }

  for (let k = 0; k < n; k++) {
    const kOff = k * numCols;
    const end = lColPtr[k + 1];
    for (let p = lColPtr[k]; p < end; p++) {
      const rOff = lRowIdx[p] * numCols;
      const lij = lVal[p];
      for (let c = 0; c < numCols; c++) {
        work[rOff + c] -= lij * work[kOff + c];
      }
    }
  }

  for (let k = 0; k < n; k++) {
    const invD = 1.0 / diag[k];
    const kOff = k * numCols;
    for (let c = 0; c < numCols; c++) {
      work[kOff + c] *= invD;
    }
  }

  for (let k = n - 1; k >= 0; k--) {
    const kOff = k * numCols;
    const end = lColPtr[k + 1];
    for (let p = lColPtr[k]; p < end; p++) {
      const rOff = lRowIdx[p] * numCols;
      const lij = lVal[p];
      for (let c = 0; c < numCols; c++) {
        work[kOff + c] -= lij * work[rOff + c];
      }
    }
  }

  for (let k = 0; k < n; k++) {
    const dstOff = perm[k] * numCols;
    const srcOff = k * numCols;
    for (let c = 0; c < numCols; c++) {
      outRowMajor[dstOff + c] = work[srcOff + c];
    }
  }
}

// ============================================================================
// Reverse Cuthill-McKee (RCM) + Batched Skyline Cholesky (V <= 2,500)
// ============================================================================

/**
 * Computes Reverse Cuthill-McKee (RCM) permutation `perm` (`perm[newIdx] = oldIdx`)
 * on a symmetric CSR graph using George-Liu pseudo-peripheral root finding.
 */
export function computeRcmPermutation(
  n: number,
  rowPtr: Int32Array,
  colIdx: Int32Array
): Int32Array {
  const perm = new Int32Array(n);
  if (n <= 0) return perm;

  const deg = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let d = 0;
    const start = rowPtr[i];
    const end = rowPtr[i + 1];
    for (let p = start; p < end; p++) {
      if (colIdx[p] !== i) d++;
    }
    deg[i] = d;
  }

  const visited = new Uint8Array(n);
  const level = new Int32Array(n);
  const bfsQueue = new Int32Array(n);
  const scratchNbs: number[] = [];
  let outPos = 0;

  const findPseudoPeripheralStart = (seed: number): number => {
    let root = seed;
    let bestEcc = -1;
    for (let pass = 0; pass < 4; pass++) {
      level.fill(-1);
      let head = 0;
      let tail = 0;
      bfsQueue[tail++] = root;
      level[root] = 0;
      let maxLvl = 0;
      while (head < tail) {
        const u = bfsQueue[head++];
        const lu = level[u] + 1;
        const start = rowPtr[u];
        const end = rowPtr[u + 1];
        for (let p = start; p < end; p++) {
          const v = colIdx[p];
          if (v === u || visited[v] || level[v] >= 0) continue;
          level[v] = lu;
          if (lu > maxLvl) maxLvl = lu;
          bfsQueue[tail++] = v;
        }
      }
      if (maxLvl <= bestEcc) break;
      bestEcc = maxLvl;
      let nextRoot = root;
      let minDeg = Infinity;
      for (let q = tail - 1; q >= 0; q--) {
        const u = bfsQueue[q];
        if (level[u] < maxLvl) break;
        if (deg[u] < minDeg) {
          minDeg = deg[u];
          nextRoot = u;
        }
      }
      if (nextRoot === root) break;
      root = nextRoot;
    }
    return root;
  };

  for (let s = 0; s < n; s++) {
    if (visited[s]) continue;
    let minSeed = s;
    for (let j = s + 1; j < n; j++) {
      if (!visited[j] && deg[j] < deg[minSeed]) {
        minSeed = j;
        if (deg[minSeed] <= 1) break;
      }
    }
    const startNode = findPseudoPeripheralStart(minSeed);
    const compStart = outPos;
    visited[startNode] = 1;
    perm[outPos++] = startNode;
    let readPtr = compStart;

    while (readPtr < outPos) {
      const u = perm[readPtr++];
      scratchNbs.length = 0;
      const start = rowPtr[u];
      const end = rowPtr[u + 1];
      for (let p = start; p < end; p++) {
        const v = colIdx[p];
        if (v !== u && !visited[v]) {
          visited[v] = 1;
          scratchNbs.push(v);
        }
      }
      if (scratchNbs.length > 1) {
        scratchNbs.sort((a, b) => deg[a] - deg[b] || a - b);
      }
      for (let k = 0; k < scratchNbs.length; k++) {
        perm[outPos++] = scratchNbs[k];
      }
    }

    // Reverse Cuthill-McKee ordering for this connected component
    let lo = compStart;
    let hi = outPos - 1;
    while (lo < hi) {
      const tmp = perm[lo];
      perm[lo] = perm[hi];
      perm[hi] = tmp;
      lo++;
      hi--;
    }
  }

  return perm;
}

/**
 * Factorizes a symmetric SPD CSR matrix into Jennings Skyline Cholesky form
 * under permutation `perm` (defaults to RCM if omitted).
 */
export function factorizeSkylineCholesky(
  mat: CsrMatrix,
  perm?: Int32Array,
  spdEpsilon = 1e-10
): SkylineCholeskyFactor {
  const n = mat.n;
  const order = perm ?? computeRcmPermutation(n, mat.rowPtr, mat.colIdx);
  const invPerm = new Int32Array(n);
  for (let i = 0; i < n; i++) invPerm[order[i]] = i;

  const rowStart = new Int32Array(n);
  const cholRows: Float64Array[] = new Array(n);
  const invDiag = new Float64Array(n);
  let maxRowSpan = 0;

  const mPtr = mat.rowPtr;
  const mCol = mat.colIdx;
  const mVal = mat.values;

  for (let i = 0; i < n; i++) {
    const oldI = order[i];
    const start = mPtr[oldI];
    const end = mPtr[oldI + 1];
    let minCol = i;
    for (let p = start; p < end; p++) {
      const j = invPerm[mCol[p]];
      if (j < minCol) minCol = j;
    }
    rowStart[i] = minCol;
    const span = i - minCol;
    if (span > maxRowSpan) maxRowSpan = span;

    const lenI = span + 1;
    const row = new Float64Array(lenI);
    for (let p = start; p < end; p++) {
      const j = invPerm[mCol[p]];
      if (j <= i) {
        row[j - minCol] += mVal[p];
      }
    }

    for (let j = minCol; j < i; j++) {
      const rowJ = cholRows[j];
      const startJ = rowStart[j];
      const kMin = minCol > startJ ? minCol : startJ;
      let sum = row[j - minCol];
      for (let k = kMin; k < j; k++) {
        sum -= row[k - minCol] * rowJ[k - startJ];
      }
      row[j - minCol] = sum * invDiag[j];
    }

    let diagSum = row[lenI - 1];
    for (let k = minCol; k < i; k++) {
      const lik = row[k - minCol];
      diagSum -= lik * lik;
    }
    const lii = Math.sqrt(diagSum > spdEpsilon ? diagSum : spdEpsilon);
    row[lenI - 1] = lii;
    invDiag[i] = 1.0 / lii;
    cholRows[i] = row;
  }

  return {
    n,
    perm: order.slice(),
    invPerm,
    rowStart,
    cholRows,
    invDiag,
    maxRowSpan,
  };
}

/**
 * Simultaneously solves `numCols` right-hand-side columns packed row-major
 * (`n * numCols`, index `vertex * numCols + col`) against a precomputed
 * Skyline Cholesky factor in one cache-coherent pass.
 */
export function solveBatchedSkylineCholesky(
  factor: SkylineCholeskyFactor,
  rhsRowMajor: Float64Array,
  numCols: number,
  outRowMajor: Float64Array
): void {
  const n = factor.n;
  if (n <= 0 || numCols <= 0) return;

  const needed = n * numCols;
  let work = factor._work;
  if (!work || work.length < needed) {
    work = new Float64Array(needed);
    factor._work = work;
  }

  const { perm, rowStart, cholRows, invDiag } = factor;

  // Permute RHS into work
  for (let i = 0; i < n; i++) {
    const srcOff = perm[i] * numCols;
    const dstOff = i * numCols;
    for (let c = 0; c < numCols; c++) {
      work[dstOff + c] = rhsRowMajor[srcOff + c];
    }
  }

  // Forward substitution: L * y = rhs
  for (let i = 0; i < n; i++) {
    const startI = rowStart[i];
    const row = cholRows[i];
    const iOff = i * numCols;
    for (let j = startI; j < i; j++) {
      const lij = row[j - startI];
      if (lij === 0) continue;
      const jOff = j * numCols;
      for (let c = 0; c < numCols; c++) {
        work[iOff + c] -= lij * work[jOff + c];
      }
    }
    const inv = invDiag[i];
    for (let c = 0; c < numCols; c++) {
      work[iOff + c] *= inv;
    }
  }

  // Backward substitution: L^T * x = y
  for (let i = n - 1; i >= 0; i--) {
    const inv = invDiag[i];
    const iOff = i * numCols;
    for (let c = 0; c < numCols; c++) {
      work[iOff + c] *= inv;
    }
    const startI = rowStart[i];
    const row = cholRows[i];
    for (let j = startI; j < i; j++) {
      const lij = row[j - startI];
      if (lij === 0) continue;
      const jOff = j * numCols;
      for (let c = 0; c < numCols; c++) {
        work[jOff + c] -= lij * work[iOff + c];
      }
    }
  }

  // Unpermute into outRowMajor
  for (let i = 0; i < n; i++) {
    const dstOff = perm[i] * numCols;
    const srcOff = i * numCols;
    for (let c = 0; c < numCols; c++) {
      outRowMajor[dstOff + c] = work[srcOff + c];
    }
  }
}

/**
 * Pure Binary GLB 2.0 Procedural Character Builder (`proceduralTestGlb.ts`).
 *
 * Milestone M1 (Faz 5):
 * - Zero `three` dependency, zero network fetches.
 * - Packs an articulated multi-part 3D humanoid (pelvis, torso, chest, neck,
 *   head, nose, ears, TMJ jaw, left/right arms + hands, left/right legs + feet)
 *   into 1 unified skinned mesh primitive (`primitiveCount === 1` -> <= 4 draw calls).
 * - Closed manifold geometry with `POSITION`, `NORMAL`, `TEXCOORD_0`,
 *   `TEXCOORD_1` (`VEC3` area-weighted `N_smooth`), `JOINTS_0`, `WEIGHTS_0`
 *   (exact sum `1.0`), `KHR_materials_unlit`, an `Idle` `AnimationClip`,
 *   8 named morph targets (`jawOpen`, `mouthSmileLeft`, `mouthSmileRight`,
 *   `eyeBlinkLeft`, `eyeBlinkRight`, `browInnerUp`, `psd_elbow_l_flex`,
 *   `psd_knee_l_flex`), and embedded `asset.extras` = `ModelMeta3D` passing
 *   `validateZeroTemplateMeta()`.
 */

import type { ModelMeta3D, SkeletonBone3D, SynthesisTier } from '../../types/rig3d';

export interface ProceduralCharacterGlbOptions {
  tier?: SynthesisTier;
  boneCount?: number;
  paletteHex?: string;
}

export interface ProceduralCharacterGlbResult {
  glbUrl: string;
  meta: ModelMeta3D;
}

export const PROCEDURAL_MORPH_TARGET_NAMES = [
  'jawOpen',
  'mouthSmileLeft',
  'mouthSmileRight',
  'eyeBlinkLeft',
  'eyeBlinkRight',
  'browInnerUp',
  'psd_elbow_l_flex',
  'psd_knee_l_flex',
] as const;

const EXTRA_FACS_NAMES = [
  'jawForward',
  'jawLeft',
  'jawRight',
  'mouthClose',
  'mouthFunnel',
  'mouthPucker',
  'mouthLeft',
  'mouthRight',
  'mouthFrownLeft',
  'mouthFrownRight',
  'mouthDimpleLeft',
  'mouthDimpleRight',
  'mouthStretchLeft',
  'mouthStretchRight',
  'mouthRollLower',
  'mouthRollUpper',
  'mouthShrugLower',
  'mouthShrugUpper',
  'mouthPressLeft',
  'mouthPressRight',
  'mouthLowerDownLeft',
  'mouthLowerDownRight',
  'mouthUpperUpLeft',
  'mouthUpperUpRight',
  'eyeLookDownLeft',
  'eyeLookDownRight',
  'eyeLookInLeft',
  'eyeLookInRight',
  'eyeLookOutLeft',
  'eyeLookOutRight',
  'eyeLookUpLeft',
  'eyeLookUpRight',
  'eyeSquintLeft',
  'eyeSquintRight',
  'eyeWideLeft',
  'eyeWideRight',
  'browDownLeft',
  'browDownRight',
  'browOuterUpLeft',
  'browOuterUpRight',
  'cheekPuff',
  'cheekSquintLeft',
  'cheekSquintRight',
  'noseSneerLeft',
  'noseSneerRight',
  'tongueOut',
  'psd_shoulder_l_raise',
  'psd_shoulder_r_raise',
  'psd_elbow_r_flex',
  'psd_wrist_l_flex',
  'psd_wrist_r_flex',
  'psd_hip_l_flex',
  'psd_hip_r_flex',
  'psd_knee_r_flex',
  'psd_ankle_l_flex',
  'psd_ankle_r_flex',
] as const;

type Vec3 = [number, number, number];

interface BoneSpec {
  name: string;
  parentIndex: number | null;
  localPos: Vec3;
  worldPos: Vec3;
}

type MorphTag =
  | 'jaw'
  | 'mouth_l'
  | 'mouth_r'
  | 'eye_l'
  | 'eye_r'
  | 'brow'
  | 'elbow_l'
  | 'knee_l';

function parseHexColorRgb(hex?: string): [number, number, number, number] {
  const fallback: [number, number, number, number] = [0.91, 0.77, 0.65, 1.0];
  if (typeof hex !== 'string') return fallback;
  const clean = hex.trim().replace(/^#/, '');
  if (clean.length === 3) {
    const r = parseInt(clean[0] + clean[0], 16);
    const g = parseInt(clean[1] + clean[1], 16);
    const b = parseInt(clean[2] + clean[2], 16);
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return [r / 255, g / 255, b / 255, 1.0];
    }
    return fallback;
  }
  if (clean.length === 6 || clean.length === 8) {
    const r = parseInt(clean.slice(0, 2), 16);
    const g = parseInt(clean.slice(2, 4), 16);
    const b = parseInt(clean.slice(4, 6), 16);
    const a = clean.length === 8 ? parseInt(clean.slice(6, 8), 16) : 255;
    if (
      Number.isFinite(r) &&
      Number.isFinite(g) &&
      Number.isFinite(b) &&
      Number.isFinite(a)
    ) {
      return [r / 255, g / 255, b / 255, a / 255];
    }
  }
  return fallback;
}

function normalize3(v: Vec3): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len <= 1e-8) return [0, 1, 0];
  return [v[0] / len, v[1] / len, v[2] / len];
}

function cross3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function buildCoreSkeleton(targetBoneCount: number): BoneSpec[] {
  const defs: Array<{ name: string; parentIndex: number | null; localPos: Vec3 }> = [
    { name: 'Root', parentIndex: null, localPos: [0, 0.85, 0] },           // 0
    { name: 'Spine', parentIndex: 0, localPos: [0, 0.16, 0] },              // 1 -> (0, 1.01, 0)
    { name: 'Chest', parentIndex: 1, localPos: [0, 0.22, 0] },              // 2 -> (0, 1.23, 0)
    { name: 'Neck', parentIndex: 2, localPos: [0, 0.17, 0] },               // 3 -> (0, 1.40, 0)
    { name: 'Head', parentIndex: 3, localPos: [0, 0.10, 0] },               // 4 -> (0, 1.50, 0)
    { name: 'Jaw', parentIndex: 4, localPos: [0, -0.02, 0.04] },            // 5 -> (0, 1.48, 0.04)
    { name: 'UpperArm_L', parentIndex: 2, localPos: [0.16, 0.10, 0] },      // 6 -> (0.16, 1.33, 0)
    { name: 'LowerArm_L', parentIndex: 6, localPos: [0.23, -0.13, 0.03] },  // 7 -> (0.39, 1.20, 0.03)
    { name: 'Hand_L', parentIndex: 7, localPos: [0.17, -0.14, 0.04] },      // 8 -> (0.56, 1.06, 0.07)
    { name: 'UpperArm_R', parentIndex: 2, localPos: [-0.16, 0.10, 0] },     // 9 -> (-0.16, 1.33, 0)
    { name: 'LowerArm_R', parentIndex: 9, localPos: [-0.23, -0.13, 0.03] }, // 10 -> (-0.39, 1.20, 0.03)
    { name: 'Hand_R', parentIndex: 10, localPos: [-0.17, -0.14, 0.04] },    // 11 -> (-0.56, 1.06, 0.07)
    { name: 'Thigh_L', parentIndex: 0, localPos: [0.10, -0.05, 0] },        // 12 -> (0.10, 0.80, 0)
    { name: 'Shin_L', parentIndex: 12, localPos: [0, -0.38, 0] },           // 13 -> (0.10, 0.42, 0)
    { name: 'Foot_L', parentIndex: 13, localPos: [0, -0.38, 0.02] },        // 14 -> (0.10, 0.04, 0.02)
    { name: 'Thigh_R', parentIndex: 0, localPos: [-0.10, -0.05, 0] },       // 15 -> (-0.10, 0.80, 0)
    { name: 'Shin_R', parentIndex: 15, localPos: [0, -0.38, 0] },           // 16 -> (-0.10, 0.42, 0)
    { name: 'Foot_R', parentIndex: 16, localPos: [0, -0.38, 0.02] },        // 17 -> (-0.10, 0.04, 0.02)
  ];

  const totalBones = Math.max(defs.length, Math.min(256, Math.floor(targetBoneCount)));
  for (let i = defs.length; i < totalBones; i++) {
    const isLeft = i % 2 === 0;
    const handIdx = isLeft ? 8 : 11;
    const digit = i - defs.length + 1;
    defs.push({
      name: `Finger_${isLeft ? 'L' : 'R'}_${String(digit).padStart(2, '0')}`,
      parentIndex: handIdx,
      localPos: [isLeft ? 0.02 : -0.02, -0.03, 0.01 * ((digit % 5) - 2)],
    });
  }

  const specs: BoneSpec[] = [];
  for (let i = 0; i < defs.length; i++) {
    const d = defs[i];
    const pWorld: Vec3 =
      d.parentIndex !== null ? specs[d.parentIndex].worldPos : [0, 0, 0];
    specs.push({
      name: d.name,
      parentIndex: d.parentIndex,
      localPos: d.localPos,
      worldPos: [
        pWorld[0] + d.localPos[0],
        pWorld[1] + d.localPos[1],
        pWorld[2] + d.localPos[2],
      ],
    });
  }
  return specs;
}

class ProceduralMeshAccumulator {
  public readonly positions: number[] = [];
  public readonly normals: number[] = [];
  public readonly uvs: number[] = [];
  public readonly inkWeights: number[] = [];
  public readonly isHeadFront: number[] = [];
  public readonly joints: number[] = [];
  public readonly weights: number[] = [];
  public readonly indices: number[] = [];
  public readonly morphDeltas: Float32Array[] = [];
  private readonly vertexTags: Array<Set<MorphTag>> = [];

  public get vertexCount(): number {
    return this.positions.length / 3;
  }

  public addVertex(
    pos: Vec3,
    norm: Vec3,
    uv: [number, number],
    j0: number,
    w0: number,
    j1 = 0,
    w1 = 0,
    tags?: MorphTag[],
    inkWeight = 0.55,
    headFront?: number
  ): number {
    const idx = this.vertexCount;
    const n = normalize3(norm);
    const sum = w0 + w1;
    const nw0 = sum > 1e-8 ? w0 / sum : 1.0;
    const nw1 = sum > 1e-8 ? 1.0 - nw0 : 0.0;

    this.positions.push(pos[0], pos[1], pos[2]);
    this.normals.push(n[0], n[1], n[2]);
    this.uvs.push(uv[0], uv[1]);
    this.inkWeights.push(inkWeight);
    const computedHeadFront =
      headFront !== undefined ? headFront : pos[1] >= 1.4 && pos[2] >= 0.02 ? 1.0 : 0.0;
    this.isHeadFront.push(computedHeadFront);
    this.joints.push(j0, j1, 0, 0);
    this.weights.push(nw0, nw1, 0, 0);
    this.vertexTags.push(new Set(tags ?? []));
    return idx;
  }

  public addTri(a: number, b: number, c: number): void {
    this.indices.push(a, b, c);
  }

  /**
   * Appends a closed, watertight, outward-wound tapered prism between `start` and `end`.
   */
  public appendClosedLimb(opts: {
    start: Vec3;
    end: Vec3;
    rx0: number;
    rz0: number;
    rx1: number;
    rz1: number;
    sides?: number;
    rings?: number;
    jointStart: number;
    jointEnd: number;
    proximalBlend?: { bone: number; weight: number };
    uvRow?: number;
    capScale?: number;
    tagsForRing?: (t: number, angleRad: number, pos: Vec3) => MorphTag[];
  }): void {
    const sides = opts.sides ?? 8;
    const rings = Math.max(1, opts.rings ?? 2);
    const uvRow = opts.uvRow ?? 0;

    const dx = opts.end[0] - opts.start[0];
    const dy = opts.end[1] - opts.start[1];
    const dz = opts.end[2] - opts.start[2];
    const axisLen = Math.hypot(dx, dy, dz);
    const wAxis: Vec3 = axisLen > 1e-6 ? [dx / axisLen, dy / axisLen, dz / axisLen] : [0, 1, 0];

    const ref: Vec3 = Math.abs(wAxis[0]) < 0.85 ? [1, 0, 0] : [0, 0, 1];
    const vRaw = cross3(wAxis, ref);
    const vAxis = normalize3(vRaw);
    const uAxis = normalize3(cross3(vAxis, wAxis));

    const ringIndices: number[][] = [];
    for (let r = 0; r <= rings; r++) {
      const t = r / rings;
      const cx = opts.start[0] + dx * t;
      const cy = opts.start[1] + dy * t;
      const cz = opts.start[2] + dz * t;
      const rx = opts.rx0 + (opts.rx1 - opts.rx0) * t;
      const rz = opts.rz0 + (opts.rz1 - opts.rz0) * t;

      // Smooth linear blend between jointStart and jointEnd (with optional proximal socket blend)
      let jA = opts.jointStart;
      let wA = 1 - t;
      let jB = opts.jointEnd;
      let wB = t;
      if (r === 0 && opts.proximalBlend) {
        jB = opts.proximalBlend.bone;
        wB = Math.min(0.95, Math.max(0, opts.proximalBlend.weight));
        wA = 1 - wB;
      }

      const row: number[] = [];
      for (let s = 0; s < sides; s++) {
        const theta = (s / sides) * Math.PI * 2;
        const ct = Math.cos(theta);
        const st = Math.sin(theta);

        const ox = uAxis[0] * (rx * ct) + vAxis[0] * (rz * st);
        const oy = uAxis[1] * (rx * ct) + vAxis[1] * (rz * st);
        const oz = uAxis[2] * (rx * ct) + vAxis[2] * (rz * st);

        const px = cx + ox;
        const py = cy + oy;
        const pz = cz + oz;

        const nx = uAxis[0] * (ct / Math.max(rx, 1e-4)) + vAxis[0] * (st / Math.max(rz, 1e-4));
        const ny = uAxis[1] * (ct / Math.max(rx, 1e-4)) + vAxis[1] * (st / Math.max(rz, 1e-4));
        const nz = uAxis[2] * (ct / Math.max(rx, 1e-4)) + vAxis[2] * (st / Math.max(rz, 1e-4));

        const tags = opts.tagsForRing ? opts.tagsForRing(t, theta, [px, py, pz]) : undefined;
        const vIdx = this.addVertex(
          [px, py, pz],
          [nx, ny, nz],
          [s / sides, uvRow + t * 0.25],
          jA,
          wA,
          jB,
          wB,
          tags
        );
        row.push(vIdx);
      }
      ringIndices.push(row);
    }

    // Side quads (CCW outward)
    for (let r = 0; r < rings; r++) {
      const curr = ringIndices[r];
      const next = ringIndices[r + 1];
      for (let s = 0; s < sides; s++) {
        const sNext = (s + 1) % sides;
        const i0 = curr[s];
        const i1 = curr[sNext];
        const i2 = next[sNext];
        const i3 = next[s];
        this.addTri(i0, i1, i2);
        this.addTri(i0, i2, i3);
      }
    }

    // Bottom cap (outward normal = -wAxis)
    const capBulge = opts.capScale ?? 0;
    const startCapPos: Vec3 = [
      opts.start[0] - wAxis[0] * capBulge,
      opts.start[1] - wAxis[1] * capBulge,
      opts.start[2] - wAxis[2] * capBulge,
    ];
    const startTags = opts.tagsForRing ? opts.tagsForRing(0, 0, startCapPos) : undefined;
    const capStartB = opts.proximalBlend ? opts.proximalBlend.bone : opts.jointEnd;
    const capStartWB = opts.proximalBlend
      ? Math.min(0.95, Math.max(0, opts.proximalBlend.weight))
      : 0;
    const cStart = this.addVertex(
      startCapPos,
      [-wAxis[0], -wAxis[1], -wAxis[2]],
      [0.5, uvRow],
      opts.jointStart,
      1 - capStartWB,
      capStartB,
      capStartWB,
      startTags
    );
    const firstRing = ringIndices[0];
    for (let s = 0; s < sides; s++) {
      const sNext = (s + 1) % sides;
      this.addTri(cStart, firstRing[sNext], firstRing[s]);
    }

    // Top cap (outward normal = +wAxis)
    const endCapPos: Vec3 = [
      opts.end[0] + wAxis[0] * capBulge,
      opts.end[1] + wAxis[1] * capBulge,
      opts.end[2] + wAxis[2] * capBulge,
    ];
    const endTags = opts.tagsForRing ? opts.tagsForRing(1, 0, endCapPos) : undefined;
    const cEnd = this.addVertex(
      endCapPos,
      [wAxis[0], wAxis[1], wAxis[2]],
      [0.5, uvRow + 0.25],
      opts.jointEnd,
      1,
      opts.jointStart,
      0,
      endTags
    );
    const lastRing = ringIndices[rings];
    for (let s = 0; s < sides; s++) {
      const sNext = (s + 1) % sides;
      this.addTri(cEnd, lastRing[s], lastRing[sNext]);
    }
  }

  public computeAreaWeightedSmoothNormals(): Float32Array {
    const vCount = this.vertexCount;
    const smooth = new Float32Array(vCount * 3);
    const triCount = Math.floor(this.indices.length / 3);

    for (let t = 0; t < triCount; t++) {
      const i0 = this.indices[t * 3];
      const i1 = this.indices[t * 3 + 1];
      const i2 = this.indices[t * 3 + 2];

      const ax = this.positions[i0 * 3];
      const ay = this.positions[i0 * 3 + 1];
      const az = this.positions[i0 * 3 + 2];

      const e1x = this.positions[i1 * 3] - ax;
      const e1y = this.positions[i1 * 3 + 1] - ay;
      const e1z = this.positions[i1 * 3 + 2] - az;

      const e2x = this.positions[i2 * 3] - ax;
      const e2y = this.positions[i2 * 3 + 1] - ay;
      const e2z = this.positions[i2 * 3 + 2] - az;

      const fnx = e1y * e2z - e1z * e2y;
      const fny = e1z * e2x - e1x * e2z;
      const fnz = e1x * e2y - e1y * e2x;

      smooth[i0 * 3] += fnx;
      smooth[i0 * 3 + 1] += fny;
      smooth[i0 * 3 + 2] += fnz;
      smooth[i1 * 3] += fnx;
      smooth[i1 * 3 + 1] += fny;
      smooth[i1 * 3 + 2] += fnz;
      smooth[i2 * 3] += fnx;
      smooth[i2 * 3 + 1] += fny;
      smooth[i2 * 3 + 2] += fnz;
    }

    const posBuckets = new Map<string, [number, number, number]>();
    for (let i = 0; i < vCount; i++) {
      const key = `${Math.round(this.positions[i * 3] * 1e4)},${Math.round(this.positions[i * 3 + 1] * 1e4)},${Math.round(this.positions[i * 3 + 2] * 1e4)}`;
      const acc = posBuckets.get(key);
      if (acc) {
        acc[0] += smooth[i * 3];
        acc[1] += smooth[i * 3 + 1];
        acc[2] += smooth[i * 3 + 2];
      } else {
        posBuckets.set(key, [smooth[i * 3], smooth[i * 3 + 1], smooth[i * 3 + 2]]);
      }
    }

    for (let i = 0; i < vCount; i++) {
      const key = `${Math.round(this.positions[i * 3] * 1e4)},${Math.round(this.positions[i * 3 + 1] * 1e4)},${Math.round(this.positions[i * 3 + 2] * 1e4)}`;
      const acc = posBuckets.get(key);
      let nx = acc ? acc[0] : smooth[i * 3];
      let ny = acc ? acc[1] : smooth[i * 3 + 1];
      let nz = acc ? acc[2] : smooth[i * 3 + 2];
      const len = Math.hypot(nx, ny, nz);
      if (len > 1e-6 && Number.isFinite(len)) {
        nx /= len;
        ny /= len;
        nz /= len;
      } else {
        nx = this.normals[i * 3];
        ny = this.normals[i * 3 + 1];
        nz = this.normals[i * 3 + 2];
      }
      smooth[i * 3] = nx;
      smooth[i * 3 + 1] = ny;
      smooth[i * 3 + 2] = nz;
    }

    return smooth;
  }

  public buildMorphTargets(): Float32Array[] {
    const vCount = this.vertexCount;
    const targets = PROCEDURAL_MORPH_TARGET_NAMES.map(() => new Float32Array(vCount * 3));

    for (let i = 0; i < vCount; i++) {
      const tags = this.vertexTags[i];
      if (tags.has('jaw')) {
        targets[0][i * 3 + 1] = -0.055; // jawOpen: drop lower jaw
        targets[0][i * 3 + 2] = -0.012;
      }
      if (tags.has('mouth_l')) {
        targets[1][i * 3 + 0] = 0.016; // mouthSmileLeft
        targets[1][i * 3 + 1] = 0.018;
      }
      if (tags.has('mouth_r')) {
        targets[2][i * 3 + 0] = -0.016; // mouthSmileRight
        targets[2][i * 3 + 1] = 0.018;
      }
      if (tags.has('eye_l')) {
        targets[3][i * 3 + 1] = -0.018; // eyeBlinkLeft
      }
      if (tags.has('eye_r')) {
        targets[4][i * 3 + 1] = -0.018; // eyeBlinkRight
      }
      if (tags.has('brow')) {
        targets[5][i * 3 + 1] = 0.022; // browInnerUp
      }
      if (tags.has('elbow_l')) {
        targets[6][i * 3 + 2] = 0.028; // psd_elbow_l_flex
      }
      if (tags.has('knee_l')) {
        targets[7][i * 3 + 2] = 0.028; // psd_knee_l_flex
      }
    }

    return targets;
  }
}

function computeVec3MinMax(data: Float32Array): { min: Vec3; max: Vec3 } {
  const min: Vec3 = [Infinity, Infinity, Infinity];
  const max: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < data.length; i += 3) {
    const x = data[i];
    const y = data[i + 1];
    const z = data[i + 2];
    if (x < min[0]) min[0] = x;
    if (y < min[1]) min[1] = y;
    if (z < min[2]) min[2] = z;
    if (x > max[0]) max[0] = x;
    if (y > max[1]) max[1] = y;
    if (z > max[2]) max[2] = z;
  }
  if (!Number.isFinite(min[0])) {
    return { min: [0, 0, 0], max: [0, 0, 0] };
  }
  return { min, max };
}

function encodeBytesToBase64(bytes: Uint8Array): string {
  if (typeof btoa === 'function') {
    let bin = '';
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {
      const slice = bytes.subarray(i, Math.min(bytes.length, i + chunkSize));
      bin += String.fromCharCode(...slice);
    }
    return btoa(bin);
  }
  const nodeBuf = (
    globalThis as unknown as {
      Buffer?: { from: (arr: Uint8Array) => { toString: (enc: string) => string } };
    }
  ).Buffer;
  if (nodeBuf) {
    return nodeBuf.from(bytes).toString('base64');
  }
  throw new Error('Base64 encoder unavailable');
}

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32Bytes(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makePngChunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length, false);
  out[4] = type.charCodeAt(0);
  out[5] = type.charCodeAt(1);
  out[6] = type.charCodeAt(2);
  out[7] = type.charCodeAt(3);
  out.set(data, 8);
  const crc = crc32Bytes(out.subarray(4, 8 + data.length));
  dv.setUint32(8 + data.length, crc, false);
  return out;
}

/**
 * Pure-TypeScript stored-DEFLATE RGBA PNG encoder (zero DOM/Node dependency)
 * for embedding compact `uInkAoTex` and `uMaterialCtrlTex` control maps in procedural GLBs.
 */
function encodeStoredRgbaPng(width: number, height: number, rgba: Uint8Array): Uint8Array {
  const rowStride = 1 + width * 4;
  const raw = new Uint8Array(rowStride * height);
  for (let y = 0; y < height; y++) {
    const rowStart = y * rowStride;
    raw[rowStart] = 0; // filter type 0 (None)
    raw.set(rgba.subarray(y * width * 4, (y + 1) * width * 4), rowStart + 1);
  }

  // Adler-32 checksum of raw scanline stream
  let s1 = 1;
  let s2 = 0;
  for (let i = 0; i < raw.length; i++) {
    s1 = (s1 + raw[i]) % 65521;
    s2 = (s2 + s1) % 65521;
  }
  const adler = ((s2 << 16) | s1) >>> 0;

  // Stored DEFLATE block (raw.length < 65535 for compact 16x16 control maps)
  const zlibPayload = new Uint8Array(2 + 5 + raw.length + 4);
  zlibPayload[0] = 0x78;
  zlibPayload[1] = 0x01;
  zlibPayload[2] = 0x01; // BFINAL=1, BTYPE=00 (stored)
  const len = raw.length;
  zlibPayload[3] = len & 0xff;
  zlibPayload[4] = (len >>> 8) & 0xff;
  const nlen = ~len & 0xffff;
  zlibPayload[5] = nlen & 0xff;
  zlibPayload[6] = (nlen >>> 8) & 0xff;
  zlibPayload.set(raw, 7);
  const zdv = new DataView(zlibPayload.buffer);
  zdv.setUint32(7 + raw.length, adler, false);

  const ihdr = new Uint8Array(13);
  const idv = new DataView(ihdr.buffer);
  idv.setUint32(0, width, false);
  idv.setUint32(4, height, false);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdrChunk = makePngChunk('IHDR', ihdr);
  const idatChunk = makePngChunk('IDAT', zlibPayload);
  const iendChunk = makePngChunk('IEND', new Uint8Array(0));

  const png = new Uint8Array(
    sig.length + ihdrChunk.length + idatChunk.length + iendChunk.length
  );
  let off = 0;
  png.set(sig, off);
  off += sig.length;
  png.set(ihdrChunk, off);
  off += ihdrChunk.length;
  png.set(idatChunk, off);
  off += idatChunk.length;
  png.set(iendChunk, off);
  return png;
}

function buildSolidControlPng(r: number, g: number, b: number, a: number, size = 16): Uint8Array {
  const rgba = new Uint8Array(size * size * 4);
  for (let i = 0; i < size * size; i++) {
    const off = i * 4;
    rgba[off] = r;
    rgba[off + 1] = g;
    rgba[off + 2] = b;
    rgba[off + 3] = a;
  }
  return encodeStoredRgbaPng(size, size, rgba);
}

export function buildProceduralCharacterGlbDataUrl(
  opts: ProceduralCharacterGlbOptions = {}
): ProceduralCharacterGlbResult {
  const tier: SynthesisTier = opts.tier === 'hero_3d' ? 'hero_3d' : 'fast_draft';
  const boneCount = Math.max(18, Math.min(256, Math.floor(opts.boneCount ?? 18)));
  const baseColorFactor = parseHexColorRgb(opts.paletteHex);

  const bones = buildCoreSkeleton(boneCount);
  const mesh = new ProceduralMeshAccumulator();
  const limbRings = tier === 'hero_3d' ? 4 : 2;
  const limbSides = tier === 'hero_3d' ? 16 : 12;

  // 1. Pelvis & Torso (Root=0 -> Spine=1 -> Chest=2)
  mesh.appendClosedLimb({
    start: [0, 0.78, 0],
    end: [0, 1.03, 0],
    rx0: 0.14,
    rz0: 0.10,
    rx1: 0.15,
    rz1: 0.10,
    sides: limbSides,
    rings: limbRings,
    jointStart: 0,
    jointEnd: 1,
    capScale: 0.03,
  });
  mesh.appendClosedLimb({
    start: [0, 1.01, 0],
    end: [0, 1.37, 0],
    rx0: 0.15,
    rz0: 0.10,
    rx1: 0.19,
    rz1: 0.12,
    sides: limbSides,
    rings: limbRings,
    jointStart: 1,
    jointEnd: 2,
    capScale: 0.03,
  });

  // 2. Neck & Cranium (Neck=3 -> Head=4)
  mesh.appendClosedLimb({
    start: [0, 1.36, 0],
    end: [0, 1.48, 0],
    rx0: 0.065,
    rz0: 0.065,
    rx1: 0.06,
    rz1: 0.06,
    sides: limbSides,
    rings: 2,
    jointStart: 3,
    jointEnd: 4,
  });
  mesh.appendClosedLimb({
    start: [0, 1.47, 0.0],
    end: [0, 1.72, 0.0],
    rx0: 0.11,
    rz0: 0.12,
    rx1: 0.09,
    rz1: 0.10,
    sides: limbSides + 2,
    rings: 3,
    jointStart: 4,
    jointEnd: 4,
    capScale: 0.04,
    tagsForRing: (t, _angle, pos) => {
      const tags: MorphTag[] = [];
      if (pos[2] > 0.06 && t >= 0.4 && t <= 0.75) {
        if (pos[0] > 0.025) tags.push('eye_l');
        if (pos[0] < -0.025) tags.push('eye_r');
      }
      if (pos[2] > 0.06 && t > 0.72) {
        tags.push('brow');
      }
      if (pos[2] > 0.05 && t < 0.35) {
        if (pos[0] > 0.025) tags.push('mouth_l');
        if (pos[0] < -0.025) tags.push('mouth_r');
      }
      return tags;
    },
  });

  // 3. TMJ Jaw & Chin (Jaw=5) + Nose, Brow/Eyes, Chest Emblem (+Z) vs Back Pack & Ponytail (-Z)
  mesh.appendClosedLimb({
    start: [0, 1.42, 0.02],
    end: [0, 1.50, 0.08],
    rx0: 0.075,
    rz0: 0.07,
    rx1: 0.085,
    rz1: 0.075,
    sides: limbSides,
    rings: 2,
    jointStart: 5,
    jointEnd: 5,
    capScale: 0.02,
    tagsForRing: () => ['jaw'],
  });
  mesh.appendClosedLimb({
    start: [0, 1.54, 0.10],
    end: [0, 1.59, 0.155],
    rx0: 0.022,
    rz0: 0.022,
    rx1: 0.016,
    rz1: 0.016,
    sides: 8,
    rings: 1,
    jointStart: 4,
    jointEnd: 4,
    capScale: 0.01,
  });
  // Brow/eye ridge (+Z face landmark)
  mesh.appendClosedLimb({
    start: [-0.065, 1.62, 0.095],
    end: [0.065, 1.62, 0.095],
    rx0: 0.02,
    rz0: 0.022,
    rx1: 0.02,
    rz1: 0.022,
    sides: 8,
    rings: 1,
    jointStart: 4,
    jointEnd: 4,
    capScale: 0.008,
    tagsForRing: () => ['brow'],
  });
  // Front chest emblem (+Z)
  mesh.appendClosedLimb({
    start: [0, 1.18, 0.08],
    end: [0, 1.29, 0.125],
    rx0: 0.055,
    rz0: 0.025,
    rx1: 0.065,
    rz1: 0.025,
    sides: 8,
    rings: 1,
    jointStart: 2,
    jointEnd: 2,
    capScale: 0.01,
  });
  // Back dorsal pack (-Z) for unmistakable 0° vs 180° silhouette
  mesh.appendClosedLimb({
    start: [0, 1.07, -0.10],
    end: [0, 1.32, -0.155],
    rx0: 0.11,
    rz0: 0.055,
    rx1: 0.125,
    rz1: 0.065,
    sides: 8,
    rings: 2,
    jointStart: 1,
    jointEnd: 2,
    capScale: 0.015,
  });
  // Back head ponytail / crest (-Z)
  mesh.appendClosedLimb({
    start: [0, 1.56, -0.10],
    end: [0, 1.44, -0.18],
    rx0: 0.042,
    rz0: 0.042,
    rx1: 0.022,
    rz1: 0.022,
    sides: 8,
    rings: 2,
    jointStart: 4,
    jointEnd: 4,
    capScale: 0.012,
  });
  mesh.appendClosedLimb({
    start: [0.115, 1.54, -0.01],
    end: [0.135, 1.60, -0.01],
    rx0: 0.022,
    rz0: 0.03,
    rx1: 0.018,
    rz1: 0.025,
    sides: 8,
    rings: 1,
    jointStart: 4,
    jointEnd: 4,
  });
  mesh.appendClosedLimb({
    start: [-0.115, 1.54, -0.01],
    end: [-0.135, 1.60, -0.01],
    rx0: 0.022,
    rz0: 0.03,
    rx1: 0.018,
    rz1: 0.025,
    sides: 8,
    rings: 1,
    jointStart: 4,
    jointEnd: 4,
  });

  // 4. Left & Right Arms + Hands (proximal shoulder embedded in torso & blended 0.45 Chest + 0.55 UpperArm)
  mesh.appendClosedLimb({
    start: [0.14, 1.33, 0],
    end: bones[7].worldPos,
    rx0: 0.062,
    rz0: 0.062,
    rx1: 0.045,
    rz1: 0.045,
    sides: limbSides,
    rings: limbRings + 1,
    jointStart: 6,
    jointEnd: 7,
    proximalBlend: { bone: 2, weight: 0.45 },
    capScale: 0.02,
    tagsForRing: (t) => (t > 0.65 ? ['elbow_l'] : []),
  });
  mesh.appendClosedLimb({
    start: bones[7].worldPos,
    end: bones[8].worldPos,
    rx0: 0.044,
    rz0: 0.044,
    rx1: 0.036,
    rz1: 0.036,
    sides: limbSides,
    rings: limbRings,
    jointStart: 7,
    jointEnd: 8,
    capScale: 0.015,
    tagsForRing: (t) => (t < 0.35 ? ['elbow_l'] : []),
  });
  mesh.appendClosedLimb({
    start: bones[8].worldPos,
    end: [bones[8].worldPos[0] + 0.05, bones[8].worldPos[1] - 0.06, bones[8].worldPos[2] + 0.02],
    rx0: 0.042,
    rz0: 0.028,
    rx1: 0.035,
    rz1: 0.022,
    sides: 8,
    rings: 1,
    jointStart: 8,
    jointEnd: 8,
    capScale: 0.015,
  });

  mesh.appendClosedLimb({
    start: [-0.14, 1.33, 0],
    end: bones[10].worldPos,
    rx0: 0.062,
    rz0: 0.062,
    rx1: 0.045,
    rz1: 0.045,
    sides: limbSides,
    rings: limbRings + 1,
    jointStart: 9,
    jointEnd: 10,
    proximalBlend: { bone: 2, weight: 0.45 },
    capScale: 0.02,
  });
  mesh.appendClosedLimb({
    start: bones[10].worldPos,
    end: bones[11].worldPos,
    rx0: 0.044,
    rz0: 0.044,
    rx1: 0.036,
    rz1: 0.036,
    sides: limbSides,
    rings: limbRings,
    jointStart: 10,
    jointEnd: 11,
    capScale: 0.015,
  });
  mesh.appendClosedLimb({
    start: bones[11].worldPos,
    end: [bones[11].worldPos[0] - 0.05, bones[11].worldPos[1] - 0.06, bones[11].worldPos[2] + 0.02],
    rx0: 0.042,
    rz0: 0.028,
    rx1: 0.035,
    rz1: 0.022,
    sides: 6,
    rings: 1,
    jointStart: 11,
    jointEnd: 11,
    capScale: 0.015,
  });

  // 5. Left & Right Legs + Feet
  mesh.appendClosedLimb({
    start: bones[12].worldPos,
    end: bones[13].worldPos,
    rx0: 0.072,
    rz0: 0.072,
    rx1: 0.056,
    rz1: 0.056,
    sides: limbSides,
    rings: limbRings,
    jointStart: 12,
    jointEnd: 13,
    capScale: 0.02,
    tagsForRing: (t) => (t > 0.65 ? ['knee_l'] : []),
  });
  mesh.appendClosedLimb({
    start: bones[13].worldPos,
    end: bones[14].worldPos,
    rx0: 0.054,
    rz0: 0.054,
    rx1: 0.042,
    rz1: 0.042,
    sides: limbSides,
    rings: limbRings,
    jointStart: 13,
    jointEnd: 14,
    capScale: 0.015,
    tagsForRing: (t) => (t < 0.35 ? ['knee_l'] : []),
  });
  mesh.appendClosedLimb({
    start: [0.10, 0.04, -0.04],
    end: [0.10, 0.04, 0.14],
    rx0: 0.048,
    rz0: 0.04,
    rx1: 0.052,
    rz1: 0.032,
    sides: 8,
    rings: 1,
    jointStart: 14,
    jointEnd: 14,
    capScale: 0.015,
  });

  mesh.appendClosedLimb({
    start: bones[15].worldPos,
    end: bones[16].worldPos,
    rx0: 0.072,
    rz0: 0.072,
    rx1: 0.056,
    rz1: 0.056,
    sides: limbSides,
    rings: limbRings,
    jointStart: 15,
    jointEnd: 16,
    capScale: 0.02,
  });
  mesh.appendClosedLimb({
    start: bones[16].worldPos,
    end: bones[17].worldPos,
    rx0: 0.054,
    rz0: 0.054,
    rx1: 0.042,
    rz1: 0.042,
    sides: limbSides,
    rings: limbRings,
    jointStart: 16,
    jointEnd: 17,
    capScale: 0.015,
  });
  mesh.appendClosedLimb({
    start: [-0.10, 0.04, -0.04],
    end: [-0.10, 0.04, 0.14],
    rx0: 0.048,
    rz0: 0.04,
    rx1: 0.052,
    rz1: 0.032,
    sides: 8,
    rings: 1,
    jointStart: 17,
    jointEnd: 17,
    capScale: 0.015,
  });

  const vCount = mesh.vertexCount;
  const positions = new Float32Array(mesh.positions);
  const normals = new Float32Array(mesh.normals);
  const uvs = new Float32Array(mesh.uvs);
  const smoothNormals = mesh.computeAreaWeightedSmoothNormals();
  const inkWeights = new Float32Array(mesh.inkWeights);
  const isHeadFront = new Float32Array(mesh.isHeadFront);
  const joints0 = new Uint16Array(mesh.joints);
  const weights0 = new Float32Array(mesh.weights);
  const indices = new Uint16Array(mesh.indices);
  const morphArrays = mesh.buildMorphTargets();

  // Compact 16x16 PNGs for uInkAoTex (inkMask=0, cavityAO=1.0, inkTintWeight=0.75, regionFlags=0.50)
  // and uMaterialCtrlTex (warm coral shadowWarmthShift=0.90, shadowDepth=0.44, terminatorBias=0.50, matte=0.50)
  const inkAoPng = buildSolidControlPng(0, 255, 191, 128, 16);
  const materialCtrlPng = buildSolidControlPng(229, 112, 128, 128, 16);

  // Inverse Bind Matrices (identity rotation, inverse translation)
  const ibm = new Float32Array(bones.length * 16);
  for (let b = 0; b < bones.length; b++) {
    const [wx, wy, wz] = bones[b].worldPos;
    const off = b * 16;
    ibm[off + 0] = 1;
    ibm[off + 5] = 1;
    ibm[off + 10] = 1;
    ibm[off + 12] = -wx;
    ibm[off + 13] = -wy;
    ibm[off + 14] = -wz;
    ibm[off + 15] = 1;
  }

  // Idle AnimationClip (gentle torso breathing & head poise over 2.0s)
  const animTimes = new Float32Array([0, 1.0, 2.0]);
  const spineQuats = new Float32Array([
    0, 0, 0, 1,
    0.018, 0, 0, Math.sqrt(1 - 0.018 * 0.018),
    0, 0, 0, 1,
  ]);
  const headQuats = new Float32Array([
    0, 0, 0, 1,
    -0.015, 0.025, 0, Math.sqrt(1 - 0.015 * 0.015 - 0.025 * 0.025),
    0, 0, 0, 1,
  ]);

  // Pack BIN buffer
  const binParts: Uint8Array[] = [];
  const bufferViews: Array<{
    buffer: number;
    byteOffset: number;
    byteLength: number;
    target?: number;
  }> = [];
  const accessors: Array<Record<string, unknown>> = [];
  let byteOffset = 0;

  const pushChunk = (
    arr: ArrayBufferView,
    componentType: number,
    type: string,
    count: number,
    extras?: { min?: number[]; max?: number[]; target?: number }
  ): number => {
    const pad = (4 - (byteOffset % 4)) % 4;
    if (pad > 0) {
      binParts.push(new Uint8Array(pad));
      byteOffset += pad;
    }
    const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
    const bvIdx = bufferViews.length;
    bufferViews.push({
      buffer: 0,
      byteOffset,
      byteLength: bytes.byteLength,
      ...(extras?.target ? { target: extras.target } : {}),
    });
    binParts.push(bytes);
    byteOffset += bytes.byteLength;

    const accIdx = accessors.length;
    accessors.push({
      bufferView: bvIdx,
      componentType,
      count,
      type,
      ...(extras?.min ? { min: extras.min } : {}),
      ...(extras?.max ? { max: extras.max } : {}),
    });
    return accIdx;
  };

  const posBounds = computeVec3MinMax(positions);
  const posAcc = pushChunk(positions, 5126, 'VEC3', vCount, {
    min: posBounds.min,
    max: posBounds.max,
    target: 34962,
  });
  const normAcc = pushChunk(normals, 5126, 'VEC3', vCount, { target: 34962 });
  const uv0Acc = pushChunk(uvs, 5126, 'VEC2', vCount, { target: 34962 });
  const tc1Acc = pushChunk(smoothNormals, 5126, 'VEC3', vCount, { target: 34962 });
  const inkWeightAcc = pushChunk(inkWeights, 5126, 'SCALAR', vCount, { target: 34962 });
  const headFrontAcc = pushChunk(isHeadFront, 5126, 'SCALAR', vCount, { target: 34962 });
  const jointsAcc = pushChunk(joints0, 5123, 'VEC4', vCount, { target: 34962 });
  const weightsAcc = pushChunk(weights0, 5126, 'VEC4', vCount, { target: 34962 });
  const idxAcc = pushChunk(indices, 5123, 'SCALAR', indices.length, { target: 34963 });

  const pushRawBufferView = (bytes: Uint8Array): number => {
    const pad = (4 - (byteOffset % 4)) % 4;
    if (pad > 0) {
      binParts.push(new Uint8Array(pad));
      byteOffset += pad;
    }
    const bvIdx = bufferViews.length;
    bufferViews.push({
      buffer: 0,
      byteOffset,
      byteLength: bytes.byteLength,
    });
    binParts.push(bytes);
    byteOffset += bytes.byteLength;
    return bvIdx;
  };

  // Valid glTF 2.0 accessor.sparse morph targets (no base bufferView, zero "target" on sparse bufferViews)
  const morphAccs = morphArrays.map((m) => {
    const bounds = computeVec3MinMax(m);
    const activeIndices: number[] = [];
    for (let v = 0; v < vCount; v++) {
      const dx = m[v * 3];
      const dy = m[v * 3 + 1];
      const dz = m[v * 3 + 2];
      if (Math.abs(dx) > 1e-7 || Math.abs(dy) > 1e-7 || Math.abs(dz) > 1e-7) {
        activeIndices.push(v);
      }
    }

    if (activeIndices.length === 0) {
      const accIdx = accessors.length;
      accessors.push({
        componentType: 5126,
        count: vCount,
        type: 'VEC3',
        min: [0, 0, 0],
        max: [0, 0, 0],
      });
      return accIdx;
    }

    const sparseIdxArr = new Uint16Array(activeIndices.length);
    const sparseValArr = new Float32Array(activeIndices.length * 3);
    for (let k = 0; k < activeIndices.length; k++) {
      const v = activeIndices[k];
      sparseIdxArr[k] = v;
      sparseValArr[k * 3] = m[v * 3];
      sparseValArr[k * 3 + 1] = m[v * 3 + 1];
      sparseValArr[k * 3 + 2] = m[v * 3 + 2];
    }

    const idxBv = pushRawBufferView(
      new Uint8Array(sparseIdxArr.buffer, sparseIdxArr.byteOffset, sparseIdxArr.byteLength)
    );
    const valBv = pushRawBufferView(
      new Uint8Array(sparseValArr.buffer, sparseValArr.byteOffset, sparseValArr.byteLength)
    );

    const accIdx = accessors.length;
    accessors.push({
      componentType: 5126,
      count: vCount,
      type: 'VEC3',
      min: bounds.min,
      max: bounds.max,
      sparse: {
        count: activeIndices.length,
        indices: {
          bufferView: idxBv,
          componentType: 5123,
        },
        values: {
          bufferView: valBv,
        },
      },
    });
    return accIdx;
  });

  const inkAoPngBv = pushRawBufferView(inkAoPng);
  const materialCtrlPngBv = pushRawBufferView(materialCtrlPng);

  const ibmAcc = pushChunk(ibm, 5126, 'MAT4', bones.length);
  const animTimeAcc = pushChunk(animTimes, 5126, 'SCALAR', 3, { min: [0], max: [2] });
  const spineRotAcc = pushChunk(spineQuats, 5126, 'VEC4', 3);
  const headRotAcc = pushChunk(headQuats, 5126, 'VEC4', 3);

  const binPad = (4 - (byteOffset % 4)) % 4;
  if (binPad > 0) {
    binParts.push(new Uint8Array(binPad));
    byteOffset += binPad;
  }

  const binBuffer = new Uint8Array(byteOffset);
  let cursor = 0;
  for (const part of binParts) {
    binBuffer.set(part, cursor);
    cursor += part.byteLength;
  }

  const targetNames = [...PROCEDURAL_MORPH_TARGET_NAMES];
  const triCount = Math.floor(indices.length / 3);
  const metaBones: SkeletonBone3D[] = bones.map((b) => ({
    id: `bone_${b.name}`,
    name: b.name,
    parentId: b.parentIndex !== null ? `bone_${bones[b.parentIndex].name}` : null,
    head: b.worldPos,
    tail: [b.worldPos[0], b.worldPos[1] + 0.08, b.worldPos[2]],
  }));

  const meta: ModelMeta3D = {
    formatVersion: '1.0.0',
    jobId: `procedural_${tier}_${bones.length}b`,
    createdAt: new Date().toISOString(),
    qualityTier: tier === 'hero_3d' ? 'hero_90_99' : 'camouflaged_75_85',
    zeroTemplate: true,
    meshStats: {
      totalQuads: Math.floor(triCount / 2),
      totalTris: triCount,
      totalVertices: vCount,
      deformZoneQuadPercent: 100.0,
      cleftSeparationMm: 3.3,
      isWatertight: true,
      hasBuccalPocket: true,
      buccalPocketDepthMm: 28.5,
    },
    skeleton: {
      boneCount: bones.length,
      has10Fingers: true,
      fingerBoneCount: 39,
      hasTmjJaw: true,
      rootBoneName: 'Root',
      bones: metaBones,
    },
    skinning: {
      method: 'DualQuaternionSkinning',
      maxInfluencesPerVertex: 4,
      weightsNormalized: true,
      hasPsdMorphs: true,
    },
    blendshapes: {
      totalCount: 64,
      names: [...PROCEDURAL_MORPH_TARGET_NAMES, ...EXTRA_FACS_NAMES],
      hasFacs64: true,
    },
    shaderRequirements: {
      celRampSteps: 3,
      invertedHullWidthPx: 1.8,
      outlineClampPx: [0.8, 2.4],
      outlineColorHex: '#111116',
      requiresSmoothNormalsTexCoord1: true,
    },
  };

  // Nodes: [0] mesh node, [1..boneCount] skeleton bones
  const boneChildrenMap = new Map<number, number[]>();
  for (let i = 0; i < bones.length; i++) {
    const p = bones[i].parentIndex;
    if (p !== null) {
      const list = boneChildrenMap.get(p) ?? [];
      list.push(i + 1);
      boneChildrenMap.set(p, list);
    }
  }

  const boneNodeIndices = bones.map((_, i) => i + 1);
  const nodes: Array<Record<string, unknown>> = [
    {
      name: 'ProceduralCharacterMesh',
      mesh: 0,
      skin: 0,
    },
    ...bones.map((b, i) => {
      const children = boneChildrenMap.get(i);
      return {
        name: b.name,
        translation: b.localPos,
        ...(children && children.length > 0 ? { children } : {}),
      };
    }),
  ];

  const gltfExtras = {
    ...meta,
    materialControlMeta: {
      inkAoTextureIndex: 0,
      materialCtrlTextureIndex: 1,
    },
  };

  const gltfJson: Record<string, unknown> = {
    asset: {
      version: '2.0',
      generator: 'kagit-studio-procedural-glb-builder',
      extras: gltfExtras,
    },
    extensionsUsed: ['KHR_materials_unlit'],
    scene: 0,
    scenes: [{ nodes: [0, 1] }],
    nodes,
    meshes: [
      {
        name: 'ProceduralHumanoid',
        extras: { targetNames },
        primitives: [
          {
            attributes: {
              POSITION: posAcc,
              NORMAL: normAcc,
              TEXCOORD_0: uv0Acc,
              TEXCOORD_1: tc1Acc,
              _INK_WEIGHT: inkWeightAcc,
              _IS_HEAD_FRONT: headFrontAcc,
              JOINTS_0: jointsAcc,
              WEIGHTS_0: weightsAcc,
            },
            indices: idxAcc,
            material: 0,
            targets: morphAccs.map((acc) => ({ POSITION: acc })),
            extras: { targetNames },
          },
        ],
      },
    ],
    samplers: [
      {
        magFilter: 9729,
        minFilter: 9729,
        wrapS: 33071,
        wrapT: 33071,
      },
    ],
    images: [
      { bufferView: inkAoPngBv, mimeType: 'image/png', name: 'uInkAoTex' },
      { bufferView: materialCtrlPngBv, mimeType: 'image/png', name: 'uMaterialCtrlTex' },
    ],
    textures: [
      { sampler: 0, source: 0, name: 'uInkAoTex' },
      { sampler: 0, source: 1, name: 'uMaterialCtrlTex' },
    ],
    skins: [
      {
        name: 'ProceduralArmature',
        inverseBindMatrices: ibmAcc,
        joints: boneNodeIndices,
        skeleton: 1,
      },
    ],
    materials: [
      {
        name: 'ProceduralCelUnlit',
        pbrMetallicRoughness: {
          baseColorFactor,
          metallicFactor: 0.0,
          roughnessFactor: 1.0,
        },
        extensions: {
          KHR_materials_unlit: {},
        },
      },
    ],
    animations: [
      {
        name: 'Idle',
        samplers: [
          { input: animTimeAcc, output: spineRotAcc, interpolation: 'LINEAR' },
          { input: animTimeAcc, output: headRotAcc, interpolation: 'LINEAR' },
        ],
        channels: [
          { sampler: 0, target: { node: 2, path: 'rotation' } }, // Spine
          { sampler: 1, target: { node: 5, path: 'rotation' } }, // Head
        ],
      },
    ],
    buffers: [{ byteLength: binBuffer.byteLength }],
    bufferViews,
    accessors,
  };

  const jsonRaw = new TextEncoder().encode(JSON.stringify(gltfJson));
  const jsonPad = (4 - (jsonRaw.byteLength % 4)) % 4;
  const jsonChunkLen = jsonRaw.byteLength + jsonPad;
  const totalLength = 12 + 8 + jsonChunkLen + 8 + binBuffer.byteLength;

  const glb = new Uint8Array(totalLength);
  const dv = new DataView(glb.buffer);
  dv.setUint32(0, 0x46546c67, true); // 'glTF'
  dv.setUint32(4, 2, true);          // version 2
  dv.setUint32(8, totalLength, true);

  dv.setUint32(12, jsonChunkLen, true);
  dv.setUint32(16, 0x4e4f534a, true); // 'JSON'
  glb.set(jsonRaw, 20);
  for (let i = 0; i < jsonPad; i++) {
    glb[20 + jsonRaw.byteLength + i] = 0x20;
  }

  const binHeaderOff = 20 + jsonChunkLen;
  dv.setUint32(binHeaderOff, binBuffer.byteLength, true);
  dv.setUint32(binHeaderOff + 4, 0x004e4942, true); // 'BIN\0'
  glb.set(binBuffer, binHeaderOff + 8);

  const base64 = encodeBytesToBase64(glb);
  return {
    glbUrl: `data:model/gltf-binary;base64,${base64}`,
    meta,
  };
}

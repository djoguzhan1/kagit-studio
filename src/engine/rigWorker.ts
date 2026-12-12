import { analyzeAutoRigRGBA, type AutoRigReport } from './autoRigSetupEngine';
import type { DrawingAnatomy } from './cartoonMotionEngine';
import {
  buildConformingSkinnedMeshRGBA,
  buildSilhouetteConformingMeshRGBA,
  type ConformingMeshBuildOptions,
  type ConformingSkinnedMesh,
  type UniversalCreatureClass,
} from './conformingMeshEngine';
import { buildUniversalCreatureMeshRGBA } from './universalCreatureRig';
import { computeDepthAndNormalRGBA } from './normalMapEngine';
import {
  buildRigPackManifestV1,
  evaluateStage5RigQualityGate,
  reheatMeshRegionSPD,
  type RigPackBinaryManifestV1,
  type Stage5QualityReport,
} from './rigQualityGate';
import {
  prepareRigPackBaseRGBA,
  resolveCreatureClassFromBaseRGBA,
  type LimbPartId,
  type PreparedRigPackBaseRGBA,
} from './skeletonSkinEngine';

/**
 * INKTROPE V4 Dedicated Rig Construction Web Worker
 * -------------------------------------------------
 * Runs full character base extraction (`prepareRigPackBaseRGBA`), 200-320px Ink-Watershed
 * topology, Adaptive CDT triangulation, BBW/CoR weight computation, multi-bone socket mini-atlas
 * inpainting, and Felzenszwalb-Huttenlocher EDT normal-map generation strictly off the UI thread
 * with zero DOM dependency and zero-copy Transferable ArrayBuffers!
 */

const MAX_RIG_WORKER_DIM = 8_192;

export type RigWorkerErrorCode =
  | 'INVALID_DIMENSIONS'
  | 'INVALID_BUFFER'
  | 'QUALITY_GATE_FAILED'
  | 'INTERNAL_ERROR';

export interface RigWorkerRequest {
  id: number;
  kind:
    | 'build-full-pack'
    | 'build-humanoid-mesh'
    | 'build-creature-mesh'
    | 'build-silhouette-mesh'
    | 'compute-normals'
    | 'analyze-auto-rig'
    | 'run-quality-gate'
    | 'reheat-region';
  width: number;
  height: number;
  rgbaBuffer: ArrayBuffer;
  anatomy?: DrawingAnatomy;
  creatureClass?: UniversalCreatureClass;
  meshOptions?: ConformingMeshBuildOptions;
  mesh?: ConformingSkinnedMesh;
  badVertices?: Uint32Array;
  badVerticesBuffer?: ArrayBuffer;
  autoReheat?: boolean;
  sha256Source?: string;
  includeManifest?: boolean;
}

export interface RigWorkerFullPackPayload {
  base: PreparedRigPackBaseRGBA;
  creatureClass: UniversalCreatureClass;
  skinnedMesh: ConformingSkinnedMesh | null;
  silhouetteMesh: ConformingSkinnedMesh | null;
}

export interface RigWorkerResponse {
  id: number;
  ok: boolean;
  mesh?: ConformingSkinnedMesh | null;
  fullPack?: RigWorkerFullPackPayload;
  autoRigReport?: AutoRigReport;
  normalBuffer?: ArrayBuffer;
  depthBuffer?: ArrayBuffer;
  qualityGateReport?: Stage5QualityReport;
  reheatResult?: { updatedCount: number; elapsedMs: number };
  rigPackManifest?: RigPackBinaryManifestV1;
  elapsedMs: number;
  error?: string;
  errorCode?: RigWorkerErrorCode;
}

function addNonEmptyBuffer(view: ArrayBufferView | undefined | null, into: Set<Transferable>): void {
  if (view && view.byteLength > 0 && view.buffer.byteLength > 0) {
    into.add(view.buffer);
  }
}

function sanitizeBuiltMesh(mesh: ConformingSkinnedMesh | null | undefined): ConformingSkinnedMesh | null {
  if (!mesh) return null;
  if (
    !Number.isFinite(mesh.vertexCount) ||
    mesh.vertexCount < 3 ||
    !mesh.triangles ||
    mesh.triangles.length < 3 ||
    mesh.triangles.length % 3 !== 0 ||
    !mesh.restUV ||
    mesh.restUV.length !== mesh.vertexCount * 2
  ) {
    return null;
  }
  for (let i = 0; i < mesh.restUV.length; i++) {
    if (!Number.isFinite(mesh.restUV[i])) {
      return null;
    }
  }
  return mesh;
}

export function collectMeshTransferables(mesh: ConformingSkinnedMesh | null, into: Set<Transferable>): void {
  if (!mesh) return;
  addNonEmptyBuffer(mesh.restUV, into);
  addNonEmptyBuffer(mesh.boneIndices, into);
  addNonEmptyBuffer(mesh.boneWeights, into);
  addNonEmptyBuffer(mesh.vertexShade, into);
  addNonEmptyBuffer(mesh.vertexShadeMirrored, into);
  addNonEmptyBuffer(mesh.vertexRegion, into);
  addNonEmptyBuffer(mesh.triangles, into);
  addNonEmptyBuffer(mesh.triangleLayer, into);
  addNonEmptyBuffer(mesh.trianglesMirrored, into);
  addNonEmptyBuffer(mesh.corUV, into);

  const meshExt = mesh as ConformingSkinnedMesh & {
    creaseJointData?: Float32Array;
    vertexStiffness?: Float32Array;
  };
  addNonEmptyBuffer(meshExt.creaseJointData, into);
  addNonEmptyBuffer(meshExt.vertexStiffness, into);
  addNonEmptyBuffer(mesh.faceMetaUint16, into);
  addNonEmptyBuffer(mesh.psdDataFloat32, into);
  addNonEmptyBuffer(mesh.isZeroAreaSlit, into);
  addNonEmptyBuffer(mesh.triangleRole, into);
  addNonEmptyBuffer(mesh.boneIndices2, into);
  addNonEmptyBuffer(mesh.boneWeights2, into);
  addNonEmptyBuffer(mesh.faceAuxAtlas?.atlasPremulRgba, into);
  addNonEmptyBuffer(mesh.normalMapScratchRgba, into);

  if (mesh.inpaintedMiniAtlas) {
    addNonEmptyBuffer(mesh.inpaintedMiniAtlas.atlasRgba, into);
  }
  if (mesh.inpaintedSubPatches) {
    for (const sp of mesh.inpaintedSubPatches) {
      addNonEmptyBuffer(sp.rgba, into);
    }
  }
  // Inspect own data descriptor without triggering any lazy getter
  const socketDesc = Object.getOwnPropertyDescriptor(mesh, 'inpaintedSocketOnlyRgba');
  if (socketDesc && 'value' in socketDesc && socketDesc.value instanceof Uint8ClampedArray) {
    addNonEmptyBuffer(socketDesc.value, into);
  }
}

function collectBaseTransferables(base: PreparedRigPackBaseRGBA, into: Set<Transferable>): void {
  addNonEmptyBuffer(base.filledRgba, into);
  addNonEmptyBuffer(base.nightFilledRgba, into);
  const partIds: LimbPartId[] = ['head', 'torso', 'arm_l', 'arm_r', 'leg_l', 'leg_r'];
  for (const id of partIds) {
    const p = base.partsRgba[id];
    if (!p) continue;
    addNonEmptyBuffer(p.rgba, into);
    addNonEmptyBuffer(p.darkRgba, into);
    addNonEmptyBuffer(p.nightRgba, into);
    addNonEmptyBuffer(p.nightFarRgba, into);
  }
}

function postWorkerResponseSafe(
  workerSelf: Worker,
  resp: RigWorkerResponse,
  xfer?: Iterable<Transferable>,
  excludeBuffer?: ArrayBuffer
): void {
  if (!xfer) {
    workerSelf.postMessage(resp);
    return;
  }
  const safeXfer: Transferable[] = [];
  for (const item of xfer) {
    if (item instanceof ArrayBuffer) {
      if (item.byteLength > 0 && item !== excludeBuffer) {
        safeXfer.push(item);
      }
    } else {
      safeXfer.push(item);
    }
  }
  try {
    workerSelf.postMessage(resp, safeXfer);
  } catch (postErr) {
    workerSelf.postMessage({
      id: resp.id,
      ok: false,
      elapsedMs: resp.elapsedMs,
      error: postErr instanceof Error ? postErr.message : 'RigWorker transferable post failed',
    } satisfies RigWorkerResponse);
  }
}

if (typeof self !== 'undefined' && typeof (self as unknown as { postMessage?: unknown }).postMessage === 'function') {
  const workerSelf = self as unknown as Worker;

  self.onmessage = (evt: MessageEvent<RigWorkerRequest>) => {
    const req = evt?.data;
    const t0 = performance.now();

    if (!req || typeof req !== 'object' || typeof req.id !== 'number') {
      return;
    }

    const width = Math.floor(Number(req.width));
    const height = Math.floor(Number(req.height));
    if (
      !Number.isFinite(width) ||
      !Number.isFinite(height) ||
      width <= 0 ||
      height <= 0 ||
      width > MAX_RIG_WORKER_DIM ||
      height > MAX_RIG_WORKER_DIM
    ) {
      postWorkerResponseSafe(workerSelf, {
        id: req.id,
        ok: false,
        mesh: null,
        elapsedMs: performance.now() - t0,
        error: `Invalid rig dimensions (${String(req.width)}x${String(req.height)})`,
        errorCode: 'INVALID_DIMENSIONS',
      });
      return;
    }

    const isMeshOnlyOp = req.kind === 'run-quality-gate' || req.kind === 'reheat-region';
    const expectedByteLen = width * height * 4;
    if (!isMeshOnlyOp) {
      if (
        !(req.rgbaBuffer instanceof ArrayBuffer) ||
        req.rgbaBuffer.byteLength < expectedByteLen ||
        expectedByteLen <= 0
      ) {
        postWorkerResponseSafe(workerSelf, {
          id: req.id,
          ok: false,
          mesh: null,
          elapsedMs: performance.now() - t0,
          error: 'Invalid, empty, or detached RGBA buffer',
          errorCode: 'INVALID_BUFFER',
        });
        return;
      }
    } else if (!req.mesh) {
      postWorkerResponseSafe(workerSelf, {
        id: req.id,
        ok: false,
        mesh: null,
        elapsedMs: performance.now() - t0,
        error: 'Missing mesh payload for quality gate or reheat operation',
        errorCode: 'INVALID_BUFFER',
      });
      return;
    }

    try {
      if (req.kind === 'run-quality-gate' && req.mesh) {
        const report = evaluateStage5RigQualityGate(req.mesh, {
          width,
          height,
          autoReheat: req.autoReheat ?? true,
        });
        req.mesh.qualityGateReport = report;
        const xfer = new Set<Transferable>();
        collectMeshTransferables(req.mesh, xfer);
        const rigPackManifest =
          req.includeManifest && req.sha256Source
            ? buildRigPackManifestV1(req.mesh, {
                sha256Source: req.sha256Source,
                qualityGate: report,
              }).manifest
            : undefined;
        postWorkerResponseSafe(
          workerSelf,
          {
            id: req.id,
            ok: report.passed,
            mesh: req.mesh,
            qualityGateReport: report,
            rigPackManifest,
            elapsedMs: performance.now() - t0,
            errorCode: report.passed ? undefined : 'QUALITY_GATE_FAILED',
            error: report.passed ? undefined : 'Stage 5 rig quality gate failed',
          },
          xfer,
          req.rgbaBuffer
        );
        return;
      }

      if (req.kind === 'reheat-region' && req.mesh) {
        const badVerts =
          req.badVertices instanceof Uint32Array
            ? req.badVertices
            : req.badVerticesBuffer instanceof ArrayBuffer
              ? new Uint32Array(req.badVerticesBuffer)
              : new Uint32Array(0);
        const reheatResult = reheatMeshRegionSPD(req.mesh, badVerts);
        const xfer = new Set<Transferable>();
        collectMeshTransferables(req.mesh, xfer);
        postWorkerResponseSafe(
          workerSelf,
          {
            id: req.id,
            ok: true,
            mesh: req.mesh,
            reheatResult,
            elapsedMs: performance.now() - t0,
          },
          xfer,
          req.rgbaBuffer
        );
        return;
      }

      const rgba = new Uint8ClampedArray(req.rgbaBuffer, 0, expectedByteLen);
      if (req.kind === 'build-full-pack' && req.anatomy) {
        const base = prepareRigPackBaseRGBA(rgba, width, height, req.anatomy);
        if (base.sw <= 0 || base.sh <= 0 || base.filledRgba.length < base.sw * base.sh * 4) {
          postWorkerResponseSafe(workerSelf, {
            id: req.id,
            ok: false,
            elapsedMs: performance.now() - t0,
            error: 'Empty or degenerate rig base buffer',
            errorCode: 'INVALID_BUFFER',
          });
          return;
        }
        const creatureClass = resolveCreatureClassFromBaseRGBA(base, req.creatureClass);
        const rawSkinned =
          creatureClass === 'humanoid'
            ? buildConformingSkinnedMeshRGBA(base.filledRgba, base.sw, base.sh, base.anatomy, req.meshOptions)
            : buildUniversalCreatureMeshRGBA(
                base.filledRgba,
                base.sw,
                base.sh,
                base.anatomy,
                creatureClass,
                req.meshOptions
              );
        const skinnedMesh = sanitizeBuiltMesh(rawSkinned);
        const qualityGateReport = skinnedMesh
          ? evaluateStage5RigQualityGate(skinnedMesh, {
              width: base.sw,
              height: base.sh,
              autoReheat: true,
            })
          : undefined;
        if (skinnedMesh && qualityGateReport) {
          skinnedMesh.qualityGateReport = qualityGateReport;
        }
        const rigPackManifest =
          skinnedMesh && qualityGateReport && req.includeManifest && req.sha256Source
            ? buildRigPackManifestV1(skinnedMesh, {
                sha256Source: req.sha256Source,
                qualityGate: qualityGateReport,
              }).manifest
            : undefined;
        const rawSilhouette =
          skinnedMesh ?? buildSilhouetteConformingMeshRGBA(base.filledRgba, base.sw, base.sh);
        const silhouetteMesh = sanitizeBuiltMesh(rawSilhouette);

        const xfer = new Set<Transferable>();
        collectBaseTransferables(base, xfer);
        collectMeshTransferables(skinnedMesh, xfer);
        if (silhouetteMesh && silhouetteMesh !== skinnedMesh) {
          collectMeshTransferables(silhouetteMesh, xfer);
        }

        const resp: RigWorkerResponse = {
          id: req.id,
          ok: true,
          fullPack: {
            base,
            creatureClass,
            skinnedMesh,
            silhouetteMesh,
          },
          qualityGateReport,
          rigPackManifest,
          elapsedMs: performance.now() - t0,
        };
        postWorkerResponseSafe(workerSelf, resp, xfer, req.rgbaBuffer);
      } else if (req.kind === 'build-humanoid-mesh' && req.anatomy) {
        const mesh = sanitizeBuiltMesh(
          buildConformingSkinnedMeshRGBA(rgba, width, height, req.anatomy, req.meshOptions)
        );
        const qualityGateReport = mesh
          ? evaluateStage5RigQualityGate(mesh, { width, height, autoReheat: true })
          : undefined;
        if (mesh && qualityGateReport) {
          mesh.qualityGateReport = qualityGateReport;
        }
        const xfer = new Set<Transferable>();
        collectMeshTransferables(mesh, xfer);
        const resp: RigWorkerResponse = {
          id: req.id,
          ok: true,
          mesh,
          qualityGateReport,
          elapsedMs: performance.now() - t0,
        };
        postWorkerResponseSafe(workerSelf, resp, xfer, req.rgbaBuffer);
      } else if (req.kind === 'build-creature-mesh' && req.anatomy && req.creatureClass) {
        const mesh = sanitizeBuiltMesh(
          buildUniversalCreatureMeshRGBA(
            rgba,
            width,
            height,
            req.anatomy,
            req.creatureClass,
            req.meshOptions
          )
        );
        const qualityGateReport = mesh
          ? evaluateStage5RigQualityGate(mesh, { width, height, autoReheat: true })
          : undefined;
        if (mesh && qualityGateReport) {
          mesh.qualityGateReport = qualityGateReport;
        }
        const xfer = new Set<Transferable>();
        collectMeshTransferables(mesh, xfer);
        const resp: RigWorkerResponse = {
          id: req.id,
          ok: true,
          mesh,
          qualityGateReport,
          elapsedMs: performance.now() - t0,
        };
        postWorkerResponseSafe(workerSelf, resp, xfer, req.rgbaBuffer);
      } else if (req.kind === 'build-silhouette-mesh') {
        const mesh = sanitizeBuiltMesh(buildSilhouetteConformingMeshRGBA(rgba, width, height));
        const xfer = new Set<Transferable>();
        collectMeshTransferables(mesh, xfer);
        const resp: RigWorkerResponse = {
          id: req.id,
          ok: true,
          mesh,
          elapsedMs: performance.now() - t0,
        };
        postWorkerResponseSafe(workerSelf, resp, xfer, req.rgbaBuffer);
      } else if (req.kind === 'compute-normals') {
        const { depthRgba, normalRgba } = computeDepthAndNormalRGBA(rgba, width, height);
        const depthBuf = depthRgba.buffer as ArrayBuffer;
        const normalBuf = normalRgba.buffer as ArrayBuffer;
        const resp: RigWorkerResponse = {
          id: req.id,
          ok: true,
          depthBuffer: depthBuf,
          normalBuffer: normalBuf,
          elapsedMs: performance.now() - t0,
        };
        postWorkerResponseSafe(workerSelf, resp, [depthBuf, normalBuf], req.rgbaBuffer);
      } else if (req.kind === 'analyze-auto-rig') {
        const autoRigReport = analyzeAutoRigRGBA(rgba, width, height, {
          anatomy: req.anatomy,
          creatureClass: req.creatureClass,
        });
        const resp: RigWorkerResponse = {
          id: req.id,
          ok: true,
          autoRigReport,
          elapsedMs: performance.now() - t0,
        };
        postWorkerResponseSafe(workerSelf, resp);
      } else {
        postWorkerResponseSafe(workerSelf, {
          id: req.id,
          ok: false,
          elapsedMs: performance.now() - t0,
          error: 'Unknown or incomplete rig worker request',
          errorCode: 'INTERNAL_ERROR',
        });
      }
    } catch (err) {
      postWorkerResponseSafe(workerSelf, {
        id: req.id,
        ok: false,
        elapsedMs: performance.now() - t0,
        error: err instanceof Error ? err.message : String(err),
        errorCode: 'INTERNAL_ERROR',
      });
    }
  };
}

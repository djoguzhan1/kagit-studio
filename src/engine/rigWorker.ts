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

export interface RigWorkerRequest {
  id: number;
  kind:
    | 'build-full-pack'
    | 'build-humanoid-mesh'
    | 'build-creature-mesh'
    | 'build-silhouette-mesh'
    | 'compute-normals';
  width: number;
  height: number;
  rgbaBuffer: ArrayBuffer;
  anatomy?: DrawingAnatomy;
  creatureClass?: UniversalCreatureClass;
  meshOptions?: ConformingMeshBuildOptions;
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
  normalBuffer?: ArrayBuffer;
  depthBuffer?: ArrayBuffer;
  elapsedMs: number;
  error?: string;
}

function addNonEmptyBuffer(view: ArrayBufferView | undefined | null, into: Set<Transferable>): void {
  if (view && view.byteLength > 0) {
    into.add(view.buffer);
  }
}

function collectMeshTransferables(mesh: ConformingSkinnedMesh | null, into: Set<Transferable>): void {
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

if (typeof self !== 'undefined' && typeof (self as unknown as { postMessage?: unknown }).postMessage === 'function') {
  self.onmessage = (evt: MessageEvent<RigWorkerRequest>) => {
    const req = evt.data;
    const t0 = performance.now();
    try {
      const rgba = new Uint8ClampedArray(req.rgbaBuffer);
      if (req.kind === 'build-full-pack' && req.anatomy) {
        const base = prepareRigPackBaseRGBA(rgba, req.width, req.height, req.anatomy);
        const creatureClass = resolveCreatureClassFromBaseRGBA(base, req.creatureClass);
        const skinnedMesh =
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
        const silhouetteMesh =
          skinnedMesh ?? buildSilhouetteConformingMeshRGBA(base.filledRgba, base.sw, base.sh);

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
          elapsedMs: performance.now() - t0,
        };
        (self as unknown as Worker).postMessage(resp, Array.from(xfer));
      } else if (req.kind === 'build-humanoid-mesh' && req.anatomy) {
        const mesh = buildConformingSkinnedMeshRGBA(rgba, req.width, req.height, req.anatomy, req.meshOptions);
        const xfer = new Set<Transferable>();
        collectMeshTransferables(mesh, xfer);
        const resp: RigWorkerResponse = {
          id: req.id,
          ok: true,
          mesh,
          elapsedMs: performance.now() - t0,
        };
        (self as unknown as Worker).postMessage(resp, Array.from(xfer));
      } else if (req.kind === 'build-creature-mesh' && req.anatomy && req.creatureClass) {
        const mesh = buildUniversalCreatureMeshRGBA(
          rgba,
          req.width,
          req.height,
          req.anatomy,
          req.creatureClass,
          req.meshOptions
        );
        const xfer = new Set<Transferable>();
        collectMeshTransferables(mesh, xfer);
        const resp: RigWorkerResponse = {
          id: req.id,
          ok: true,
          mesh,
          elapsedMs: performance.now() - t0,
        };
        (self as unknown as Worker).postMessage(resp, Array.from(xfer));
      } else if (req.kind === 'build-silhouette-mesh') {
        const mesh = buildSilhouetteConformingMeshRGBA(rgba, req.width, req.height);
        const xfer = new Set<Transferable>();
        collectMeshTransferables(mesh, xfer);
        const resp: RigWorkerResponse = {
          id: req.id,
          ok: true,
          mesh,
          elapsedMs: performance.now() - t0,
        };
        (self as unknown as Worker).postMessage(resp, Array.from(xfer));
      } else if (req.kind === 'compute-normals') {
        const { depthRgba, normalRgba } = computeDepthAndNormalRGBA(rgba, req.width, req.height);
        const depthBuf = depthRgba.buffer as ArrayBuffer;
        const normalBuf = normalRgba.buffer as ArrayBuffer;
        const resp: RigWorkerResponse = {
          id: req.id,
          ok: true,
          depthBuffer: depthBuf,
          normalBuffer: normalBuf,
          elapsedMs: performance.now() - t0,
        };
        (self as unknown as Worker).postMessage(resp, [depthBuf, normalBuf]);
      } else {
        const resp: RigWorkerResponse = {
          id: req.id,
          ok: false,
          elapsedMs: performance.now() - t0,
          error: 'Unknown rig worker request',
        };
        (self as unknown as Worker).postMessage(resp);
      }
    } catch (err) {
      const resp: RigWorkerResponse = {
        id: req.id,
        ok: false,
        elapsedMs: performance.now() - t0,
        error: err instanceof Error ? err.message : String(err),
      };
      (self as unknown as Worker).postMessage(resp);
    }
  };
}

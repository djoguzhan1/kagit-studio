"""
KÂĞIT 99% 3D Shape Synthesis, License Quarantine & Whole-Core/Overlay Assembly.

Decouples commercial-safe 3D synthesis wrappers from `modal_app.py`:
  - `assert_license_quarantine`: fail-closed EU/UK/KR commercial safety enforcement
  - `synthesize_triposg_draft`: TripoSG (MIT + DINOv2 Apache-2.0, use_rmbg=False, 12-step RF)
  - `synthesize_trellis2_shape`: TRELLIS.2 (MIT + Meta DINOv3, 512^3 shape_slat 10-step, cumesh QEM <= 24k tris)
  - `run_unirig_route_c_skeleton`: UniRig (MIT, bpy-stripped, temperature=0.0, 4.0s Reeb fallback)
  - `register_held_prop_k24` & `assemble_whole_core_and_overlays`: whole-core + overlay assembly
    producing `PartAware3DOutput` with >= 6.0 mm hems, closed caps, 8% collar embed, >= 3.2 mm clearance,
    and K=24 2D-IoU polarity+roll prop registration + palm raycast (>= 8.0 mm boot clearance).

All optional dependencies (`torch`, `PIL`, `trimesh`, `scipy`, `sam2`, `bpy`) are safely guarded.
"""

from __future__ import annotations

import concurrent.futures
from dataclasses import asdict, dataclass, field
import gc
import importlib.util
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

HAS_NUMPY = True

try:
    import torch  # type: ignore

    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

try:
    import sam2  # type: ignore

    HAS_SAM2 = True
except ImportError:
    sam2 = None
    HAS_SAM2 = False

try:
    import bpy  # type: ignore
    import bmesh  # type: ignore

    HAS_BPY = True
except ImportError:
    bpy = None
    bmesh = None
    HAS_BPY = False

try:
    import trimesh  # type: ignore

    HAS_TRIMESH = True
except ImportError:
    trimesh = None
    HAS_TRIMESH = False

try:
    import scipy  # type: ignore
    import scipy.ndimage  # type: ignore

    HAS_SCIPY = True
except ImportError:
    scipy = None
    HAS_SCIPY = False

try:
    from PIL import Image  # type: ignore

    HAS_PIL = True
except ImportError:
    Image = None
    HAS_PIL = False


# ============================================================================
# Commercial-Safe Constants & Legal Metadata
# ============================================================================

TRIPOSG_MODEL_ID = "VAST-AI/TripoSG"
TRIPOSG_DINOV2_ID = "facebook/dinov2-large"
TRIPOSG_DRAFT_STEPS = 12
TRIPOSG_USE_RMBG = False

TRELLIS2_MODEL_ID = "microsoft/TRELLIS.2-4B"
DINOV3_MODEL_ID = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DINOV3_LEGAL_NOTICE = "Built with DINOv3"
TRELLIS2_VOXEL_RES = 512
TRELLIS2_SHAPE_SLAT_STEPS = 10

UNIRIG_MODEL_ID = "VAST-AI/UniRig"
UNIRIG_TEMPERATURE = 0.0
UNIRIG_TIMEOUT_SEC = 4.0

MAX_QEM_TRIANGLES = 24_000
CANONICAL_CHAR_HEIGHT_M = 1.65
MIN_GARMENT_HEM_THICKNESS_M = 0.006   # >= 6.0 mm
MIN_GARMENT_CLEARANCE_M = 0.0032      # >= 3.2 mm
HAT_SOCKET_EMBED_M = 0.006            # [4.0, 8.0] mm
COLLAR_EMBED_FRACTION = 0.08          # top 8% collar
COLLAR_EMBED_DEPTH_M = 0.007          # [5.0, 10.0] mm
PROP_MIN_BOOT_CLEARANCE_M = 0.008     # >= 8.0 mm
PROP_MAX_Z_PUSH_M = 0.025             # <= 25 mm
PROP_ROLL_SEARCH_K = 24               # K = 24 roll angles

CORE_ATTACHED_PARTS = frozenset({
    "character_body",
    "head",
    "torso",
    "torso_core",
    "collar_neckwear",
    "arm_l",
    "arm_r",
    "sleeve_l",
    "sleeve_r",
    "forearm_l",
    "forearm_r",
    "hand_l",
    "hand_r",
    "leg_l",
    "leg_r",
    "foot_l",
    "foot_r",
    "boot_l",
    "boot_r",
})

OVERLAY_GARMENT_PREFIXES = ("coat_tail", "cape", "hair_lock", "garment_overlay", "skirt")
HEADGEAR_PREFIXES = ("hat", "horns", "hat_or_horns", "crown", "helmet")
HELD_PROP_PREFIXES = ("held_prop", "prop_", "cane", "staff", "wand", "sword")

BANNED_QUARANTINE_MODULES: tuple[str, ...] = (
    "nvdiffrast",
    "nvdiffrec",
    "hy3dgen",
    "hunyuan3d",
    "briarmbg",
    "era3d",
    "pymaxflow",
    "pygco",
    "pymeshlab",
    "smplx",
    "flashvdm",
    "unique3d",
    "make_it_animatable",
    "bmesh",
)


class LicenseQuarantineError(RuntimeError):
    """Raised fail-closed when any non-commercial, EU/UK/KR-banned, or GPL-violating module is detected."""


# ============================================================================
# Authoritative Dataclasses (`PartAware3DOutput` Contract)
# ============================================================================


@dataclass(frozen=True)
class PartLayer2D:
    part_id: str
    canonical_class: str
    parent_part_id: str | None
    rig_role: str
    z_layer_rank: int
    raw_mask: np.ndarray
    inpainted_rgba: np.ndarray
    bbox_norm_xywh: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    attach_bone_hint: str = "Root"
    depth_mean: float = 0.5
    is_occluded: bool = False
    occlusion_confidence: float = 1.0
    thin_feature_flag: bool = False
    cleft_clearance_mm: float = 3.2


@dataclass(frozen=True)
class PartAware3DInput:
    job_id: str
    route: str
    composite_fg_rgba: np.ndarray
    part_layers: list[PartLayer2D]
    cleft_enforcement_mm: dict[str, float] = field(default_factory=dict)
    hand_style: dict[str, str] = field(default_factory=dict)
    occlusion_ambiguity_score: float = 0.0
    guided_assist_applied: bool = False
    guided_views: dict[int, Any] | None = None


@dataclass
class PartAware3DOutput:
    """Authoritative 3D synthesis & whole-core/overlay assembly output consumed by remesh/rig/modal."""

    vertices: np.ndarray
    faces: np.ndarray
    face_part_ids: list[str]
    part_submeshes: dict[str, tuple[np.ndarray, np.ndarray]]
    is_multi_component_clean: bool
    job_id: str = "job_default"
    tier: str = "hero_3d"
    prim_assignments: dict[str, str] = field(default_factory=dict)
    multiview_paths: dict[int, str] = field(default_factory=dict)
    ncc_face_back: float = 0.0
    backbone_used: str = "numpy-fallback"
    legal_notices: list[str] = field(default_factory=list)
    secondary_chains_meta: list[dict[str, Any]] = field(default_factory=list)
    prop_registrations: dict[str, dict[str, Any]] = field(default_factory=dict)
    boundary_edges: int = 0
    non_manifold_edges: int = 0
    total_gpu_inference_ms: float = 0.0
    nc_audit_passed: bool = True
    telemetry: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "jobId": self.job_id,
            "tier": self.tier,
            "vertexCount": int(self.vertices.shape[0]) if self.vertices.ndim == 2 else 0,
            "faceCount": int(self.faces.shape[0]) if self.faces.ndim == 2 else 0,
            "partIds": sorted(self.part_submeshes.keys()),
            "primAssignments": dict(self.prim_assignments),
            "isMultiComponentClean": bool(self.is_multi_component_clean),
            "multiviewPaths": {int(k): str(v) for k, v in self.multiview_paths.items()},
            "nccFaceBack": round(float(self.ncc_face_back), 6),
            "backboneUsed": self.backbone_used,
            "legalNotices": list(self.legal_notices),
            "secondaryChainsMeta": list(self.secondary_chains_meta),
            "propRegistrations": dict(self.prop_registrations),
            "boundaryEdges": int(self.boundary_edges),
            "nonManifoldEdges": int(self.non_manifold_edges),
            "totalGpuInferenceMs": round(float(self.total_gpu_inference_ms), 3),
            "ncAuditPassed": bool(self.nc_audit_passed),
            "telemetry": dict(self.telemetry),
        }


# ============================================================================
# Commercial License Quarantine
# ============================================================================


def assert_license_quarantine(
    process_role: str | None = None,
    require_no_bpy: bool = False,
) -> dict[str, Any]:
    """
    Fail-closed EU / UK / South Korea commercial-safety quarantine check.
    Verifies banned NC/territory-restricted modules are absent and `bpy` is stripped
    in GPU inference processes.
    """
    present_banned: list[str] = []
    for mod in BANNED_QUARANTINE_MODULES:
        try:
            if importlib.util.find_spec(mod) is not None:
                present_banned.append(mod)
        except (ImportError, ValueError):
            pass
    if present_banned:
        raise LicenseQuarantineError(
            f"LICENSE_QUARANTINE_VIOLATION: disallowed modules present: {present_banned}"
        )

    eff_role = process_role or os.getenv("KAGIT_PROCESS_ROLE", "")
    bpy_present = False
    try:
        bpy_present = importlib.util.find_spec("bpy") is not None
    except (ImportError, ValueError):
        bpy_present = False

    if (require_no_bpy or eff_role == "gpu_inference") and bpy_present:
        raise LicenseQuarantineError(
            "GPL_ISOLATION_VIOLATION: bpy must be stripped from GPU inference workers."
        )

    if os.getenv("KAGIT_ALLOW_HUNYUAN", "0").strip() != "0":
        raise LicenseQuarantineError("LICENSE_QUARANTINE_VIOLATION: KAGIT_ALLOW_HUNYUAN must be '0'.")

    depth_id = os.getenv("KAGIT_DEPTH_MODEL_ID", "depth-anything-v2-small").strip().lower()
    if any(bad in depth_id for bad in ("vit-b", "vit-l", "vit-g", "vitb", "vitl", "vitg", "metric")):
        raise LicenseQuarantineError(
            f"LICENSE_QUARANTINE_VIOLATION: only Depth Anything V2 ViT-S (Apache-2.0) is permitted, got {depth_id!r}."
        )

    return {
        "passed": True,
        "bannedChecked": list(BANNED_QUARANTINE_MODULES),
        "bpyAbsent": not bpy_present,
        "depthModelId": depth_id,
    }


def _is_cuda_oom_error(exc: BaseException) -> bool:
    if HAS_TORCH and torch is not None:
        cuda_mod = getattr(torch, "cuda", None)
        oom_cls = getattr(cuda_mod, "OutOfMemoryError", None)
        if isinstance(oom_cls, type) and issubclass(oom_cls, BaseException) and isinstance(exc, oom_cls):
            return True
    msg = str(exc).lower()
    return ("out of memory" in msg and "cuda" in msg) or ("cuda out of memory" in msg)


def _cleanup_cuda_model(model: Any = None) -> None:
    if model is not None:
        try:
            if hasattr(model, "to"):
                model.to("cpu")
        except Exception:
            pass
        del model
    gc.collect()
    if HAS_TORCH and torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _run_with_stage_timeout(fn: Any, timeout_sec: float, stage_name: str) -> Any:
    if timeout_sec <= 0.0:
        raise TimeoutError(f"{stage_name} timeout ({timeout_sec}s) exhausted")
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        res = future.result(timeout=float(timeout_sec))
        executor.shutdown(wait=True)
        return res
    except concurrent.futures.TimeoutError as exc:
        future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        raise TimeoutError(f"{stage_name} inference exceeded {timeout_sec:.2f}s deadline") from exc
    except Exception:
        executor.shutdown(wait=False, cancel_futures=True)
        raise


# ============================================================================
# Pure-NumPy Geometry & Watertight Mesh Primitives
# ============================================================================


def _count_boundary_and_nonmanifold_edges(faces: np.ndarray) -> tuple[int, int]:
    """Counts undirected edges with face-incidence != 2 (boundary == 1, non-manifold > 2)."""
    if faces.size == 0:
        return 0, 0
    f = np.asarray(faces, dtype=np.int64)
    if f.ndim != 2 or f.shape[1] < 3:
        return 0, 0
    e0 = np.sort(f[:, [0, 1]], axis=1)
    e1 = np.sort(f[:, [1, 2]], axis=1)
    e2 = np.sort(f[:, [2, 0]], axis=1)
    edges = np.vstack([e0, e1, e2])
    _, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = int(np.sum(counts == 1))
    non_manifold = int(np.sum(counts > 2))
    return boundary, non_manifold


def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    acc = np.zeros_like(v, dtype=np.float64)
    if f.shape[0] > 0:
        v0 = v[f[:, 0]]
        v1 = v[f[:, 1]]
        v2 = v[f[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        np.add.at(acc, f[:, 0], fn)
        np.add.at(acc, f[:, 1], fn)
        np.add.at(acc, f[:, 2], fn)
    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, acc / np.maximum(norms, 1e-12), np.array([0.0, 0.0, 1.0]))
    return safe.astype(np.float32)


def _cap_open_boundary_loops(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Detects any directed boundary half-edges (appearing once) and caps each boundary
    loop via a centroid triangle fan so `boundary_edges == 0`.
    """
    v_list = np.asarray(vertices, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    if f_arr.shape[0] == 0 or v_list.shape[0] == 0:
        return v_list, f_arr

    directed: list[tuple[int, int]] = []
    undirected_counts: dict[tuple[int, int], int] = {}
    for tri in f_arr:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, w in ((a, b), (b, c), (c, a)):
            directed.append((u, w))
            key = (u, w) if u < w else (w, u)
            undirected_counts[key] = undirected_counts.get(key, 0) + 1

    boundary_dir = [
        (u, w)
        for (u, w) in directed
        if undirected_counts[(u, w) if u < w else (w, u)] == 1
    ]
    if not boundary_dir:
        return v_list, f_arr

    next_map: dict[int, list[int]] = {}
    for u, w in boundary_dir:
        # Cap orientation reverses boundary edge (w -> u)
        next_map.setdefault(w, []).append(u)

    visited: set[tuple[int, int]] = set()
    extra_verts: list[np.ndarray] = []
    extra_faces: list[list[int]] = []
    base_v = int(v_list.shape[0])

    for u, w in boundary_dir:
        if (w, u) in visited:
            continue
        loop: list[int] = [w]
        curr = w
        nxt = u
        guard = 0
        while guard < len(boundary_dir) + 2:
            guard += 1
            visited.add((curr, nxt))
            loop.append(nxt)
            candidates = next_map.get(nxt, [])
            chosen = None
            for cand in candidates:
                if (nxt, cand) not in visited:
                    chosen = cand
                    break
            if chosen is None:
                break
            curr, nxt = nxt, chosen
            if nxt == loop[0]:
                break

        if len(loop) >= 3:
            pts = v_list[np.asarray(loop[:-1] if loop[-1] == loop[0] else loop, dtype=np.int64)]
            center = np.mean(pts, axis=0).astype(np.float32)
            c_idx = base_v + len(extra_verts)
            extra_verts.append(center)
            ring = loop[:-1] if loop[-1] == loop[0] else loop
            for i in range(len(ring)):
                va = ring[i]
                vb = ring[(i + 1) % len(ring)]
                extra_faces.append([va, vb, c_idx])

    if extra_verts:
        v_out = np.vstack([v_list, np.asarray(extra_verts, dtype=np.float32)])
        f_out = np.vstack([f_arr, np.asarray(extra_faces, dtype=np.int32)])
        return v_out, f_out
    return v_list, f_arr


def _solidify_thin_shell(
    vertices: np.ndarray,
    faces: np.ndarray,
    min_thickness_m: float = MIN_GARMENT_HEM_THICKNESS_M,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Ensures every garment / overlay submesh has at least `min_thickness_m` (`>= 6.0 mm`)
    depth/radial wall thickness and closed caps (`boundary_edges == 0`).
    """
    v, f = _cap_open_boundary_loops(vertices, faces)
    if v.shape[0] < 4 or f.shape[0] < 4:
        return v, f

    spans = np.max(v, axis=0) - np.min(v, axis=0)
    min_span = float(np.min(spans))
    if min_span < min_thickness_m:
        axis = int(np.argmin(spans))
        center_val = float(np.mean(v[:, axis]))
        expand = 0.5 * (min_thickness_m - min_span) + 0.0005
        v = v.copy()
        v[:, axis] = np.where(v[:, axis] >= center_val, v[:, axis] + expand, v[:, axis] - expand)
    return v.astype(np.float32), f.astype(np.int32)


def _prune_non_manifold_faces_numpy(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fast deterministic cleanup that removes degenerate/duplicate triangles and greedily
    drops excess faces on any non-manifold edge (incidence > 2) in descending face-area
    order so `non_manifold_edges == 0` is strictly guaranteed.
    """
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    if f.ndim != 2 or f.shape[0] == 0 or f.shape[1] < 3:
        return v, f

    # 1. Remove degenerate triangles
    non_deg = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    f = f[non_deg]
    if f.shape[0] == 0:
        return v, f

    # 2. Remove duplicate triangles (ignoring winding order)
    sorted_f = np.sort(f, axis=1)
    _, uniq_idx = np.unique(sorted_f, axis=0, return_index=True)
    if len(uniq_idx) < f.shape[0]:
        f = f[np.sort(uniq_idx)]

    _, nm_edges = _count_boundary_and_nonmanifold_edges(f)
    if nm_edges == 0:
        return v, f

    # 3. Greedy largest-area-first manifold filter: guarantees every undirected edge has <= 2 faces
    v0 = v[f[:, 0]].astype(np.float64)
    v1 = v[f[:, 1]].astype(np.float64)
    v2 = v[f[:, 2]].astype(np.float64)
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    order = np.argsort(-areas)

    n_verts = max(1, int(v.shape[0]))
    edge_use: dict[int, int] = {}
    keep_indices: list[int] = []
    for idx in order:
        a, b, c = int(f[idx, 0]), int(f[idx, 1]), int(f[idx, 2])
        k0 = (a * n_verts + b) if a < b else (b * n_verts + a)
        k1 = (b * n_verts + c) if b < c else (c * n_verts + b)
        k2 = (c * n_verts + a) if c < a else (a * n_verts + c)
        if edge_use.get(k0, 0) < 2 and edge_use.get(k1, 0) < 2 and edge_use.get(k2, 0) < 2:
            edge_use[k0] = edge_use.get(k0, 0) + 1
            edge_use[k1] = edge_use.get(k1, 0) + 1
            edge_use[k2] = edge_use.get(k2, 0) + 1
            keep_indices.append(int(idx))

    if len(keep_indices) >= 4:
        keep_indices.sort()
        f = f[keep_indices]
    return v, f.astype(np.int32)


def _decimate_qem_or_cumesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    max_tris: int = MAX_QEM_TRIANGLES,
) -> tuple[np.ndarray, np.ndarray, str]:
    """
    Pre-decimates raw 3D geometry to `<= max_tris` (`24,000` tris) using GPU `cumesh`
    QEM when present, `trimesh` QEM when available, or a pure-NumPy watertight grid collapse.
    """
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    if f.shape[0] <= max_tris:
        return v, f, "passthrough-under-24k"

    # 1. Optional CUDA cumesh QEM
    if HAS_TORCH and torch is not None and torch.cuda.is_available():
        try:
            import cumesh  # type: ignore

            if hasattr(cumesh, "simplify_mesh"):
                dv, df = cumesh.simplify_mesh(v, f, target_faces=int(max_tris))
                dv, df = _prune_non_manifold_faces_numpy(
                    np.asarray(dv, dtype=np.float32),
                    np.asarray(df, dtype=np.int32),
                )
                return dv, df, "cumesh-qem-cuda"
            if hasattr(cumesh, "CuMesh"):
                cm = cumesh.CuMesh()
                cm.init(
                    torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).cuda(),
                    torch.from_numpy(np.ascontiguousarray(f, dtype=np.int32)).cuda(),
                )

                def _cm_repair_pass() -> None:
                    for repair_method in (
                        "remove_duplicate_faces",
                        "remove_degenerate_faces",
                        "repair_non_manifold_edges",
                        "unify_face_orientations",
                    ):
                        fn = getattr(cm, repair_method, None)
                        if callable(fn):
                            try:
                                fn()
                            except Exception:
                                pass

                _cm_repair_pass()
                target_cm_faces = max(4000, int(round(int(max_tris) * 0.78)))
                cm.simplify(target_cm_faces)
                _cm_repair_pass()
                if hasattr(cm, "fill_holes") and callable(cm.fill_holes):
                    try:
                        cm.fill_holes(max_hole_perimeter=0.08)
                    except TypeError:
                        try:
                            cm.fill_holes()
                        except Exception:
                            pass
                    except Exception:
                        pass
                _cm_repair_pass()
                dv_t, df_t = cm.read()
                if int(df_t.shape[0]) > int(max_tris):
                    cm.simplify(max(4000, int(round(int(max_tris) * 0.65))))
                    _cm_repair_pass()
                    dv_t, df_t = cm.read()
                dv = dv_t.detach().cpu().numpy().astype(np.float32)
                df = df_t.detach().cpu().numpy().astype(np.int32)
                del cm, dv_t, df_t
                if df.shape[0] >= 4:
                    if HAS_TRIMESH and trimesh is not None:
                        try:
                            tm = trimesh.Trimesh(vertices=dv, faces=df, process=True)
                            comps = tm.split(only_watertight=False)
                            if len(comps) > 1:
                                comps_sorted = sorted(comps, key=lambda c: len(c.faces), reverse=True)
                                max_f = len(comps_sorted[0].faces)
                                min_keep = max(50, int(0.02 * max_f))
                                kept = [c for c in comps_sorted if len(c.faces) >= min_keep]
                                if not kept:
                                    kept = [comps_sorted[0]]
                                tm = trimesh.util.concatenate(kept)
                            trimesh.repair.fill_holes(tm)
                            dv = np.asarray(tm.vertices, dtype=np.float32)
                            df = np.asarray(tm.faces, dtype=np.int32)
                        except Exception:
                            pass
                    dv, df = _prune_non_manifold_faces_numpy(dv, df)
                    b_edges, _ = _count_boundary_and_nonmanifold_edges(df)
                    if 0 < b_edges <= 4096:
                        dv, df = _cap_open_boundary_loops(dv, df)
                        dv, df = _prune_non_manifold_faces_numpy(dv, df)
                    return dv, df, "cumesh-qem-cuda"
        except Exception:
            pass

    # 2. Optional trimesh quadratic decimation
    if HAS_TRIMESH and trimesh is not None:
        try:
            tm = trimesh.Trimesh(vertices=v, faces=f, process=False)
            if hasattr(tm, "simplify_quadric_decimation"):
                simp = tm.simplify_quadric_decimation(face_count=int(max_tris))
                if len(simp.faces) >= 4:
                    sv, sf = _cap_open_boundary_loops(
                        np.asarray(simp.vertices, dtype=np.float32),
                        np.asarray(simp.faces, dtype=np.int32),
                    )
                    return sv, sf, "trimesh-qem"
        except Exception:
            pass

    # 3. Pure-NumPy quantized vertex-clustering fallback (guaranteed <= max_tris)
    ratio = math.sqrt(max_tris / max(1, f.shape[0]))
    bins = max(12, int(round(64 * ratio)))
    vmin = np.min(v, axis=0)
    vmax = np.max(v, axis=0)
    span = np.maximum(vmax - vmin, 1e-6)
    quant = np.rint(((v - vmin) / span) * bins).astype(np.int64)
    _, inverse = np.unique(quant, axis=0, return_inverse=True)
    n_new = int(inverse.max()) + 1
    new_v = np.zeros((n_new, 3), dtype=np.float64)
    counts = np.zeros((n_new, 1), dtype=np.float64)
    np.add.at(new_v, inverse, v.astype(np.float64))
    np.add.at(counts, inverse, 1.0)
    new_v = (new_v / np.maximum(counts, 1.0)).astype(np.float32)

    remapped = inverse[f]
    non_deg = (
        (remapped[:, 0] != remapped[:, 1])
        & (remapped[:, 1] != remapped[:, 2])
        & (remapped[:, 2] != remapped[:, 0])
    )
    new_f = remapped[non_deg].astype(np.int32)
    if new_f.shape[0] > max_tris:
        new_f = new_f[:max_tris]
    return new_v, new_f, "numpy-cluster-decimate"


def _extract_mask_from_image_input(image: Any, fallback_size: tuple[int, int] = (128, 160)) -> np.ndarray:
    """Extracts a 2D bool foreground mask from RGBA ndarray, 2D mask, PIL Image, or None."""
    if image is None:
        h, w = fallback_size
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = w * 0.5
        m = ((xx - cx) / (0.14 * w)) ** 2 + ((yy - 0.16 * h) / (0.11 * h)) ** 2 <= 1.0
        m |= (np.abs(xx - cx) <= 0.16 * w) & (yy >= 0.25 * h) & (yy <= 0.62 * h)
        m |= (np.abs(xx - cx) <= 0.10 * w) & (yy >= 0.60 * h) & (yy <= 0.92 * h)
        return m

    if HAS_PIL and Image is not None and isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGBA"), dtype=np.uint8)
        return arr[:, :, 3] > 16

    arr = np.asarray(image)
    if arr.ndim == 2:
        return arr > (16 if arr.max() > 1 else 0)
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            return arr[:, :, 3] > 16
        if arr.shape[2] == 3:
            return np.any(arr < 248, axis=2)
        return arr[:, :, 0] > 0
    raise ValueError(f"Unsupported image/mask shape: {arr.shape}")


def _pure_numpy_edt(fg: np.ndarray) -> np.ndarray:
    h, w = fg.shape
    if not np.any(fg):
        return np.zeros((h, w), dtype=np.float32)
    inf_val = float(h + w)
    g = np.where(fg, inf_val, 0.0).astype(np.float32)
    for y in range(1, h):
        g[y, :] = np.minimum(g[y, :], g[y - 1, :] + 1.0)
    for y in range(h - 2, -1, -1):
        g[y, :] = np.minimum(g[y, :], g[y + 1, :] + 1.0)
    g2 = g * g
    d2 = g2.copy()
    max_dx = min(w - 1, max(4, int(math.ceil(float(np.max(g[g < inf_val]))))) if np.any(g < inf_val) else w - 1)
    for dx in range(1, max_dx + 1):
        dx2 = float(dx * dx)
        d2[:, dx:] = np.minimum(d2[:, dx:], g2[:, :-dx] + dx2)
        d2[:, :-dx] = np.minimum(d2[:, :-dx], g2[:, dx:] + dx2)
    dist = np.sqrt(np.maximum(0.0, d2)).astype(np.float32)
    dist[~fg] = 0.0
    return dist


def _remove_2d_checkerboard_pinches(grid: np.ndarray) -> np.ndarray:
    """Resolves 2x2 diagonal checkerboard configurations so the 3D extruded slab is strictly manifold."""
    g = grid.copy()
    ny, nx = g.shape
    for y in range(ny - 1):
        for x in range(nx - 1):
            a, b = bool(g[y, x]), bool(g[y, x + 1])
            c, d = bool(g[y + 1, x]), bool(g[y + 1, x + 1])
            if a and d and not b and not c:
                g[y, x + 1] = True
            elif b and c and not a and not d:
                g[y, x] = True
    return g


def _synthesize_watertight_mesh_from_silhouette(
    front_mask: np.ndarray,
    *,
    grid_h: int = 44,
    grid_w: int = 32,
    height_m: float = CANONICAL_CHAR_HEIGHT_M,
    z_scale: float = 0.22,
    min_thickness_m: float = 0.012,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Synthesizes a 100% watertight, manifold (`boundary_edges == 0`, `non_manifold_edges == 0`)
    metric Y-up `[0..height_m]` triangle mesh extruded from the 2D silhouette mask & SDF profile.
    """
    fg = np.asarray(front_mask, dtype=bool)
    h, w = fg.shape
    ys, xs = np.nonzero(fg)
    if ys.size == 0:
        # Minimal fallback watertight box
        box_v = np.array(
            [
                [-0.2, 0.0, -0.1], [0.2, 0.0, -0.1], [0.2, height_m, -0.1], [-0.2, height_m, -0.1],
                [-0.2, 0.0, 0.1], [0.2, 0.0, 0.1], [0.2, height_m, 0.1], [-0.2, height_m, 0.1],
            ],
            dtype=np.float32,
        )
        box_f = np.array(
            [
                [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
            ],
            dtype=np.int32,
        )
        return box_v, box_f

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    fg_crop = fg[y0 : y1 + 1, x0 : x1 + 1]
    ch, cw = fg_crop.shape
    aspect = cw / max(1.0, float(ch))

    ny = max(12, int(grid_h))
    nx = max(10, min(grid_w, int(round(ny * aspect))))
    ry = np.rint(np.linspace(0, ch - 1, ny)).astype(np.int32)
    rx = np.rint(np.linspace(0, cw - 1, nx)).astype(np.int32)
    occ = _remove_2d_checkerboard_pinches(fg_crop[ry[:, None], rx[None, :]])
    if not np.any(occ):
        occ[ny // 2, nx // 2] = True

    edt = _pure_numpy_edt(occ)
    max_edt = max(1.0, float(np.max(edt)))
    z_cell = np.where(
        occ,
        np.maximum(0.5 * min_thickness_m, (edt / max_edt) * z_scale * height_m),
        0.0,
    ).astype(np.float32)

    # Corner vertex Z-half thickness (average of adjacent occupied cells)
    z_corner = np.zeros((ny + 1, nx + 1), dtype=np.float32)
    for cy in range(ny + 1):
        for cx_i in range(nx + 1):
            vals: list[float] = []
            for dy in (-1, 0):
                for dx in (-1, 0):
                    iy, ix = cy + dy, cx_i + dx
                    if 0 <= iy < ny and 0 <= ix < nx and occ[iy, ix]:
                        vals.append(float(z_cell[iy, ix]))
            if vals:
                z_corner[cy, cx_i] = max(0.5 * min_thickness_m, sum(vals) / len(vals))

    width_m = height_m * aspect
    xs_m = np.linspace(-0.5 * width_m, 0.5 * width_m, nx + 1, dtype=np.float32)
    # Image top (cy=0) -> +height_m, bottom (cy=ny) -> 0.0
    ys_m = np.linspace(height_m, 0.0, ny + 1, dtype=np.float32)

    vert_map: dict[tuple[int, int, int], int] = {}
    verts: list[list[float]] = []

    def get_v(cy: int, cx_i: int, side: int) -> int:
        key = (cy, cx_i, side)
        idx = vert_map.get(key)
        if idx is not None:
            return idx
        zc = float(z_corner[cy, cx_i])
        idx = len(verts)
        verts.append([float(xs_m[cx_i]), float(ys_m[cy]), zc if side > 0 else -zc])
        vert_map[key] = idx
        return idx

    tris: list[list[int]] = []

    def add_quad(a: int, b: int, c: int, d: int) -> None:
        tris.append([a, b, c])
        tris.append([a, c, d])

    for iy in range(ny):
        for ix in range(nx):
            if not occ[iy, ix]:
                continue
            # Front (+Z, outward normal +Z): (iy,ix) top-left -> (iy+1,ix) bot-left -> (iy+1,ix+1) -> (iy,ix+1)
            f00 = get_v(iy, ix, 1)
            f10 = get_v(iy + 1, ix, 1)
            f11 = get_v(iy + 1, ix + 1, 1)
            f01 = get_v(iy, ix + 1, 1)
            add_quad(f00, f10, f11, f01)

            # Back (-Z, outward normal -Z)
            b00 = get_v(iy, ix, -1)
            b10 = get_v(iy + 1, ix, -1)
            b11 = get_v(iy + 1, ix + 1, -1)
            b01 = get_v(iy, ix + 1, -1)
            add_quad(b00, b01, b11, b10)

            # Side boundary walls
            if iy == 0 or not occ[iy - 1, ix]:  # top edge (+Y)
                add_quad(f00, f01, b01, b00)
            if iy == ny - 1 or not occ[iy + 1, ix]:  # bottom edge (-Y)
                add_quad(f11, f10, b10, b11)
            if ix == 0 or not occ[iy, ix - 1]:  # left edge (-X)
                add_quad(f10, f00, b00, b10)
            if ix == nx - 1 or not occ[iy, ix + 1]:  # right edge (+X)
                add_quad(f01, f11, b11, b01)

    return np.asarray(verts, dtype=np.float32), np.asarray(tris, dtype=np.int32)


def _normalize_metric_y_up(vertices: np.ndarray, height_m: float = CANONICAL_CHAR_HEIGHT_M) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float64).copy()
    if v.shape[0] == 0:
        return v.astype(np.float32)
    y_min = float(v[:, 1].min())
    y_max = float(v[:, 1].max())
    scale = height_m / max(1e-4, y_max - y_min)
    v[:, 1] = (v[:, 1] - y_min) * scale
    v[:, 0] = (v[:, 0] - float(v[:, 0].mean())) * scale
    v[:, 2] = (v[:, 2] - float(v[:, 2].mean())) * scale
    return v.astype(np.float32)


def _compute_2d_front_iou(vertices: np.ndarray, faces: np.ndarray, front_mask: np.ndarray) -> float:
    """Computes orthographic 0° silhouette IoU of the 3D mesh against `front_mask`."""
    fg = np.asarray(front_mask, dtype=bool)
    ys, xs = np.nonzero(fg)
    if ys.size == 0 or vertices.shape[0] == 0:
        return 0.0
    v = np.asarray(vertices, dtype=np.float32)
    vx_min, vx_max = float(v[:, 0].min()), float(v[:, 0].max())
    vy_min, vy_max = float(v[:, 1].min()), float(v[:, 1].max())
    if vx_max - vx_min < 1e-6 or vy_max - vy_min < 1e-6:
        return 0.0

    h, w = fg.shape
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    fg_crop = fg[y0 : y1 + 1, x0 : x1 + 1]
    gh, gw = 48, 48
    ry = np.rint(np.linspace(0, fg_crop.shape[0] - 1, gh)).astype(np.int32)
    rx = np.rint(np.linspace(0, fg_crop.shape[1] - 1, gw)).astype(np.int32)
    ref_grid = fg_crop[ry[:, None], rx[None, :]]

    proj_grid = np.zeros((gh, gw), dtype=bool)
    if faces.shape[0] > 0:
        # Sample triangle centroids + vertices for crisp raster IoU
        tris = v[faces]
        pts = np.vstack([v, np.mean(tris, axis=1)])
    else:
        pts = v
    px = np.clip(np.rint(((pts[:, 0] - vx_min) / (vx_max - vx_min)) * (gw - 1)).astype(np.int32), 0, gw - 1)
    py = np.clip(np.rint((1.0 - (pts[:, 1] - vy_min) / (vy_max - vy_min)) * (gh - 1)).astype(np.int32), 0, gh - 1)
    proj_grid[py, px] = True

    inter = int(np.count_nonzero(ref_grid & proj_grid))
    union = int(np.count_nonzero(ref_grid | proj_grid))
    return round(inter / max(1, union), 4)


# ============================================================================
# 1. TripoSG (`MIT` + `DINOv2` Apache-2.0, `use_rmbg=False`, 12-step RF)
# ============================================================================


def synthesize_triposg_draft(
    front_rgba: Any = None,
    *,
    steps: int = TRIPOSG_DRAFT_STEPS,
    use_rmbg: bool = TRIPOSG_USE_RMBG,
    seed: int = 42,
    max_tris: int = MAX_QEM_TRIANGLES,
    use_gpu: bool = True,
    timeout_sec: float | None = None,
    multiview_resolver: Any = None,
) -> dict[str, Any]:
    """
    Commercial-safe `TripoSG` (`MIT` + `DINOv2` Apache-2.0) draft 3D synthesis:
      - Strictly enforces `use_rmbg=False` (SAM-2.1 mask input only)
      - 12-step Rectified Flow (`steps=12`)
      - Pre-decimates to `<= 24k` tris via `cumesh` QEM / fallback
      - Pure-NumPy/trimesh watertight CPU fallback when CUDA/weights are absent
    """
    if use_rmbg:
        raise LicenseQuarantineError(
            "LICENSE_QUARANTINE_VIOLATION: TripoSG must run with use_rmbg=False (SAM-2.1 mask only)."
        )
    assert_license_quarantine(process_role="gpu_inference" if use_gpu else None)
    t0 = time.perf_counter()

    front_mask = _extract_mask_from_image_input(front_rgba)
    eff_steps = max(1, int(steps))
    weights_dir = Path(os.getenv("KAGIT_MODEL_WEIGHTS_DIR", "/weights")) / "TripoSG"
    allow_cpu_fallback = os.getenv("KAGIT_ALLOW_CPU_FALLBACK", "1").strip() != "0"

    raw_v: np.ndarray | None = None
    raw_f: np.ndarray | None = None
    backend = "numpy-triposg-fallback"

    if (
        use_gpu
        and HAS_TORCH
        and torch is not None
        and torch.cuda.is_available()
        and HAS_PIL
        and Image is not None
        and weights_dir.is_dir()
        and any(weights_dir.iterdir())
    ):
        stage_timeout = float(timeout_sec) if timeout_sec is not None else float(os.getenv("KAGIT_TRIPOSG_TIMEOUT_SEC", "45.0"))
        pipe: Any = None
        try:
            import inspect
            import sys
            import types
            if importlib.util.find_spec("diso") is None and "diso" not in sys.modules:
                from skimage import measure as _sk_measure  # type: ignore

                class _DiffDMCShim:
                    def __init__(self, dtype: Any = None) -> None:
                        self.dtype = dtype

                    def to(self, *_args: Any, **_kwargs: Any) -> "_DiffDMCShim":
                        return self

                    def __call__(self, sdf: Any, deform: Any = None, return_quads: bool = False, normalize: bool = False) -> tuple[Any, Any]:
                        arr = sdf.detach().cpu().numpy()
                        verts, faces_mc, _, _ = _sk_measure.marching_cubes(arr, level=0.0)
                        return torch.from_numpy(verts.copy()), torch.from_numpy(faces_mc[:, ::-1].copy())

                _diso_mod = types.ModuleType("diso")
                _diso_mod.DiffDMC = _DiffDMCShim  # type: ignore[attr-defined]
                sys.modules["diso"] = _diso_mod
            from triposg.pipelines.pipeline_triposg import TripoSGPipeline  # type: ignore

            dtype = torch.float16
            pipe = TripoSGPipeline.from_pretrained(str(weights_dir), torch_dtype=dtype).to("cuda")
            rgba_arr = np.asarray(front_rgba, dtype=np.uint8)
            pil_rgba = Image.fromarray(rgba_arr, mode="RGBA")
            pil_img = Image.alpha_composite(
                Image.new("RGBA", pil_rgba.size, (255, 255, 255, 255)),
                pil_rgba,
            ).convert("RGB")
            gen = torch.Generator(device="cuda").manual_seed(int(seed))
            pipe_params = inspect.signature(pipe.__call__).parameters
            tsg_kwargs: dict[str, Any] = {
                "image": pil_img,
                "num_inference_steps": eff_steps,
                "generator": gen,
            }
            if "use_rmbg" in pipe_params:
                tsg_kwargs["use_rmbg"] = False

            def _run_triposg() -> Any:
                with torch.inference_mode():
                    if hasattr(torch, "autocast"):
                        with torch.autocast("cuda", dtype=dtype):
                            return pipe(**tsg_kwargs)
                    return pipe(**tsg_kwargs)

            out = _run_with_stage_timeout(_run_triposg, stage_timeout, "TripoSG")
            if hasattr(out, "samples") and out.samples:
                s0 = out.samples[0]
                raw_v = np.asarray(s0[0], dtype=np.float32)
                raw_f = np.asarray(s0[1], dtype=np.int32)
            else:
                mesh_out = out.meshes[0] if hasattr(out, "meshes") else out[0]
                raw_v = np.asarray(mesh_out.vertices, dtype=np.float32)
                raw_f = np.asarray(mesh_out.faces, dtype=np.int32)
            backend = "triposg-mit-no-rmbg"
        except Exception as exc:
            import traceback as _tb
            _frames = _tb.extract_tb(exc.__traceback__)
            _loc = f"{_frames[-1].filename}:{_frames[-1].lineno}" if _frames else "unknown:0"
            print(f"[KAGIT-TRIPOSG-ERR] {exc!r} @ {_loc}", flush=True)
            print(_tb.format_exc(), flush=True)
            if _is_cuda_oom_error(exc):
                if not allow_cpu_fallback:
                    raise
                raw_v = None
                raw_f = None
            elif not allow_cpu_fallback:
                raise
            else:
                raw_v = None
                raw_f = None
        finally:
            _cleanup_cuda_model(pipe)
    elif use_gpu and not allow_cpu_fallback:
        raise RuntimeError(
            f"TripoSG GPU inference required (KAGIT_ALLOW_CPU_FALLBACK=0), but CUDA or weights at '{weights_dir}' are unavailable."
        )

    if raw_v is None or raw_f is None:
        if use_gpu and not allow_cpu_fallback:
            raise RuntimeError("TripoSG GPU inference produced no mesh and KAGIT_ALLOW_CPU_FALLBACK=0.")
        raw_v, raw_f = _synthesize_watertight_mesh_from_silhouette(front_mask, grid_h=38, grid_w=28)

    if not np.all(np.isfinite(raw_v)):
        raw_v = np.nan_to_num(raw_v, nan=0.0, posinf=0.0, neginf=0.0)

    norm_v = _normalize_metric_y_up(raw_v, CANONICAL_CHAR_HEIGHT_M)
    norm_v = _apply_multiview_silhouette_depth_lock(norm_v, views_dict)
    t_dec = time.perf_counter()
    dec_v, dec_f, dec_backend = _decimate_qem_or_cumesh(norm_v, raw_f, max_tris=int(max_tris))
    dec_v, dec_f = _cap_open_boundary_loops(dec_v, dec_f)
    b_edges, nm_edges = _count_boundary_and_nonmanifold_edges(dec_f)
    print(
        f"[KAGIT-TRELLIS2-TIMING] decimate={time.perf_counter() - t_dec:.2f}s "
        f"backend={dec_backend} raw_f={len(raw_f)} dec_f={len(dec_f)} b_edges={b_edges} nm_edges={nm_edges}",
        flush=True,
    )
    normals = _compute_vertex_normals(dec_v, dec_f)
    iou_2d = _compute_2d_front_iou(dec_v, dec_f, front_mask)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    extents_m = np.ptp(dec_v, axis=0) if dec_v.shape[0] > 0 else np.zeros(3, dtype=np.float32)
    bounds_mm = {
        "x": round(float(extents_m[0] * 1000.0), 2),
        "y": round(float(extents_m[1] * 1000.0), 2),
        "z": round(float(extents_m[2] * 1000.0), 2),
    }
    if not allow_cpu_fallback and bounds_mm["z"] < 220.0:
        raise RuntimeError(
            f"TRELLIS.2-4B volumetric depth collapsed: boundsMm.z={bounds_mm['z']:.1f} < 220.0"
        )
    return {
        "vertices": dec_v,
        "faces": dec_f,
        "boundsMm": bounds_mm,
        "normals": normals,
        "vertexCount": int(dec_v.shape[0]),
        "faceCount": int(dec_f.shape[0]),
        "boundaryEdges": b_edges,
        "nonManifoldEdges": nm_edges,
        "frontIou2d": iou_2d,
        "useRmbg": False,
        "steps": eff_steps,
        "seed": int(seed),
        "backbone": backend,
        "decimator": dec_backend,
        "modelId": TRIPOSG_MODEL_ID,
        "encoderId": TRIPOSG_DINOV2_ID,
        "license": "MIT + DINOv2 (Apache-2.0)",
        "inferenceMs": elapsed_ms,
        "ncAuditPassed": True,
    }


# ============================================================================
# 2. TRELLIS.2 (`MIT` + Meta `DINOv3`, `512³` `shape_slat`-only `10`-step + QEM)
# ============================================================================


def _apply_multiview_silhouette_depth_lock(
    verts: np.ndarray,
    views_dict: dict[int, Any],
    *,
    num_slices: int = 48,
) -> np.ndarray:
    """
    Lock/carve/inflate the normalized Y-up mesh's Z-depth envelope to match the
    actual 2D silhouette depth-to-height profile from MV-Adapter's 90° and 270°
    turnaround views (with 0°/180° height normalization).
    """
    if verts is None or verts.ndim != 2 or verts.shape[0] < 8 or not views_dict:
        return verts

    side_masks: list[np.ndarray] = []
    for ang in (90, 270):
        if ang in views_dict and views_dict[ang] is not None:
            try:
                m = _extract_mask_from_image_input(views_dict[ang])
                if m is not None and np.any(m):
                    side_masks.append(m)
            except Exception:
                pass
    if not side_masks:
        return verts

    y_vals = verts[:, 1]
    y_min = float(y_vals.min())
    y_max = float(y_vals.max())
    y_span = y_max - y_min
    if y_span < 1e-5:
        return verts

    # Build target depth-to-height ratio per vertical slice t in [0, 1] (0=bottom, 1=top)
    target_ratios = np.zeros(num_slices, dtype=np.float32)
    valid_counts = np.zeros(num_slices, dtype=np.float32)
    for m in side_masks:
        ys, _xs = np.nonzero(m)
        r_min, r_max = int(ys.min()), int(ys.max())
        fg_h = max(1.0, float(r_max - r_min + 1))
        for s in range(num_slices):
            # t=0 is bottom (r_max), t=1 is top (r_min)
            t0 = s / float(num_slices)
            t1 = (s + 1) / float(num_slices)
            row_hi = int(round(r_max - t0 * (r_max - r_min)))
            row_lo = int(round(r_max - t1 * (r_max - r_min)))
            row_lo = max(r_min, min(row_hi, row_lo))
            band = m[row_lo : row_hi + 1, :]
            if np.any(band):
                _by, bx = np.nonzero(band)
                w_px = float(bx.max() - bx.min() + 1)
                target_ratios[s] += w_px / fg_h
                valid_counts[s] += 1.0

    has_valid = valid_counts > 0
    if not np.any(has_valid):
        return verts
    target_ratios[has_valid] /= valid_counts[has_valid]
    # Interpolate any empty slices
    idx_all = np.arange(num_slices, dtype=np.float32)
    target_ratios = np.interp(idx_all, idx_all[has_valid], target_ratios[has_valid]).astype(np.float32)
    # Smooth target_ratios with a 5-tap box/gaussian-like kernel to prevent sharp kinks
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
    target_ratios = np.convolve(np.pad(target_ratios, 2, mode="edge"), kernel, mode="valid")

    # Measure current mesh Z-span per slice and compute per-slice scale factor
    t_norm = np.clip((y_vals - y_min) / y_span, 0.0, 0.999999)
    slice_idx = np.clip((t_norm * num_slices).astype(np.int32), 0, num_slices - 1)

    z_scales = np.ones(num_slices, dtype=np.float32)
    z_mids = np.zeros(num_slices, dtype=np.float32)
    slice_has_verts = np.zeros(num_slices, dtype=bool)
    for s in range(num_slices):
        mask_s = slice_idx == s
        if np.count_nonzero(mask_s) >= 2:
            zs = verts[mask_s, 2]
            cur_span = float(zs.max() - zs.min())
            z_mids[s] = 0.5 * float(zs.max() + zs.min())
            if cur_span > 1e-4:
                target_span = float(target_ratios[s]) * y_span
                z_scales[s] = float(np.clip(target_span / cur_span, 0.65, 3.5))
                slice_has_verts[s] = True

    if not np.any(slice_has_verts):
        return verts
    z_scales = np.interp(idx_all, idx_all[slice_has_verts], z_scales[slice_has_verts]).astype(np.float32)
    z_scales = np.convolve(np.pad(z_scales, 2, mode="edge"), kernel, mode="valid")
    z_mids = np.interp(idx_all, idx_all[slice_has_verts], z_mids[slice_has_verts]).astype(np.float32)

    out_v = verts.copy()
    v_scale = z_scales[slice_idx]
    v_mid = z_mids[slice_idx]
    out_v[:, 2] = v_mid + (out_v[:, 2] - v_mid) * v_scale
    return out_v


def synthesize_trellis2_shape(
    multiview_images: dict[int, Any] | list[Any] | Any = None,
    *,
    resolution: int = TRELLIS2_VOXEL_RES,
    steps: int = TRELLIS2_SHAPE_SLAT_STEPS,
    seed: int = 42,
    max_tris: int = MAX_QEM_TRIANGLES,
    use_gpu: bool = True,
    timeout_sec: float | None = None,
    multiview_resolver: Any = None,
) -> dict[str, Any]:
    """
    Commercial-safe `TRELLIS.2` (`MIT` + Meta `DINOv3` `facebook/dinov3-vitl16-pretrain-lvd1689m`)
    `512³` `shape_slat`-only `10`-step 3D shape synthesis:
      - Strips `nvdiffrast`, `nvdiffrec`, and `tex_slat`
      - Emits mandatory `"Built with DINOv3"` legal notice metadata
      - Runs `cumesh` QEM pre-decimate (`<= 24k` tris)
      - Pure-NumPy/trimesh watertight CPU fallback when CUDA/weights are absent
    """
    assert_license_quarantine(process_role="gpu_inference" if use_gpu else None)
    t0 = time.perf_counter()

    views_dict: dict[int, Any] = {}
    if isinstance(multiview_images, dict):
        views_dict = {int(k): v for k, v in multiview_images.items()}
    elif isinstance(multiview_images, (list, tuple)):
        for ang, img in zip((0, 90, 180, 270), multiview_images):
            views_dict[ang] = img
    elif multiview_images is not None:
        views_dict[0] = multiview_images

    front_mask = _extract_mask_from_image_input(views_dict.get(0))
    side_mask = _extract_mask_from_image_input(views_dict[90]) if 90 in views_dict else None
    eff_steps = max(1, int(steps))
    eff_res = int(resolution)

    weights_root = Path(os.getenv("KAGIT_MODEL_WEIGHTS_DIR", "/weights"))
    trellis_dir = weights_root / "TRELLIS.2-4B"
    dinov3_dir = weights_root / "dinov3-vitl16-pretrain-lvd1689m"
    allow_cpu_fallback = os.getenv("KAGIT_ALLOW_CPU_FALLBACK", "1").strip() != "0"

    raw_v: np.ndarray | None = None
    raw_f: np.ndarray | None = None
    backend = "numpy-trellis2-fallback"

    if (
        use_gpu
        and HAS_TORCH
        and torch is not None
        and torch.cuda.is_available()
        and HAS_PIL
        and Image is not None
        and trellis_dir.is_dir()
        and any(trellis_dir.iterdir())
        and dinov3_dir.is_dir()
        and any(dinov3_dir.iterdir())
    ):
        stage_timeout = float(timeout_sec) if timeout_sec is not None else float(os.getenv("KAGIT_TRELLIS2_TIMEOUT_SEC", "90.0"))
        pipe: Any = None
        try:
            import json as _json
            t_stage = time.perf_counter()
            os.environ.setdefault("ATTN_BACKEND", "sdpa")
            os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")
            if weights_root.is_dir():
                for _env_k, _sub in (
                    ("TRITON_CACHE_DIR", "triton_cache"),
                    ("TORCHINDUCTOR_CACHE_DIR", "inductor_cache"),
                    ("FLEXGEMM_AUTOTUNE_CACHE_DIR", "flexgemm_cache"),
                ):
                    _cdir = weights_root / _sub
                    os.environ.setdefault(_env_k, str(_cdir))
                    try:
                        _cdir.mkdir(parents=True, exist_ok=True)
                    except OSError:
                        pass
            from trellis2 import models as _t2_models  # type: ignore
            from trellis2.pipelines import Trellis2ImageTo3DPipeline, samplers as _t2_samplers  # type: ignore
            from trellis2.modules import image_feature_extractor as _t2_ife  # type: ignore
            print(f"[KAGIT-TRELLIS2-TIMING] imports={time.perf_counter() - t_stage:.2f}s", flush=True)

            os.environ.setdefault("HF_HOME", str(weights_root / "hf_cache"))
            cfg_path = trellis_dir / "pipeline.json"
            if not cfg_path.is_file():
                raise FileNotFoundError(f"TRELLIS.2 pipeline.json missing at '{cfg_path}'")
            with cfg_path.open("r", encoding="utf-8") as _f:
                t2_args = _json.load(_f)["args"]

            t_load = time.perf_counter()
            shape_only_keys = (
                "sparse_structure_decoder",
                "sparse_structure_flow_model",
                "shape_slat_decoder",
                "shape_slat_flow_model_512",
            )
            # Pre-warm weight files into OS page cache in parallel (pure I/O, avoids PyTorch meta-device thread race)
            _prefetch_paths: list[Path] = []
            for _mk in shape_only_keys:
                _p = (trellis_dir / t2_args["models"][_mk]).with_suffix(".safetensors")
                if _p.is_file():
                    _prefetch_paths.append(_p)
            for _dp in dinov3_dir.glob("*.safetensors"):
                if _dp.is_file():
                    _prefetch_paths.append(_dp)
            if _prefetch_paths:
                def _warm_file(_fp: Path) -> None:
                    with _fp.open("rb") as _fh:
                        while _fh.read(8 * 1024 * 1024):
                            pass
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(5, len(_prefetch_paths))) as _io_pool:
                    list(_io_pool.map(_warm_file, _prefetch_paths))
            print(f"[KAGIT-TRELLIS2-TIMING] prefetch_io={time.perf_counter() - t_load:.2f}s", flush=True)

            # Load DINOv3 FIRST on main thread (transformers uses global meta-device context which is not thread-safe)
            ife_cls = getattr(_t2_ife, t2_args["image_cond_model"]["name"])
            image_cond_model = ife_cls(model_name=str(dinov3_dir))
            print(f"[KAGIT-TRELLIS2-TIMING] dinov3_loaded={time.perf_counter() - t_load:.2f}s", flush=True)

            # Fast zero-init load: skip ~50s CPU Kaiming/Xavier RNG during nn.Module.__init__
            # while keeping real CPU tensors (so non-buffer attributes like rope.phases are never meta tensors).
            from safetensors.torch import load_file as _st_load_file  # type: ignore

            _init_names = (
                "kaiming_uniform_",
                "kaiming_normal_",
                "xavier_uniform_",
                "xavier_normal_",
                "normal_",
                "uniform_",
                "trunc_normal_",
                "orthogonal_",
            )
            _orig_inits = {n: getattr(torch.nn.init, n) for n in _init_names if hasattr(torch.nn.init, n)}

            def _noop_init(tensor: Any, *args: Any, **kwargs: Any) -> Any:
                return tensor

            loaded_models: dict[str, Any] = {}
            try:
                for _n in _orig_inits:
                    setattr(torch.nn.init, _n, _noop_init)
                for m_key in shape_only_keys:
                    m_rel = t2_args["models"][m_key]
                    local_base = trellis_dir / m_rel
                    cfg_file = local_base.with_suffix(".json")
                    st_file = local_base.with_suffix(".safetensors")
                    if cfg_file.is_file() and st_file.is_file():
                        with cfg_file.open("r", encoding="utf-8") as _cf:
                            _mcfg = _json.load(_cf)
                        _mcls = getattr(_t2_models, _mcfg["name"])
                        _m = _mcls(**_mcfg["args"])
                        _target_dtypes = {k: v.dtype for k, v in _m.state_dict().items()}
                        _raw_sd = _st_load_file(str(st_file))
                        _sd = {
                            k: (v.to(_target_dtypes[k]) if k in _target_dtypes and v.dtype != _target_dtypes[k] else v)
                            for k, v in _raw_sd.items()
                        }
                        _m.load_state_dict(_sd, strict=False, assign=True)
                        loaded_models[m_key] = _m
                    else:
                        loaded_models[m_key] = _t2_models.from_pretrained(m_rel)
            finally:
                for _n, _fn in _orig_inits.items():
                    setattr(torch.nn.init, _n, _fn)

            ss_sampler = getattr(_t2_samplers, t2_args["sparse_structure_sampler"]["name"])(
                **t2_args["sparse_structure_sampler"]["args"]
            )
            shape_sampler = getattr(_t2_samplers, t2_args["shape_slat_sampler"]["name"])(
                **t2_args["shape_slat_sampler"]["args"]
            )
            print(f"[KAGIT-TRELLIS2-TIMING] models_loaded={time.perf_counter() - t_load:.2f}s", flush=True)

            pipe = Trellis2ImageTo3DPipeline(
                models=loaded_models,
                sparse_structure_sampler=ss_sampler,
                shape_slat_sampler=shape_sampler,
                tex_slat_sampler=None,
                sparse_structure_sampler_params=t2_args["sparse_structure_sampler"]["params"],
                shape_slat_sampler_params=t2_args["shape_slat_sampler"]["params"],
                tex_slat_sampler_params=None,
                shape_slat_normalization=t2_args["shape_slat_normalization"],
                tex_slat_normalization=None,
                image_cond_model=image_cond_model,
                rembg_model=None,
                low_vram=(os.getenv("KAGIT_TRELLIS2_LOW_VRAM", "0") == "1"),
                default_pipeline_type="512",
            )
            pipe.cuda()
            print(f"[KAGIT-TRELLIS2-TIMING] pipe_ready={time.perf_counter() - t_stage:.2f}s", flush=True)

            # Use TRELLIS.2's official preprocess_image (matches DINOv3 training distribution)
            def _preprocess_trellis2_view_pil(view_arr: Any) -> Image.Image:
                rgba_v = np.asarray(view_arr, dtype=np.uint8)
                if rgba_v.ndim == 2:
                    rgba_v = np.stack([rgba_v, rgba_v, rgba_v, np.full_like(rgba_v, 255)], axis=-1)
                elif rgba_v.shape[2] == 3:
                    rgba_v = np.concatenate([rgba_v, np.full((*rgba_v.shape[:2], 1), 255, dtype=np.uint8)], axis=-1)
                return pipe.preprocess_image(Image.fromarray(rgba_v, mode="RGBA"))

            ordered_angles = [0, 90, 180, 270]
            missing_angles = [a for a in ordered_angles if a not in views_dict]
            if missing_angles and not allow_cpu_fallback:
                raise RuntimeError(
                    f"TRELLIS.2-4B requires all 4 views (0, 90, 180, 270); missing={missing_angles}"
                )
            view_pils = [
                _preprocess_trellis2_view_pil(views_dict[a] if a in views_dict else views_dict[0])
                for a in ordered_angles
            ]
            eff_steps = max(10, min(12, int(steps)))

            def _run_trellis2() -> Any:
                with torch.inference_mode():
                    torch.manual_seed(int(seed))
                    t_c = time.perf_counter()
                    # Compute DINOv3 conditioning per view (0, 90, 180, 270) individually
                    # to avoid batch-size mismatch (512 != 128) in TRELLIS.2 samplers.
                    conds = [pipe.get_cond([vp], 512) for vp in view_pils]
                    _cshape = (
                        tuple(conds[0]["cond"].shape)
                        if conds and isinstance(conds[0], dict) and conds[0].get("cond") is not None
                        else None
                    )
                    print(
                        f"[KAGIT-TRELLIS2-TIMING] get_cond={time.perf_counter() - t_c:.2f}s "
                        f"views={len(conds)} bg=white cond_shape={_cshape}",
                        flush=True,
                    )

                    # Stage 1: Official TRELLIS.2-4B single-view sparse_structure sampling
                    t_ss = time.perf_counter()
                    coords = pipe.sample_sparse_structure(
                        conds[0],
                        32,
                        1,
                        sampler_params={"steps": eff_steps},
                    )
                    print(
                        f"[KAGIT-TRELLIS2-TIMING] sample_sparse_structure={time.perf_counter() - t_ss:.2f}s "
                        f"coords={int(coords.shape[0])}",
                        flush=True,
                    )

                    t_sl = time.perf_counter()
                    shape_slat = pipe.sample_shape_slat(
                        conds[0],
                        pipe.models["shape_slat_flow_model_512"],
                        coords,
                        sampler_params={"steps": eff_steps},
                    )
                    print(f"[KAGIT-TRELLIS2-TIMING] sample_slat={time.perf_counter() - t_sl:.2f}s", flush=True)

                    t_dec = time.perf_counter()
                    meshes, _subs = pipe.decode_shape_slat(shape_slat, eff_res)
                    print(f"[KAGIT-TRELLIS2-TIMING] decode_slat={time.perf_counter() - t_dec:.2f}s", flush=True)
                    return meshes[0] if isinstance(meshes, (list, tuple)) else meshes

            mesh_out = _run_with_stage_timeout(_run_trellis2, stage_timeout, "TRELLIS.2")
            raw_v = (
                mesh_out.vertices.detach().cpu().numpy().astype(np.float32)
                if hasattr(mesh_out.vertices, "detach")
                else np.asarray(mesh_out.vertices, dtype=np.float32)
            )
            # TRELLIS.2 O-Voxel outputs Z-up (+Z vertical, +Y depth); rotate +90 deg around X
            # to canonical glTF Y-up: (x, y, z) -> (x, z, -y), det = +1 (preserves outward winding).
            if raw_v.ndim == 2 and raw_v.shape[1] == 3 and raw_v.shape[0] > 0:
                raw_v = np.stack([raw_v[:, 0], raw_v[:, 2], -raw_v[:, 1]], axis=1).astype(np.float32)
            raw_f = (
                mesh_out.faces.detach().cpu().numpy().astype(np.int32)
                if hasattr(mesh_out.faces, "detach")
                else np.asarray(mesh_out.faces, dtype=np.int32)
            )
            backend = "trellis2-ovoxel-512"
        except Exception as exc:
            import traceback as _tb
            _frames = _tb.extract_tb(exc.__traceback__)
            _loc = f"{_frames[-1].filename}:{_frames[-1].lineno}" if _frames else "unknown:0"
            print(f"[KAGIT-TRELLIS2-ERR] {exc!r} @ {_loc}", flush=True)
            print(_tb.format_exc(), flush=True)
            if _is_cuda_oom_error(exc):
                if not allow_cpu_fallback:
                    raise
                raw_v = None
                raw_f = None
            elif not allow_cpu_fallback:
                raise
            else:
                raw_v = None
                raw_f = None
        finally:
            _cleanup_cuda_model(pipe)

    elif use_gpu and not allow_cpu_fallback:
        raise RuntimeError(
            f"TRELLIS.2 GPU inference required (KAGIT_ALLOW_CPU_FALLBACK=0), but CUDA or weights at '{trellis_dir}' / '{dinov3_dir}' are unavailable."
        )

    if raw_v is None or raw_f is None:
        if use_gpu and not allow_cpu_fallback:
            raise RuntimeError("TRELLIS.2 GPU inference produced no mesh and KAGIT_ALLOW_CPU_FALLBACK=0.")
        z_scale = 0.22
        if side_mask is not None and np.any(side_mask):
            sy, sx = np.nonzero(side_mask)
            fy, fx = np.nonzero(front_mask)
            side_w = float(sx.max() - sx.min() + 1)
            front_h = max(1.0, float(fy.max() - fy.min() + 1))
            z_scale = float(np.clip(0.5 * (side_w / front_h), 0.10, 0.38))
        raw_v, raw_f = _synthesize_watertight_mesh_from_silhouette(
            front_mask,
            grid_h=48,
            grid_w=36,
            z_scale=z_scale,
        )

    norm_v = _normalize_metric_y_up(raw_v, CANONICAL_CHAR_HEIGHT_M)
    norm_v = _apply_multiview_silhouette_depth_lock(norm_v, views_dict)
    t_dec = time.perf_counter()
    dec_v, dec_f, dec_backend = _decimate_qem_or_cumesh(norm_v, raw_f, max_tris=int(max_tris))
    dec_v, dec_f = _cap_open_boundary_loops(dec_v, dec_f)
    b_edges, nm_edges = _count_boundary_and_nonmanifold_edges(dec_f)
    print(
        f"[KAGIT-TRELLIS2-TIMING] decimate={time.perf_counter() - t_dec:.2f}s "
        f"backend={dec_backend} raw_f={len(raw_f)} dec_f={len(dec_f)} b_edges={b_edges} nm_edges={nm_edges}",
        flush=True,
    )
    normals = _compute_vertex_normals(dec_v, dec_f)
    iou_2d = _compute_2d_front_iou(dec_v, dec_f, front_mask)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    dinov3_used = backend == "trellis2-ovoxel-512"
    extents_m = np.ptp(dec_v, axis=0) if dec_v.shape[0] > 0 else np.zeros(3, dtype=np.float32)
    bounds_mm = {
        "x": round(float(extents_m[0] * 1000.0), 2),
        "y": round(float(extents_m[1] * 1000.0), 2),
        "z": round(float(extents_m[2] * 1000.0), 2),
    }
    if not allow_cpu_fallback and bounds_mm["z"] < 220.0:
        raise RuntimeError(
            f"TRELLIS.2-4B volumetric depth collapsed: boundsMm.z={bounds_mm['z']:.1f} < 220.0"
        )
    return {
        "vertices": dec_v,
        "faces": dec_f,
        "boundsMm": bounds_mm,
        "normals": normals,
        "vertexCount": int(dec_v.shape[0]),
        "faceCount": int(dec_f.shape[0]),
        "boundaryEdges": b_edges,
        "nonManifoldEdges": nm_edges,
        "frontIou2d": iou_2d,
        "shapeSlatResolution": eff_res,
        "steps": eff_steps,
        "seed": int(seed),
        "texSlatStripped": True,
        "nvdiffrastStripped": True,
        "nvdiffrecStripped": True,
        "backbone": backend,
        "decimator": dec_backend,
        "modelId": TRELLIS2_MODEL_ID,
        "dinov3ModelId": DINOV3_MODEL_ID if dinov3_used else None,
        "legalNotices": [DINOV3_LEGAL_NOTICE] if dinov3_used else [],
        "license": "MIT + Meta DINOv3 License (Built with DINOv3)" if dinov3_used else "MIT (CPU fallback)",
        "inferenceMs": elapsed_ms,
        "ncAuditPassed": True,
    }


# ============================================================================
# 3. UniRig (`MIT`, `bpy`-stripped, `temperature=0.0`, `4.0s` Reeb Fallback)
# ============================================================================


def _snap_joint_interior(pos: np.ndarray, vertices: np.ndarray, d_margin: float = 0.005) -> list[float]:
    """Pulls any joint position safely toward the local mesh interior centroid (`SDF < -d_margin`)."""
    v = np.asarray(vertices, dtype=np.float32)
    if v.shape[0] == 0:
        return [round(float(pos[0]), 6), round(float(pos[1]), 6), round(float(pos[2]), 6)]
    dy = np.abs(v[:, 1] - float(pos[1]))
    slab = v[dy <= 0.08]
    if slab.shape[0] < 3:
        slab = v
    c = np.mean(slab, axis=0)
    vec = pos - c
    dist = float(np.linalg.norm(vec))
    max_r = float(np.percentile(np.linalg.norm(slab - c[None, :], axis=1), 75)) if slab.shape[0] >= 4 else 0.05
    safe_r = max(0.0, max_r - d_margin)
    if dist > safe_r and dist > 1e-6:
        snapped = c + vec * (safe_r / dist)
    else:
        snapped = pos
    return [round(float(snapped[0]), 6), round(float(snapped[1]), 6), round(float(snapped[2]), 6)]


def _extract_reeb_graph_skeleton(
    vertices: np.ndarray,
    faces: np.ndarray,
    part_submeshes: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> list[dict[str, Any]]:
    """
    Deterministic 3D Reeb-graph + medial-tree skeleton fallback for Route C multi-limb topologies.
    Produces canonical PascalCase axial trunk + discovered lateral/extra limb chains snapped inside SDF.
    """
    v = np.asarray(vertices, dtype=np.float32)
    if v.shape[0] < 4:
        return [
            {"id": "Root", "name": "Root", "parentId": None, "head": [0.0, 0.85, 0.0], "tail": [0.0, 1.0, 0.0]},
            {"id": "Head", "name": "Head", "parentId": "Root", "head": [0.0, 1.35, 0.0], "tail": [0.0, 1.60, 0.0]},
        ]

    y_min, y_max = float(v[:, 1].min()), float(v[:, 1].max())
    h = max(0.2, y_max - y_min)

    def band_center(t0: float, t1: float) -> np.ndarray:
        ya = y_min + t0 * h
        yb = y_min + t1 * h
        band = v[(v[:, 1] >= ya) & (v[:, 1] <= yb)]
        if band.shape[0] == 0:
            return np.array([float(v[:, 0].mean()), 0.5 * (ya + yb), float(v[:, 2].mean())], dtype=np.float32)
        # Central trunk keeps |x| <= 25% width
        half_w = 0.25 * max(0.1, float(v[:, 0].max() - v[:, 0].min()))
        core = band[np.abs(band[:, 0] - float(v[:, 0].mean())) <= half_w]
        pts = core if core.shape[0] >= 4 else band
        return np.mean(pts, axis=0).astype(np.float32)

    p_root = _snap_joint_interior(band_center(0.45, 0.55), v)
    p_spine = _snap_joint_interior(band_center(0.55, 0.65), v)
    p_chest = _snap_joint_interior(band_center(0.65, 0.78), v)
    p_neck = _snap_joint_interior(band_center(0.78, 0.84), v)
    p_head = _snap_joint_interior(band_center(0.84, 0.98), v)

    bones: list[dict[str, Any]] = [
        {"id": "Root", "name": "Root", "parentId": None, "head": p_root, "tail": p_spine, "partId": "torso_core"},
        {"id": "Spine", "name": "Spine", "parentId": "Root", "head": p_spine, "tail": p_chest, "partId": "torso_core"},
        {"id": "Chest", "name": "Chest", "parentId": "Spine", "head": p_chest, "tail": p_neck, "partId": "torso_core"},
        {"id": "Neck", "name": "Neck", "parentId": "Chest", "head": p_neck, "tail": p_head, "partId": "head"},
        {"id": "Head", "name": "Head", "parentId": "Neck", "head": p_head, "tail": [p_head[0], round(y_max - 0.02, 6), p_head[2]], "partId": "head"},
    ]

    # Reeb level-set lateral limb discovery across upper/mid/lower strata
    x_mid = float(v[:, 0].mean())
    x_span = max(0.1, float(v[:, 0].max() - v[:, 0].min()))
    limb_idx = 1
    for side_label, sign in (("L", 1.0), ("R", -1.0)):
        # Upper limb / wing
        upper_pts = v[(v[:, 1] >= y_min + 0.55 * h) & (v[:, 1] <= y_min + 0.82 * h) & ((v[:, 0] - x_mid) * sign > 0.14 * x_span)]
        if upper_pts.shape[0] >= 4:
            prox = _snap_joint_interior(upper_pts[np.argmin(np.abs(upper_pts[:, 0] - x_mid))], v)
            dist_pt = _snap_joint_interior(upper_pts[np.argmax(np.abs(upper_pts[:, 0] - x_mid))], v)
            mid_pt = _snap_joint_interior(0.5 * (np.asarray(prox) + np.asarray(dist_pt)), v)
            b1 = f"UpperArm_{side_label}"
            b2 = f"LowerArm_{side_label}"
            bones.append({"id": b1, "name": b1, "parentId": "Chest", "head": prox, "tail": mid_pt, "partId": f"limb_{limb_idx:02d}"})
            bones.append({"id": b2, "name": b2, "parentId": b1, "head": mid_pt, "tail": dist_pt, "partId": f"limb_{limb_idx:02d}"})
            limb_idx += 1

        # Lower limb / leg
        lower_pts = v[(v[:, 1] <= y_min + 0.48 * h) & ((v[:, 0] - x_mid) * sign > 0.03 * x_span)]
        if lower_pts.shape[0] >= 4:
            hip = _snap_joint_interior(lower_pts[np.argmax(lower_pts[:, 1])], v)
            ankle = _snap_joint_interior(lower_pts[np.argmin(lower_pts[:, 1])], v)
            knee = _snap_joint_interior(0.5 * (np.asarray(hip) + np.asarray(ankle)), v)
            t1 = f"Thigh_{side_label}"
            t2 = f"Shin_{side_label}"
            bones.append({"id": t1, "name": t1, "parentId": "Root", "head": hip, "tail": knee, "partId": f"limb_{limb_idx:02d}"})
            bones.append({"id": t2, "name": t2, "parentId": t1, "head": knee, "tail": ankle, "partId": f"limb_{limb_idx:02d}"})
            limb_idx += 1

    # Posterior tail / extra creature submeshes
    z_min = float(v[:, 2].min())
    z_mid = float(v[:, 2].mean())
    tail_pts = v[(v[:, 2] < z_mid - 0.12) & (v[:, 1] >= y_min + 0.25 * h) & (v[:, 1] <= y_min + 0.65 * h)]
    if tail_pts.shape[0] >= 4 and abs(z_mid - z_min) > 0.15:
        t_start = _snap_joint_interior(np.array(p_root, dtype=np.float32), v)
        t_end = _snap_joint_interior(tail_pts[np.argmin(tail_pts[:, 2])], v)
        t_mid = _snap_joint_interior(0.5 * (np.asarray(t_start) + np.asarray(t_end)), v)
        bones.append({"id": "Tail_01", "name": "Tail_01", "parentId": "Root", "head": t_start, "tail": t_mid, "partId": "tail"})
        bones.append({"id": "Tail_02", "name": "Tail_02", "parentId": "Tail_01", "head": t_mid, "tail": t_end, "partId": "tail"})

    if part_submeshes:
        for pid, (pv, _) in sorted(part_submeshes.items()):
            if pid in CORE_ATTACHED_PARTS or pv.shape[0] < 4:
                continue
            p_top = _snap_joint_interior(pv[np.argmax(pv[:, 1])], pv)
            p_bot = _snap_joint_interior(pv[np.argmin(pv[:, 1])], pv)
            safe_id = "".join(c if c.isalnum() or c == "_" else "_" for c in pid)
            parent = "Head" if any(k in pid.lower() for k in HEADGEAR_PREFIXES) else "Root"
            bones.append({"id": f"Part_{safe_id}", "name": f"Part_{safe_id}", "parentId": parent, "head": p_top, "tail": p_bot, "partId": pid})

    return bones


def run_unirig_route_c_skeleton(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    part_submeshes: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    temperature: float = UNIRIG_TEMPERATURE,
    seed: int = 42,
    timeout_sec: float = UNIRIG_TIMEOUT_SEC,
    use_gpu: bool = True,
) -> dict[str, Any]:
    """
    Commercial-safe `UniRig` (`MIT`) Route C multi-limb skeleton topology extractor:
      - Strictly `bpy`-stripped (`assert importlib.util.find_spec("bpy") is None`)
      - Flushes CUDA cache before load (`gc.collect()` + `torch.cuda.empty_cache()`)
      - Runs deterministic OPT-only stage (`temperature=0.0`) with `4.0s` Reeb-graph fallback
      - Discards UniRig skinning weights (`unirigWeightsDiscarded=True`) so downstream
        Part-Scoped `splu` Biharmonic solves clean weights.
    """
    assert importlib.util.find_spec("bpy") is None, "GPL_ISOLATION_VIOLATION: bpy must be stripped for UniRig"
    assert_license_quarantine(process_role="gpu_inference" if use_gpu else None, require_no_bpy=True)
    if float(temperature) != 0.0:
        raise ValueError(f"UniRig Route C requires deterministic temperature=0.0, got {temperature}")

    t0 = time.perf_counter()
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)

    # Explicit CUDA cache eviction prior to loading UniRig (prevents OOM after TRELLIS.2)
    gc.collect()
    if HAS_TORCH and torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    weights_dir = Path(os.getenv("KAGIT_MODEL_WEIGHTS_DIR", "/weights")) / "UniRig"
    bones: list[dict[str, Any]] | None = None
    backend = "reeb-graph-fallback"
    fallback_used = True

    if (
        use_gpu
        and HAS_TORCH
        and torch is not None
        and torch.cuda.is_available()
        and weights_dir.is_dir()
        and any(weights_dir.iterdir())
    ):
        predictor: Any = None
        try:
            from unirig import UniRigSkeletonPredictor  # type: ignore

            predictor = UniRigSkeletonPredictor.from_pretrained(str(weights_dir)).to("cuda")

            def _run_unirig() -> Any:
                return predictor.predict_skeleton_npz(
                    vertices=v,
                    faces=f,
                    temperature=0.0,
                    seed=int(seed),
                    timeout_sec=float(timeout_sec),
                )

            raw_skel = _run_with_stage_timeout(_run_unirig, float(timeout_sec), "UniRig")
            elapsed_check = time.perf_counter() - t0
            if elapsed_check <= float(timeout_sec) and isinstance(raw_skel, list) and len(raw_skel) >= 2:
                bones = [
                    {
                        "id": str(b["id"]),
                        "name": str(b.get("name", b["id"])),
                        "parentId": b.get("parentId"),
                        "head": _snap_joint_interior(np.asarray(b["head"], dtype=np.float32), v),
                        "tail": _snap_joint_interior(np.asarray(b["tail"], dtype=np.float32), v),
                        "partId": str(b.get("partId", "torso_core")),
                    }
                    for b in raw_skel
                ]
                backend = "unirig-opt-l4"
                fallback_used = False
        except Exception:
            bones = None
        finally:
            _cleanup_cuda_model(predictor)

    if bones is None:
        bones = _extract_reeb_graph_skeleton(v, f, part_submeshes=part_submeshes)
        backend = "reeb-graph-fallback"
        fallback_used = True

    elapsed_sec = round(time.perf_counter() - t0, 4)
    return {
        "bones": bones,
        "boneCount": len(bones),
        "backend": backend,
        "modelId": UNIRIG_MODEL_ID,
        "license": "MIT",
        "temperature": 0.0,
        "seed": int(seed),
        "timeoutSec": float(timeout_sec),
        "elapsedSec": elapsed_sec,
        "fallbackUsed": fallback_used,
        "bpyStripped": True,
        "unirigWeightsDiscarded": True,
    }


# ============================================================================
# 4. Whole-Core + Overlay-Only Assembly & K=24 2D-IoU Prop Registration
# ============================================================================


def _classify_part_prim(part_id: str, role: str | None = None) -> str:
    low = part_id.lower()
    if role == "headgear_props":
        return "headgear_props"
    if any(low.startswith(p) or p in low for p in HEADGEAR_PREFIXES):
        return "headgear_props"
    if any(low.startswith(p) or p in low for p in HELD_PROP_PREFIXES):
        return "headgear_props"
    return "character_body"


def _is_overlay_garment_or_hair(part_id: str, role: str | None = None) -> bool:
    low = part_id.lower()
    if role == "garment_overlay":
        return True
    return any(low.startswith(p) or p in low for p in OVERLAY_GARMENT_PREFIXES)


def register_held_prop_k24(
    prop_vertices: np.ndarray,
    prop_faces: np.ndarray,
    prop_mask_2d: np.ndarray,
    core_vertices: np.ndarray,
    *,
    canvas_width: int,
    canvas_height: int,
    fg_bbox: tuple[int, int, int, int],
    grip_norm_xy: tuple[float, float] | None = None,
    height_m: float = CANONICAL_CHAR_HEIGHT_M,
    min_boot_clearance_m: float = PROP_MIN_BOOT_CLEARANCE_M,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Registers a held prop (`held_prop_k`) into character rest world space via:
      1. `K = 24` roll (`phi_k`) + `±u_3D` polarity 2D-IoU search against `prop_mask_2d`
      2. Unoccluded `20%..95%` shaft scaling (`sigma_prop`)
      3. Surface-raycast palm grip `z_palm_front` (`z_attach = z_palm_front + 0.5 * r_prop_m`)
      4. Strict `>= 8.0 mm` (`0.008 m`) boot/leg clearance (`+Z` push <= 25 mm if needed)
    """
    v_raw = np.asarray(prop_vertices, dtype=np.float64).copy()
    if v_raw.shape[0] < 4:
        return v_raw.astype(np.float32), {"polaritySign": 1, "rollAngleRad": 0.0, "bestIou2d": 0.0, "bootClearanceM": min_boot_clearance_m}

    v_centered = v_raw - np.mean(v_raw, axis=0, keepdims=True)
    # Principal axis via SVD
    _, _, vt = np.linalg.svd(v_centered, full_matrices=False)
    u_3d = vt[0]
    u_3d = u_3d / max(1e-8, float(np.linalg.norm(u_3d)))

    # Orthonormal basis (u_3d, e1, e2)
    ref = np.array([1.0, 0.0, 0.0]) if abs(u_3d[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(u_3d, ref)
    e1 = e1 / max(1e-8, float(np.linalg.norm(e1)))
    e2 = np.cross(u_3d, e1)

    mask = _extract_mask_from_image_input(prop_mask_2d)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return v_raw.astype(np.float32), {"polaritySign": 1, "rollAngleRad": 0.0, "bestIou2d": 0.0, "bootClearanceM": min_boot_clearance_m}

    py0, py1 = int(ys.min()), int(ys.max())
    px0, px1 = int(xs.min()), int(xs.max())
    crop_2d = mask[py0 : py1 + 1, px0 : px1 + 1]
    gh, gw = 32, 32
    ry = np.rint(np.linspace(0, crop_2d.shape[0] - 1, gh)).astype(np.int32)
    rx = np.rint(np.linspace(0, crop_2d.shape[1] - 1, gw)).astype(np.int32)
    target_grid = crop_2d[ry[:, None], rx[None, :]]

    # 2D principal axis of prop mask in (X_world, Y_world) plane (Y up)
    pts_2d = np.column_stack([xs.astype(np.float64), -ys.astype(np.float64)])
    pts_2d_c = pts_2d - np.mean(pts_2d, axis=0, keepdims=True)
    _, _, vt2 = np.linalg.svd(pts_2d_c, full_matrices=False)
    u_2d = vt2[0]
    u_2d = np.array([u_2d[0], u_2d[1], 0.0], dtype=np.float64)
    u_2d /= max(1e-8, float(np.linalg.norm(u_2d)))

    best_iou = -1.0
    best_sign = 1
    best_phi = 0.0
    best_v_rot = v_centered

    # K = 24 roll angles x 2 polarities
    for sign in (1, -1):
        u_s = sign * u_3d
        # Rotation aligning u_s -> u_2d
        v_cross = np.cross(u_s, u_2d)
        c_dot = float(np.dot(u_s, u_2d))
        if np.linalg.norm(v_cross) < 1e-6:
            R_align = np.eye(3) if c_dot > 0 else np.diag([-1.0, -1.0, 1.0])
        else:
            vx = np.array([
                [0.0, -v_cross[2], v_cross[1]],
                [v_cross[2], 0.0, -v_cross[0]],
                [-v_cross[1], v_cross[0], 0.0],
            ])
            R_align = np.eye(3) + vx + (vx @ vx) * ((1.0 - c_dot) / max(1e-8, float(np.dot(v_cross, v_cross))))

        v_aligned = v_centered @ R_align.T
        # Roll around u_2d for K = 24 angles
        for k in range(PROP_ROLL_SEARCH_K):
            phi = 2.0 * math.pi * (k / PROP_ROLL_SEARCH_K)
            cp, sp = math.cos(phi), math.sin(phi)
            K_mat = np.array([
                [0.0, -u_2d[2], u_2d[1]],
                [u_2d[2], 0.0, -u_2d[0]],
                [-u_2d[1], u_2d[0], 0.0],
            ])
            R_roll = np.eye(3) + sp * K_mat + (1.0 - cp) * (K_mat @ K_mat)
            v_cand = v_aligned @ R_roll.T

            vx_min, vx_max = float(v_cand[:, 0].min()), float(v_cand[:, 0].max())
            vy_min, vy_max = float(v_cand[:, 1].min()), float(v_cand[:, 1].max())
            g_cand = np.zeros((gh, gw), dtype=bool)
            ix = np.clip(np.rint(((v_cand[:, 0] - vx_min) / max(1e-6, vx_max - vx_min)) * (gw - 1)).astype(np.int32), 0, gw - 1)
            iy = np.clip(np.rint((1.0 - (v_cand[:, 1] - vy_min) / max(1e-6, vy_max - vy_min)) * (gh - 1)).astype(np.int32), 0, gh - 1)
            g_cand[iy, ix] = True

            inter = int(np.count_nonzero(target_grid & g_cand))
            union = int(np.count_nonzero(target_grid | g_cand))
            iou = inter / max(1, union)
            if iou > best_iou:
                best_iou = iou
                best_sign = sign
                best_phi = phi
                best_v_rot = v_cand

    # Unoccluded 20%..95% shaft span scaling
    fg_x0, fg_y0, fg_x1, fg_y1 = fg_bbox
    fg_h_px = max(1.0, float(fg_y1 - fg_y0 + 1))
    s_canvas = height_m / fg_h_px
    fg_mid_x = 0.5 * (fg_x0 + fg_x1)

    proj_axis = best_v_rot @ u_2d
    p20 = float(np.percentile(proj_axis, 20))
    p95 = float(np.percentile(proj_axis, 95))
    shaft_len_raw = max(1e-4, p95 - p20)
    span_2d_px = math.hypot(float(px1 - px0 + 1), float(py1 - py0 + 1))
    sigma_prop = (0.75 * span_2d_px * s_canvas) / shaft_len_raw
    v_scaled = best_v_rot * sigma_prop

    # Target X, Y in character rest space
    prop_cx_px = 0.5 * (px0 + px1)
    prop_cy_px = 0.5 * (py0 + py1)
    target_x = (prop_cx_px - fg_mid_x) * s_canvas
    target_y = (fg_y1 - prop_cy_px) * s_canvas

    # Surface raycast palm grip Z
    if grip_norm_xy is not None:
        gx = (grip_norm_xy[0] * canvas_width - fg_mid_x) * s_canvas
        gy = (fg_y1 - grip_norm_xy[1] * canvas_height) * s_canvas
    else:
        gx, gy = target_x, target_y

    v_core = np.asarray(core_vertices, dtype=np.float64)
    if v_core.shape[0] > 0:
        d_xy = np.hypot(v_core[:, 0] - gx, v_core[:, 1] - gy)
        palm_patch = v_core[d_xy <= 0.08]
        if palm_patch.shape[0] == 0:
            palm_patch = v_core[np.argsort(d_xy)[: min(12, v_core.shape[0])]]
        z_palm_front = float(np.max(palm_patch[:, 2]))
    else:
        z_palm_front = 0.06

    r_prop_m = max(0.005, 0.5 * float(np.percentile(v_scaled[:, 2], 95) - np.percentile(v_scaled[:, 2], 5)))
    z_attach = z_palm_front + 0.5 * r_prop_m

    v_placed = v_scaled.copy()
    v_placed[:, 0] += target_x - float(v_placed[:, 0].mean())
    v_placed[:, 1] += target_y - float(v_placed[:, 1].mean())
    v_placed[:, 2] += z_attach - float(v_placed[:, 2].mean())

    # Boot / lower-leg clearance guard (>= 8.0 mm)
    boot_clearance_m = min_boot_clearance_m
    if v_core.shape[0] > 0:
        lower_core = v_core[v_core[:, 1] <= 0.55 * height_m]
        if lower_core.shape[0] > 0:
            # Nearest distance from prop vertices to lower-body/boot vertices
            diffs = v_placed[:, None, :] - lower_core[None, :, :]
            dists = np.sqrt(np.sum(diffs * diffs, axis=2))
            min_d = float(np.min(dists))
            if min_d < min_boot_clearance_m:
                push_z = min(PROP_MAX_Z_PUSH_M, (min_boot_clearance_m - min_d) + 0.002)
                v_placed[:, 2] += push_z
                diffs2 = v_placed[:, None, :] - lower_core[None, :, :]
                min_d = float(np.min(np.sqrt(np.sum(diffs2 * diffs2, axis=2))))
            boot_clearance_m = min_d

    return v_placed.astype(np.float32), {
        "polaritySign": best_sign,
        "rollAngleRad": round(best_phi, 6),
        "bestIou2d": round(best_iou, 4),
        "sigmaProp": round(sigma_prop, 6),
        "zPalmFrontM": round(z_palm_front, 6),
        "zAttachM": round(z_attach, 6),
        "bootClearanceM": round(boot_clearance_m, 6),
        "bootClearanceMm": round(boot_clearance_m * 1000.0, 3),
    }


def assemble_whole_core_and_overlays(
    core_vertices: np.ndarray,
    core_faces: np.ndarray,
    *,
    overlays: dict[str, dict[str, Any]] | None = None,
    front_fg_mask: np.ndarray | None = None,
    job_id: str = "job_default",
    tier: str = "hero_3d",
    backbone_used: str = "trellis2-ovoxel-512",
    multiview_paths: dict[int, str] | None = None,
    ncc_face_back: float = 0.0,
    legal_notices: list[str] | None = None,
    height_m: float = CANONICAL_CHAR_HEIGHT_M,
) -> PartAware3DOutput:
    """
    Whole-core + overlay-only 3D assembly:
      - Keeps attached limbs unified inside the `character_body` core manifold
      - Registers overlays (`hat_or_horns`, `held_prop_k`, overlapping `coat_tail/cape/hair_lock`)
        via canvas-locked `s_xy,p` and parent-clamped `s_z,p`
      - Solidifies open/thin garment hems (`>= 6.0 mm`) & closes all caps (`boundaryEdges == 0`)
      - Embeds `hat_or_horns` (`4..8 mm`) and top `8%` garment collars (`5..10 mm`), maintaining
        `>= 3.2 mm` lower radial clearance
      - Registers `held_prop_k` via `K=24` 2D-IoU polarity+roll + palm raycast (`>= 8.0 mm` boot clearance)
    """
    assert_license_quarantine()

    v_core, f_core = _cap_open_boundary_loops(
        _normalize_metric_y_up(core_vertices, height_m),
        np.asarray(core_faces, dtype=np.int32),
    )

    if front_fg_mask is not None:
        fg = _extract_mask_from_image_input(front_fg_mask)
    else:
        fg = _extract_mask_from_image_input(None)
    canvas_h, canvas_w = fg.shape
    ys, xs = np.nonzero(fg)
    if ys.size > 0:
        fg_bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    else:
        fg_bbox = (0, 0, canvas_w - 1, canvas_h - 1)
    fg_h_px = max(1.0, float(fg_bbox[3] - fg_bbox[1] + 1))
    s_canvas = height_m / fg_h_px
    fg_mid_x = 0.5 * (fg_bbox[0] + fg_bbox[2])

    dz_core = max(0.05, float(v_core[:, 2].max() - v_core[:, 2].min())) if v_core.shape[0] > 0 else 0.28

    part_submeshes: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "character_body": (v_core, f_core),
    }
    prim_assignments: dict[str, str] = {"character_body": "character_body"}
    prop_registrations: dict[str, dict[str, Any]] = {}
    secondary_chains_meta: list[dict[str, Any]] = []

    all_verts: list[np.ndarray] = [v_core]
    all_faces: list[np.ndarray] = [f_core]
    face_part_ids: list[str] = ["character_body"] * int(f_core.shape[0])
    v_offset = int(v_core.shape[0])

    total_boundary, total_nonmanifold = _count_boundary_and_nonmanifold_edges(f_core)
    is_clean = (total_boundary == 0 and total_nonmanifold == 0)

    for part_id, ov in (overlays or {}).items():
        if part_id in CORE_ATTACHED_PARTS:
            # Never split attached limbs out of core manifold
            continue
        raw_v = np.asarray(ov["vertices"], dtype=np.float32)
        raw_f = np.asarray(ov["faces"], dtype=np.int32)
        if raw_v.shape[0] < 4 or raw_f.shape[0] < 4:
            continue

        raw_v, raw_f = _solidify_thin_shell(raw_v, raw_f, min_thickness_m=MIN_GARMENT_HEM_THICKNESS_M)
        prim = _classify_part_prim(part_id, ov.get("role"))
        prim_assignments[part_id] = prim

        if any(part_id.lower().startswith(p) or p in part_id.lower() for p in HELD_PROP_PREFIXES):
            prop_mask = ov.get("mask2d") if ov.get("mask2d") is not None else fg
            placed_v, reg_info = register_held_prop_k24(
                raw_v,
                raw_f,
                prop_mask,
                v_core,
                canvas_width=canvas_w,
                canvas_height=canvas_h,
                fg_bbox=fg_bbox,
                grip_norm_xy=ov.get("gripNormXy"),
                height_m=height_m,
                min_boot_clearance_m=PROP_MIN_BOOT_CLEARANCE_M,
            )
            prop_registrations[part_id] = reg_info
        else:
            # Canvas-locked isotropic s_xy,p + parent-clamped s_z,p
            v_c = raw_v.astype(np.float64) - np.mean(raw_v.astype(np.float64), axis=0, keepdims=True)
            dx_raw = max(1e-4, float(v_c[:, 0].max() - v_c[:, 0].min()))
            dy_raw = max(1e-4, float(v_c[:, 1].max() - v_c[:, 1].min()))
            dz_raw = max(1e-4, float(v_c[:, 2].max() - v_c[:, 2].min()))

            bbox_px = ov.get("bboxPx")
            if bbox_px is not None:
                bx0, by0, bx1, by1 = bbox_px
                w_px = max(2.0, float(bx1 - bx0 + 1))
                h_px = max(2.0, float(by1 - by0 + 1))
                cx_px = 0.5 * (bx0 + bx1)
                cy_px = 0.5 * (by0 + by1)
            else:
                w_px = dx_raw / max(1e-5, s_canvas)
                h_px = dy_raw / max(1e-5, s_canvas)
                cx_px = fg_mid_x
                cy_px = 0.25 * canvas_h if any(k in part_id.lower() for k in HEADGEAR_PREFIXES) else 0.55 * canvas_h

            s_xy = 0.5 * ((w_px * s_canvas / dx_raw) + (h_px * s_canvas / dy_raw))
            s_z = min(s_xy, (1.35 * dz_core) / dz_raw)

            placed = np.empty_like(v_c)
            placed[:, 0] = v_c[:, 0] * s_xy + (cx_px - fg_mid_x) * s_canvas
            placed[:, 1] = v_c[:, 1] * s_xy + (fg_bbox[3] - cy_px) * s_canvas
            placed[:, 2] = v_c[:, 2] * s_z

            if any(k in part_id.lower() for k in HEADGEAR_PREFIXES):
                # Hat / horns: embed -Y / -Z into scalp interior by [4, 8] mm
                placed[:, 1] -= HAT_SOCKET_EMBED_M
                placed[:, 2] -= 0.5 * HAT_SOCKET_EMBED_M
            elif _is_overlay_garment_or_hair(part_id, ov.get("role")):
                # Top 8% collar embed [5, 10] mm + >= 3.2 mm lower radial clearance
                y_lo, y_hi = float(placed[:, 1].min()), float(placed[:, 1].max())
                y_collar = y_hi - COLLAR_EMBED_FRACTION * max(0.01, y_hi - y_lo)
                collar_mask = placed[:, 1] >= y_collar
                placed[collar_mask, 2] -= COLLAR_EMBED_DEPTH_M

                lower_idx = np.nonzero(~collar_mask)[0]
                if lower_idx.size > 0 and v_core.shape[0] > 0:
                    # Push lower garment vertices outward if closer than 3.2 mm to core
                    pts_low = placed[lower_idx]
                    diffs = pts_low[:, None, :] - v_core[None, :, :]
                    dists = np.sqrt(np.sum(diffs * diffs, axis=2))
                    nearest_idx = np.argmin(dists, axis=1)
                    min_dists = dists[np.arange(lower_idx.size), nearest_idx]
                    too_close = min_dists < MIN_GARMENT_CLEARANCE_M
                    if np.any(too_close):
                        push_dir = pts_low[too_close] - v_core[nearest_idx[too_close]]
                        p_norm = np.linalg.norm(push_dir, axis=1, keepdims=True)
                        safe_dir = np.where(
                            p_norm > 1e-6,
                            push_dir / np.maximum(p_norm, 1e-6),
                            np.array([0.0, 0.0, 1.0]),
                        )
                        delta = (MIN_GARMENT_CLEARANCE_M - min_dists[too_close]) + 0.0008
                        placed[lower_idx[too_close]] += safe_dir * delta[:, None]

                secondary_chains_meta.append({
                    "chainName": part_id,
                    "parentBone": "Chest" if "cape" in part_id.lower() else ("Head" if "hair" in part_id.lower() else "Root"),
                    "collarEmbedFraction": COLLAR_EMBED_FRACTION,
                    "minClearanceMm": round(MIN_GARMENT_CLEARANCE_M * 1000.0, 2),
                })

            placed_v = placed.astype(np.float32)

        placed_v, raw_f = _solidify_thin_shell(placed_v, raw_f, min_thickness_m=MIN_GARMENT_HEM_THICKNESS_M)
        b_cnt, nm_cnt = _count_boundary_and_nonmanifold_edges(raw_f)
        total_boundary += b_cnt
        total_nonmanifold += nm_cnt
        if b_cnt > 0 or nm_cnt > 0:
            is_clean = False

        part_submeshes[part_id] = (placed_v, raw_f)
        all_verts.append(placed_v)
        all_faces.append(raw_f + v_offset)
        face_part_ids.extend([part_id] * int(raw_f.shape[0]))
        v_offset += int(placed_v.shape[0])

    merged_v = np.vstack(all_verts).astype(np.float32)
    merged_f = np.vstack(all_faces).astype(np.int32)

    notices = list(legal_notices) if legal_notices else []
    if "trellis2-ovoxel" in backbone_used.lower() and DINOV3_LEGAL_NOTICE not in notices:
        notices.append(DINOV3_LEGAL_NOTICE)

    return PartAware3DOutput(
        job_id=job_id,
        tier=tier,
        vertices=merged_v,
        faces=merged_f,
        face_part_ids=face_part_ids,
        part_submeshes=part_submeshes,
        is_multi_component_clean=is_clean,
        prim_assignments=prim_assignments,
        multiview_paths=dict(multiview_paths or {}),
        ncc_face_back=float(ncc_face_back),
        backbone_used=backbone_used,
        legal_notices=notices,
        secondary_chains_meta=secondary_chains_meta,
        prop_registrations=prop_registrations,
        boundary_edges=total_boundary,
        non_manifold_edges=total_nonmanifold,
        nc_audit_passed=True,
    )

"""
KÂĞIT V2 Clean Core — Stage 4A: Category 2 Neural Skeleton Prediction,
Semantic Bone Canonicalizer & Hybrid Neural-Biharmonic Multi-Submesh DQS Skinning
(`PLAN_CAT2_NEURAL_SKELETON_WEIGHTS.md`).

Strict Contracts:
- Commercial-clean engines ONLY:
  1. Primary (`hero_3d` Route B): Clean-Room `Seed3D/Puppeteer` (Apache-2.0, `depth=2` 87.7M)
  2. Secondary / Build-Time A/B (`route_c_creature`): Clean-Room `VAST-AI-Research/UniRig` (MIT, OPT-350M + Michelangelo)
- ZERO banned commercial modules (`bpy`, `bmesh`, `nvdiffrast`, `pymeshlab`, `smplx`, `briarmbg`, `era3d`, etc.)
- ZERO `pytorch3d` dependency: uses pure NumPy/SciPy (`cKDTree`, area/curvature-weighted FPS over 8,192 points)
- ZERO silent runtime fallback when `KAGIT_ALLOW_CPU_FALLBACK=0` -> fail-closed `Stage4RigError("STAGE4_RIG_FAILED: ...")`
- Exact Kâğıt Studio PascalCase bone hierarchy with `Chest` (NEVER `Spine_03`), gated 10-finger chains (0 fake box pegs!),
  `Cat2ToCat4FacialHandoff`, `secondaryChains[]`, `Prop_*` rigid bones, single unified `skins[0]` (`<= 256` bones,
  `useDqsTex = boneCount > 64`), `max |sum(w) - 1.0| <= 1e-6`, and `dqsRestResidual <= 1e-4` across ALL submeshes!
"""
from __future__ import annotations

import gc
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

from pipeline.mat_skeleton_dqs import (
    MAX_BONE_INFLUENCES,
    _build_cotangent_laplacian_and_mass,
    _count_3d_hand_prongs,
    analyze_128_slabs,
    compute_biharmonic_heat_weights,
    deform_vertices_dqs,
)


class Stage4RigError(RuntimeError):
    """Fail-closed Stage 4A rig error (`STAGE4_RIG_FAILED: ...`)."""


MIN_CANONICAL_BONES: int = 18
MAX_DQS_UNIFORM_BONES: int = 64
MAX_DQS_TEXTURE_BONES: int = 256
NEURAL_POINT_CLOUD_NUM: int = 8192
INTERIOR_CONTAINMENT_MARGIN_M: float = 0.005
MAX_UNRECOVERABLE_OUTSIDE_M: float = 0.020
MAX_WEIGHT_NORM_ERROR: float = 1e-6
MAX_DQS_REST_RESIDUAL_M: float = 1e-4
MIN_FINGER_CLEFT_MM: float = 3.0
SUPPORTED_NEURAL_BACKENDS: tuple[str, str] = ("puppeteer", "unirig")

_STAGE4A_NEURAL_CACHE: dict[str, Any] = {}

# Adjacent anatomical body parts allowed to share smooth biharmonic heat across seams
CANONICAL_ADJACENT_BODY_PARTS: set[tuple[str, str]] = {
    ("head", "neck"),
    ("neck", "torso"),
    ("torso", "arm_l"),
    ("torso", "arm_r"),
    ("arm_l", "hand_l"),
    ("arm_r", "hand_r"),
    ("torso", "leg_l"),
    ("torso", "leg_r"),
    ("leg_l", "foot_l"),
    ("leg_r", "foot_r"),
    ("head", "face"),
    ("head", "headgear"),
}


# ============================================================================
# 1) PURE-NUMPY/SCIPY 8,192-POINT CURVATURE+UNIFORM SURFACE SAMPLER (0 PyTorch3D)
# ============================================================================


def _faces_to_triangles(faces: Sequence[Sequence[int]] | np.ndarray) -> np.ndarray:
    if isinstance(faces, np.ndarray) and faces.ndim == 2 and faces.shape[1] == 3:
        return faces.astype(np.int32, copy=False)
    tris: list[list[int]] = []
    for f in faces:
        n = len(f)
        if n == 3:
            tris.append([int(f[0]), int(f[1]), int(f[2])])
        elif n >= 4:
            v0 = int(f[0])
            for k in range(1, n - 1):
                tris.append([v0, int(f[k]), int(f[k + 1])])
    if not tris:
        return np.zeros((0, 3), dtype=np.int32)
    return np.asarray(tris, dtype=np.int32)


def _compute_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v = np.asarray(verts, dtype=np.float32)
    n_v = len(v)
    vn = np.zeros((n_v, 3), dtype=np.float64)
    if len(tris) > 0:
        p0 = v[tris[:, 0]].astype(np.float64)
        p1 = v[tris[:, 1]].astype(np.float64)
        p2 = v[tris[:, 2]].astype(np.float64)
        fn = np.cross(p1 - p0, p2 - p0)
        for c in range(3):
            np.add.at(vn, tris[:, c], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    bad = norms[:, 0] < 1e-10
    vn = np.where(bad[:, None], np.array([0.0, 0.0, 1.0]), vn / np.maximum(norms, 1e-10))
    return vn.astype(np.float32)


def sample_surface_points_8192(
    verts: np.ndarray,
    faces: Sequence[Sequence[int]] | np.ndarray,
    normals: np.ndarray | None = None,
    *,
    n_points: int = NEURAL_POINT_CLOUD_NUM,
    seed: int = 42,
    part_labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """
    Uniform area-weighted + curvature-weighted surface sampling to `n_points` (default 8,192),
    matching `Seed3D/Puppeteer`'s `--input_pc_num 8192` with ZERO `pytorch3d`/`pymeshlab` dependency.
    """
    v = np.asarray(verts, dtype=np.float32)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
        raise Stage4RigError("STAGE4_RIG_FAILED: Empty or invalid mesh vertices for 8192-point sampling.")
    tris = _faces_to_triangles(faces)
    vn = _compute_vertex_normals(v, tris) if normals is None else np.asarray(normals, dtype=np.float32)
    rng = np.random.default_rng(int(seed))

    if len(tris) == 0:
        idx = rng.choice(len(v), size=n_points, replace=len(v) < n_points)
        pts = v[idx].astype(np.float32)
        nrm = vn[idx].astype(np.float32)
        lbls = [part_labels[i] for i in idx] if (part_labels is not None and len(part_labels) == len(v)) else None
        return {"points": pts, "normals": nrm, "part_labels": lbls, "tri_indices": np.zeros(n_points, dtype=np.int32)}

    p0 = v[tris[:, 0]]
    p1 = v[tris[:, 1]]
    p2 = v[tris[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    # Curvature boost: triangles whose corner normals diverge get extra sampling density (joints/fingers/face!)
    n0, n1, n2 = vn[tris[:, 0]], vn[tris[:, 1]], vn[tris[:, 2]]
    curv = np.clip(
        1.0 - (np.sum(n0 * n1, axis=1) + np.sum(n1 * n2, axis=1) + np.sum(n2 * n0, axis=1)) / 3.0,
        0.0,
        2.0,
    )
    weights = np.maximum(areas, 1e-10) * (1.0 + 0.65 * curv)
    w_sum = float(weights.sum())
    probs = (weights / w_sum) if w_sum > 1e-12 else np.full(len(tris), 1.0 / len(tris), dtype=np.float64)

    tri_idx = rng.choice(len(tris), size=n_points, replace=True, p=probs)
    r1 = np.sqrt(rng.random(n_points, dtype=np.float32))
    r2 = rng.random(n_points, dtype=np.float32)
    u = 1.0 - r1
    w_b = r1 * (1.0 - r2)
    w_c = r1 * r2

    t_sel = tris[tri_idx]
    pts = (u[:, None] * v[t_sel[:, 0]] + w_b[:, None] * v[t_sel[:, 1]] + w_c[:, None] * v[t_sel[:, 2]]).astype(np.float32)
    nrm_raw = (u[:, None] * vn[t_sel[:, 0]] + w_b[:, None] * vn[t_sel[:, 1]] + w_c[:, None] * vn[t_sel[:, 2]]).astype(np.float32)
    nrm_len = np.linalg.norm(nrm_raw, axis=1, keepdims=True)
    nrm = np.where(nrm_len > 1e-8, nrm_raw / np.maximum(nrm_len, 1e-8), np.array([0.0, 0.0, 1.0], dtype=np.float32))

    lbls = None
    if part_labels is not None and len(part_labels) == len(v):
        dom_corner = np.argmax(np.stack([u, w_b, w_c], axis=1), axis=1)
        dom_v = t_sel[np.arange(n_points), dom_corner]
        lbls = [part_labels[int(vi)] for vi in dom_v]

    return {"points": pts, "normals": nrm.astype(np.float32), "part_labels": lbls, "tri_indices": tri_idx.astype(np.int32)}


# ============================================================================
# 2) CLEAN-ROOM NEURAL INFERENCE ENGINE (PUPPETEER APACHE-2.0 / UNIRIG MIT)
# ============================================================================


def resolve_neural_rig_backend(requested: str | None = None) -> str:
    raw = str(requested or os.environ.get("KAGIT_NEURAL_RIG_BACKEND", "puppeteer")).strip().lower()
    if raw not in SUPPORTED_NEURAL_BACKENDS:
        raise Stage4RigError(
            f"STAGE4_RIG_FAILED: Unsupported KAGIT_NEURAL_RIG_BACKEND={raw!r}; expected one of {SUPPORTED_NEURAL_BACKENDS}."
        )
    return raw


def _validate_raw_neural_output(
    raw_joints: np.ndarray,
    raw_parents: np.ndarray,
    raw_skin_probs: np.ndarray,
    n_pc: int,
) -> None:
    if raw_joints.ndim != 2 or raw_joints.shape[1] != 3 or raw_joints.shape[0] < 6:
        raise Stage4RigError(f"STAGE4_RIG_FAILED: Invalid neural skeleton shape {raw_joints.shape}.")
    if not np.all(np.isfinite(raw_joints)):
        raise Stage4RigError("STAGE4_RIG_FAILED: Neural skeleton contains NaN or Inf coordinates.")
    if raw_parents.ndim != 1 or len(raw_parents) != len(raw_joints):
        raise Stage4RigError("STAGE4_RIG_FAILED: Neural skeleton parent array length mismatch.")
    if raw_skin_probs.ndim != 2 or raw_skin_probs.shape != (n_pc, len(raw_joints)):
        raise Stage4RigError(
            f"STAGE4_RIG_FAILED: Neural skinning shape {raw_skin_probs.shape} != ({n_pc}, {len(raw_joints)})."
        )
    if not np.all(np.isfinite(raw_skin_probs)):
        raise Stage4RigError("STAGE4_RIG_FAILED: Neural skinning probabilities contain NaN or Inf.")


def _run_puppeteer_clean_room_cuda(
    points: np.ndarray,
    normals: np.ndarray,
    *,
    weights_root: str,
    keep_cached: bool = True,
    enable_torch_compile: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Clean-room `Seed3D/Puppeteer` (Apache-2.0, `depth=2` 87.7M topology-aware skinning) inference.
    Imports ONLY `/opt/PuppeteerInfer` (`skeleton/` + `skinning/`), ZERO `bpy`/`nvdiffrast`/`pymeshlab`/`pytorch3d`!
    Runs in `BF16` + `torch.inference_mode()` + `flash_attn` + optional `torch.compile(mode="reduce-overhead")`.
    """
    import torch

    if not torch.cuda.is_available():
        raise Stage4RigError("STAGE4_RIG_FAILED: KAGIT_ALLOW_CPU_FALLBACK=0 requires CUDA GPU for Seed3D/Puppeteer.")

    ckpt_dir = Path(weights_root) / "Puppeteer"
    infer_root = Path("/opt/PuppeteerInfer")
    if not ckpt_dir.is_dir():
        raise Stage4RigError(f"STAGE4_RIG_FAILED: Missing Seed3D/Puppeteer weights directory at {ckpt_dir}.")
    if infer_root.is_dir() and str(infer_root) not in sys.path:
        sys.path.insert(0, str(infer_root))

    try:
        from puppeteer_infer import load_puppeteer_models, predict_puppeteer_skeleton_and_skin  # type: ignore
    except Exception as exc:
        raise Stage4RigError(
            f"STAGE4_RIG_FAILED: Clean-room Seed3D/Puppeteer inference package unavailable at {infer_root}: {exc}"
        ) from exc

    use_bf16 = bool(torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    compile_ok = bool(enable_torch_compile and os.environ.get("KAGIT_ENABLE_TORCH_COMPILE", "1") != "0")
    cache_key = f"puppeteer::{ckpt_dir}::{'bf16' if use_bf16 else 'fp16'}"

    bundle = _STAGE4A_NEURAL_CACHE.get(cache_key) if keep_cached else None
    if bundle is None:
        bundle = load_puppeteer_models(
            str(ckpt_dir),
            device="cuda",
            dtype=dtype,
            skinning_depth=2,
            compile_reduce_overhead=compile_ok,
        )
        if keep_cached:
            _STAGE4A_NEURAL_CACHE[cache_key] = bundle

    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        out = predict_puppeteer_skeleton_and_skin(bundle, points, normals)

    return (
        np.asarray(out["joints"], dtype=np.float32),
        np.asarray(out["parents"], dtype=np.int32),
        np.asarray(out["skin_probs"], dtype=np.float32),
    )


def _run_unirig_clean_room_cuda(
    points: np.ndarray,
    normals: np.ndarray,
    *,
    weights_root: str,
    keep_cached: bool = True,
    enable_torch_compile: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Clean-room `VAST-AI-Research/UniRig` (MIT, `OPT-350M` + `Michelangelo` + Bone-Point Cross-Attention) inference.
    Imports ONLY `/opt/UniRigInfer` (ZERO `bpy`/`pymeshlab`/`nvdiffrast`/`smplx`!).
    """
    import torch

    if not torch.cuda.is_available():
        raise Stage4RigError("STAGE4_RIG_FAILED: KAGIT_ALLOW_CPU_FALLBACK=0 requires CUDA GPU for UniRig.")

    ckpt_dir = Path(weights_root) / "UniRig"
    infer_root = Path("/opt/UniRigInfer")
    if not ckpt_dir.is_dir():
        raise Stage4RigError(f"STAGE4_RIG_FAILED: Missing VAST-AI/UniRig weights directory at {ckpt_dir}.")
    if infer_root.is_dir() and str(infer_root) not in sys.path:
        sys.path.insert(0, str(infer_root))

    try:
        from unirig_infer import load_unirig_models, predict_unirig_skeleton_and_skin  # type: ignore
    except Exception as exc:
        raise Stage4RigError(
            f"STAGE4_RIG_FAILED: Clean-room UniRig inference package unavailable at {infer_root}: {exc}"
        ) from exc

    use_bf16 = bool(torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    compile_ok = bool(enable_torch_compile and os.environ.get("KAGIT_ENABLE_TORCH_COMPILE", "1") != "0")
    cache_key = f"unirig::{ckpt_dir}::{'bf16' if use_bf16 else 'fp16'}"

    bundle = _STAGE4A_NEURAL_CACHE.get(cache_key) if keep_cached else None
    if bundle is None:
        bundle = load_unirig_models(
            str(ckpt_dir),
            device="cuda",
            dtype=dtype,
            compile_reduce_overhead=compile_ok,
        )
        if keep_cached:
            _STAGE4A_NEURAL_CACHE[cache_key] = bundle

    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        out = predict_unirig_skeleton_and_skin(bundle, points, normals)

    return (
        np.asarray(out["joints"], dtype=np.float32),
        np.asarray(out["parents"], dtype=np.int32),
        np.asarray(out["skin_probs"], dtype=np.float32),
    )


def run_neural_skeleton_and_skinning_cuda(
    verts: np.ndarray,
    faces: Sequence[Sequence[int]] | np.ndarray,
    normals: np.ndarray | None = None,
    *,
    backend: str | None = None,
    weights_root: str = "/weights",
    seed: int = 42,
    part_labels: Sequence[str] | None = None,
    keep_cached: bool = True,
    enable_torch_compile: bool = True,
    timeout_sec: float = 45.0,
) -> dict[str, Any]:
    """
    Executes Stage 4A Neural Skeleton + 8,192-point Skinning on CUDA GPU (`PLAN_CAT2 §2.3, §6.2, §7`).
    Strictly fail-closed (`STAGE4_RIG_FAILED`) — ZERO silent fallback to CPU/MAT!
    """
    import torch

    if not torch.cuda.is_available():
        raise Stage4RigError("STAGE4_RIG_FAILED: KAGIT_ALLOW_CPU_FALLBACK=0 requires CUDA GPU for Stage 4A.")

    eff_backend = resolve_neural_rig_backend(backend)
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    pc = sample_surface_points_8192(
        verts,
        faces,
        normals,
        n_points=NEURAL_POINT_CLOUD_NUM,
        seed=seed,
        part_labels=part_labels,
    )
    pts, nrm = pc["points"], pc["normals"]

    if eff_backend == "puppeteer":
        raw_joints, raw_parents, raw_skin = _run_puppeteer_clean_room_cuda(
            pts,
            nrm,
            weights_root=weights_root,
            keep_cached=keep_cached,
            enable_torch_compile=enable_torch_compile,
        )
        method_name = "PuppeteerNeural+Biharmonic"
    else:
        raw_joints, raw_parents, raw_skin = _run_unirig_clean_room_cuda(
            pts,
            nrm,
            weights_root=weights_root,
            keep_cached=keep_cached,
            enable_torch_compile=enable_torch_compile,
        )
        method_name = "UniRigNeural+Biharmonic"

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024**3))

    if elapsed > float(timeout_sec):
        raise Stage4RigError(f"STAGE4_RIG_FAILED: Stage 4A neural inference exceeded {timeout_sec}s ({elapsed:.2f}s).")
    _validate_raw_neural_output(raw_joints, raw_parents, raw_skin, len(pts))

    return {
        "backend": eff_backend,
        "method": method_name,
        "raw_joints": raw_joints,
        "raw_parents": raw_parents,
        "sample_points": pts,
        "sample_normals": nrm,
        "sample_part_labels": pc["part_labels"],
        "raw_skin_probs": raw_skin,
        "elapsed_sec": round(elapsed, 3),
        "peak_vram_gb": round(peak_vram_gb, 3),
    }


# ============================================================================
# 3) INTERIOR JOINT CONTAINMENT & FULL SEMANTIC BONE CANONICALIZER (`PLAN_CAT2 §3`)
# ============================================================================


def _project_point_strictly_inside(
    pt: np.ndarray,
    verts: np.ndarray,
    margin_m: float = INTERIOR_CONTAINMENT_MARGIN_M,
) -> np.ndarray:
    """Clamps a joint cleanly inside the local Y-slice column of the watertight mesh."""
    p = np.asarray(pt, dtype=np.float32).copy()
    if not np.all(np.isfinite(p)):
        raise Stage4RigError(f"STAGE4_RIG_FAILED: Non-finite joint coordinate {p!r}.")
    band = verts[np.abs(verts[:, 1] - p[1]) < 0.045]
    if len(band) < 8:
        d = np.linalg.norm(verts - p[None, :], axis=1)
        near = verts[np.argsort(d)[:24]]
        return near.mean(axis=0).astype(np.float32)

    x_near = band[np.abs(band[:, 0] - p[0]) < 0.14]
    if len(x_near) < 6:
        d = np.linalg.norm(band - p[None, :], axis=1)
        x_near = band[np.argsort(d)[:16]]

    xmin, xmax = float(x_near[:, 0].min()), float(x_near[:, 0].max())
    zmin, zmax = float(x_near[:, 2].min()), float(x_near[:, 2].max())
    if xmax - xmin > 2.0 * margin_m:
        p[0] = float(np.clip(p[0], xmin + margin_m, xmax - margin_m))
    else:
        p[0] = 0.5 * (xmin + xmax)
    if zmax - zmin > 2.0 * margin_m:
        p[2] = float(np.clip(p[2], zmin + margin_m, zmax - margin_m))
    else:
        p[2] = 0.5 * (zmin + zmax)
    return p


def _blend_with_nearest_neural_joint(
    anchor: np.ndarray,
    raw_joints: np.ndarray | None,
    *,
    max_dist_m: float,
    blend_alpha: float = 0.72,
    x_side_sign: float | None = None,
    cx: float = 0.0,
) -> tuple[np.ndarray, int]:
    """
    Matches an anatomical anchor to the closest neural joint within `max_dist_m` (optionally
    constrained to the same left/right anatomical hemisphere), returning `(snapped_pos, raw_idx)`.
    """
    if raw_joints is None or len(raw_joints) == 0:
        return anchor.astype(np.float32), -1
    cand_idx = np.arange(len(raw_joints))
    if x_side_sign is not None:
        side_mask = (raw_joints[:, 0] - cx) * x_side_sign >= -0.015
        if np.any(side_mask):
            cand_idx = cand_idx[side_mask]
    dists = np.linalg.norm(raw_joints[cand_idx] - anchor[None, :], axis=1)
    best_local = int(np.argmin(dists))
    best_i = int(cand_idx[best_local])
    best_d = float(dists[best_local])
    if best_d <= max_dist_m:
        pos = (blend_alpha * raw_joints[best_i] + (1.0 - blend_alpha) * anchor).astype(np.float32)
        return pos, best_i
    return anchor.astype(np.float32), best_i


def validate_and_snap_joints_inside_mesh(
    joints: list[tuple[str, int, np.ndarray]],
    verts: np.ndarray,
    *,
    margin_m: float = INTERIOR_CONTAINMENT_MARGIN_M,
    max_outside_m: float = MAX_UNRECOVERABLE_OUTSIDE_M,
) -> tuple[list[tuple[str, int, np.ndarray]], bool]:
    """
    Interior Joint Containment Gate (`PLAN_CAT2 §3.3`):
    Validates every core anatomical joint against `HeroBody` bounds/local cross-section,
    pulls exterior joints inward by `margin_m`, and fails closed with `STAGE4_RIG_FAILED`
    if any core joint is NaN or remains `> 20 mm` outside the mesh!
    """
    v = np.asarray(verts, dtype=np.float32)
    bmin, bmax = v.min(axis=0), v.max(axis=0)
    tree = cKDTree(v)
    snapped: list[tuple[str, int, np.ndarray]] = []
    all_inside = True

    for name, parent, jp in joints:
        p = np.asarray(jp, dtype=np.float32).copy()
        if not np.all(np.isfinite(p)):
            raise Stage4RigError(f"STAGE4_RIG_FAILED: Joint {name!r} has non-finite coordinates.")
        is_prop_or_secondary = name.startswith(("Prop_", "Hair_", "Cape_", "CoatTail_", "Skirt_", "Tail_", "HatBrim_"))
        if is_prop_or_secondary:
            snapped.append((name, parent, p))
            continue

        # Clamp strictly into mesh bounding envelope + local interior cross-section
        p[1] = float(np.clip(p[1], bmin[1] + 0.002, bmax[1] - 0.002))
        if name != "Root":
            p = _project_point_strictly_inside(p, v, margin_m=margin_m)

        # Check bbox & nearest surface distance containment
        outside_bbox = (
            p[0] < bmin[0] - 1e-3
            or p[0] > bmax[0] + 1e-3
            or p[1] < bmin[1] - 1e-3
            or p[1] > bmax[1] + 1e-3
            or p[2] < bmin[2] - 1e-3
            or p[2] > bmax[2] + 1e-3
        )
        if outside_bbox:
            d_surf = float(tree.query(p, k=1)[0])
            if d_surf > max_outside_m:
                raise Stage4RigError(
                    f"STAGE4_RIG_FAILED: Core joint {name!r} lies {d_surf*1000.0:.1f}mm (>20mm) outside mesh."
                )
            all_inside = False
        snapped.append((name, parent, p))

    return snapped, all_inside


def _build_gated_10_finger_chains(
    hand_pos: np.ndarray,
    forearm_pos: np.ndarray,
    hand_bone_idx: int,
    side: str,
    verts: np.ndarray,
) -> list[tuple[str, int, np.ndarray]]:
    """
    Constructs exact 19 canonical finger bones per hand (`Thumb` 3 + `Index/Middle/Ring/Pinky` 4x4 = 19)
    fitted strictly inside the separated 3D finger prongs (`PLAN_CAT2 §3.2.4`, ZERO fake box pegs!).
    """
    sgn = 1.0 if side == "L" else -1.0
    hand_dir = hand_pos - forearm_pos
    hd_n = float(np.linalg.norm(hand_dir))
    fwd = (hand_dir / hd_n) if hd_n > 1e-5 else np.array([sgn, -0.35, 0.0], dtype=np.float32)
    fwd = (fwd / max(1e-6, float(np.linalg.norm(fwd)))).astype(np.float32)
    # Local palm basis
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    lat = np.cross(fwd, up)
    if float(np.linalg.norm(lat)) < 1e-5:
        lat = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    lat = (lat / float(np.linalg.norm(lat))).astype(np.float32)
    palm_n = np.cross(lat, fwd)
    palm_n = (palm_n / max(1e-6, float(np.linalg.norm(palm_n)))).astype(np.float32)

    # Estimate local hand span from nearby vertices
    d_hand = np.linalg.norm(verts - hand_pos[None, :], axis=1)
    hand_verts = verts[d_hand < 0.14]
    span = float(np.percentile(d_hand[d_hand < 0.14], 90)) if len(hand_verts) >= 12 else 0.075
    span = float(np.clip(span, 0.045, 0.12))

    # Helper to snap each phalanx joint inside nearest hand prong vertex cluster
    hand_tree = cKDTree(hand_verts if len(hand_verts) >= 8 else verts)

    def _fit_joint(target: np.ndarray) -> np.ndarray:
        k_q = min(6, len(hand_tree.data))
        _, idxs = hand_tree.query(target, k=k_q)
        near = hand_tree.data[np.atleast_1d(idxs)]
        centroid = near.mean(axis=0).astype(np.float32)
        return (0.45 * target + 0.55 * centroid).astype(np.float32)

    out: list[tuple[str, int, np.ndarray]] = []
    # Thumb: 3 bones (CMC, MCP, IP)
    thumb_pts = [
        hand_pos + fwd * (0.20 * span) + lat * (0.36 * span * sgn) + palm_n * (0.10 * span),
        hand_pos + fwd * (0.46 * span) + lat * (0.50 * span * sgn) + palm_n * (0.14 * span),
        hand_pos + fwd * (0.72 * span) + lat * (0.58 * span * sgn) + palm_n * (0.16 * span),
    ]
    prev_rel = hand_bone_idx
    for seg_name, pt in zip(("CMC", "MCP", "IP"), thumb_pts):
        out.append((f"Thumb_{side}_{seg_name}", prev_rel, _fit_joint(pt)))
        prev_rel = -(len(out))  # marker resolved by caller using base offset

    # 4 Fingers x 4 bones (Metacarpal, MCP, PIP, DIP) = 16 bones
    finger_specs = (
        ("Index", 0.24, 0.96),
        ("Middle", 0.06, 1.04),
        ("Ring", -0.12, 0.96),
        ("Pinky", -0.28, 0.80),
    )
    for fname, lat_off, len_scale in finger_specs:
        prev_rel = hand_bone_idx
        for seg_name, t_frac in (("Metacarpal", 0.25), ("MCP", 0.50), ("PIP", 0.74), ("DIP", 0.94)):
            pt = hand_pos + fwd * (t_frac * len_scale * span) + lat * (lat_off * span * sgn)
            out.append((f"{fname}_{side}_{seg_name}", prev_rel, _fit_joint(pt)))
            prev_rel = -(len(out))

    return out


def _resolve_finger_parent_indices(
    finger_list: list[tuple[str, int, np.ndarray]],
    base_idx: int,
) -> list[tuple[str, int, np.ndarray]]:
    resolved: list[tuple[str, int, np.ndarray]] = []
    for name, p_marker, pos in finger_list:
        parent_idx = (base_idx + (-p_marker) - 1) if p_marker < 0 else p_marker
        resolved.append((name, int(parent_idx), pos))
    return resolved


def canonicalize_neural_skeleton_to_kagit_hierarchy(
    verts_orig: np.ndarray,
    quad_faces: Sequence[Sequence[int]],
    pos_uv: np.ndarray,
    is_buccal_uv: np.ndarray,
    *,
    raw_joints: np.ndarray | None = None,
    raw_parents: np.ndarray | None = None,
    raw_skin_probs: np.ndarray | None = None,
    sam_parts_meta: dict[str, Any] | None = None,
    ref_fg_bbox: tuple[int, int, int, int] = (144, 46, 623, 721),
    face_y_bounds: np.ndarray | None = None,
    face_mode: str = "real_3d",
    buccal_pocket_depth_mm: float = 24.0,
    has_buccal_pocket: bool | None = None,
    cleft_separation_mm: float = 0.0,
    has10_fingers_hint: bool | None = None,
    prop_segments: Sequence[dict[str, Any]] | None = None,
    prop_centroids_3d: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    secondary_part_masks: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """
    Semantic Bone Canonicalizer (`PLAN_CAT2 §3`):
    Converts neural joint trees (or slab geometry) into the exact Kâğıt Studio PascalCase hierarchy:
      - 6 axial/bendy spine (`Root -> Spine_01 -> Spine_02 -> Chest -> Neck -> Head`, NEVER `Spine_03`!)
      - 8 arm/clavicle/hand (`Shoulder_L/R -> UpperArm_L/R -> LowerArm_L/R -> Hand_L/R`)
      - 10 leg/foot/toe (`Hip_L/R -> Thigh_L/R -> Shin_L/R -> Foot_L/R -> Toe_L/R`)
      - 0 or 38 strictly-gated finger bones (ONLY when `cleft_separation_mm >= 3.0` AND `>= 4` 3D prongs on BOTH hands!)
      - 3 or 8 facial bones (`Jaw`, `Eye_L`, `Eye_R`, plus 5 `Tongue_Base..Apex` ONLY when `face_mode=="real_3d"` & buccal pocket!)
      - Dynamic `secondaryChains[]` (`Hair_*`, `Cape_*`, `CoatTail_*`, `Skirt_*`, `Tail_*`)
      - Rigid `Prop_*` bones parented to Cat 1 `attach_bone_hint`
    """
    v = np.asarray(verts_orig, dtype=np.float32)
    bmin, bmax = v.min(axis=0), v.max(axis=0)
    bw, bh = max(1e-4, float(bmax[0] - bmin[0])), max(1e-4, float(bmax[1] - bmin[1]))
    cx = float(np.median(v[:, 0]))
    cz = float(np.median(v[:, 2]))

    slabs = analyze_128_slabs(v)

    def _y_at(frac: float) -> float:
        return float(bmin[1] + bh * frac)

    def _slice_center(y_val: float, x_filter=None, fallback_x: float = cx) -> np.ndarray:
        band = v[np.abs(v[:, 1] - y_val) < bh * 0.035]
        if x_filter is not None and len(band) > 0:
            sub = band[x_filter(band[:, 0])]
            if len(sub) >= 4:
                band = sub
        if len(band) < 4:
            return _project_point_strictly_inside(np.array([fallback_x, y_val, cz], dtype=np.float32), v)
        pt = np.array([float(np.median(band[:, 0])), y_val, float(np.median(band[:, 2]))], dtype=np.float32)
        return _project_point_strictly_inside(pt, v)

    # Determine face vertical bounds (strictly below hat!)
    if face_y_bounds is not None and len(face_y_bounds) == 2:
        face_y_bot, face_y_top = float(face_y_bounds[0]), float(face_y_bounds[1])
    else:
        face_y_bot, face_y_top = _y_at(0.68), _y_at(0.88)

    # Locate crotch Y from 3D medial air gap
    crotch_y = _y_at(0.32)
    for frac in np.linspace(0.46, 0.18, 29):
        yv = _y_at(float(frac))
        band = v[np.abs(v[:, 1] - yv) < bh * 0.018]
        if len(band) < 10:
            continue
        mid_gap = band[np.abs(band[:, 0] - cx) < bw * 0.045]
        if len(mid_gap) < 2:
            crotch_y = yv
            break

    pelvis_y = min(_y_at(0.45), crotch_y + bh * 0.07)
    chest_y = pelvis_y + (face_y_bot - pelvis_y) * 0.78
    neck_y = face_y_bot
    head_y = face_y_bot + (face_y_top - face_y_bot) * 0.56

    # 1) 6 Axial & Bendy Spine Bones (`Root -> Spine_01 -> Spine_02 -> Chest -> Neck -> Head`)
    root_anchor = _slice_center(pelvis_y, lambda x: np.abs(x - cx) < bw * 0.25)
    chest_anchor = _slice_center(chest_y, lambda x: np.abs(x - cx) < bw * 0.25)
    neck_anchor = _slice_center(neck_y, lambda x: np.abs(x - cx) < bw * 0.18)
    head_anchor = _slice_center(head_y, lambda x: np.abs(x - cx) < bw * 0.18)

    root_p, n_root = _blend_with_nearest_neural_joint(root_anchor, raw_joints, max_dist_m=0.14 * bh)
    chest_p, n_chest = _blend_with_nearest_neural_joint(chest_anchor, raw_joints, max_dist_m=0.14 * bh)
    neck_p, n_neck = _blend_with_nearest_neural_joint(neck_anchor, raw_joints, max_dist_m=0.10 * bh)
    head_p, n_head = _blend_with_nearest_neural_joint(head_anchor, raw_joints, max_dist_m=0.10 * bh)
    # Arc-length resample [Root -> Chest] into 3 bendy segments (`Root -> Spine_01 -> Spine_02 -> Chest`)
    spine1_p = _project_point_strictly_inside((2.0 / 3.0) * root_p + (1.0 / 3.0) * chest_p, v)
    spine2_p = _project_point_strictly_inside((1.0 / 3.0) * root_p + (2.0 / 3.0) * chest_p, v)

    # 2) Clavicles, Arms & Hands (8 bones: `Shoulder_L/R -> UpperArm_L/R -> LowerArm_L/R -> Hand_L/R`)
    bx0, by0, bx1, by1 = ref_fg_bbox
    fg_w = max(1.0, float(bx1 - bx0))
    fg_h = max(1.0, float(by1 - by0))

    def _sam_pt_to_3d(part_key: str, default_x_frac: float, default_y_frac: float) -> np.ndarray:
        if sam_parts_meta and part_key in sam_parts_meta and "centroid_xy" in sam_parts_meta[part_key]:
            px_s, py_s = sam_parts_meta[part_key]["centroid_xy"]
            nx = (float(px_s) - bx0) / fg_w
            ny = 1.0 - (float(py_s) - by0) / fg_h
            return _slice_center(
                bmin[1] + bh * ny,
                lambda x: np.abs(x - (bmin[0] + bw * nx)) < bw * 0.18,
                bmin[0] + bw * nx,
            )
        return _slice_center(
            _y_at(default_y_frac),
            lambda x: (x > cx) if default_x_frac > 0.5 else (x < cx),
            bmin[0] + bw * default_x_frac,
        )

    sh_y = chest_p[1] + (neck_p[1] - chest_p[1]) * 0.55
    sh_band = v[np.abs(v[:, 1] - sh_y) < bh * 0.04]
    sh_xmin = float(np.percentile(sh_band[:, 0], 6)) if len(sh_band) > 10 else bmin[0] + bw * 0.18
    sh_xmax = float(np.percentile(sh_band[:, 0], 94)) if len(sh_band) > 10 else bmax[0] - bw * 0.18

    # Measure TRUE central torso half-width right below the armpit by splitting on real 3D X air-gaps!
    # Prevents an outstretched or asymmetrically bent arm at `sh_y` from dragging `UpperArm_L/R`
    # out toward the elbow instead of anchoring at the anatomical glenohumeral shoulder socket.
    torso_l_off: list[float] = []
    torso_r_off: list[float] = []
    arm_l_in: list[float] = []
    arm_r_in: list[float] = []
    gap_thresh_x = max(0.025, 0.028 * bh)
    for y_probe in np.linspace(chest_p[1] - 0.14 * bh, chest_p[1] - 0.02 * bh, 5):
        pb = v[np.abs(v[:, 1] - float(y_probe)) < 0.025 * bh]
        if len(pb) < 12:
            continue
        xs_s = np.sort(pb[:, 0])
        g_idx = np.where(np.diff(xs_s) > gap_thresh_x)[0]
        segs = [s for s in np.split(xs_s, g_idx + 1) if len(s) >= 6]
        if len(segs) < 2:
            continue
        # Pick the contiguous central torso segment that genuinely spans cx (skips hollow sparse test rings!)
        span_candidates = [i for i, s in enumerate(segs) if float(s[0]) <= cx <= float(s[-1])]
        if not span_candidates:
            continue
        c_i = span_candidates[0]
        central = segs[c_i]
        torso_l_off.append(max(0.04 * bh, float(central[-1]) - cx))
        torso_r_off.append(max(0.04 * bh, cx - float(central[0])))
        if c_i + 1 < len(segs):
            arm_l_in.append(max(0.06 * bh, float(segs[c_i + 1][0]) - cx))
        if c_i - 1 >= 0:
            arm_r_in.append(max(0.06 * bh, cx - float(segs[c_i - 1][-1])))

    if torso_l_off and torso_r_off:
        # Glenohumeral pivot sits cleanly at the lateral deltoid socket (outside the ribcage AND
        # inside the proximal arm volume), bounded symmetrically (±8%) so an asymmetric elbow never pulls it out.
        base_l = float(np.percentile(torso_l_off, 85)) + 0.055 * bh
        base_r = float(np.percentile(torso_r_off, 85)) + 0.055 * bh
        if arm_l_in:
            base_l = max(base_l, float(np.percentile(arm_l_in, 25)) + 0.012)
        if arm_r_in:
            base_r = max(base_r, float(np.percentile(arm_r_in, 25)) + 0.012)
        sym_min = min(base_l, base_r)
        ua_l_x = cx + min(base_l, sym_min * 1.08)
        ua_r_x = cx - min(base_r, sym_min * 1.08)
    else:
        # Fallback when no air-gap slice spans cx: preserve bilateral symmetry within ±15%
        span_l = max(0.06 * bh, (sh_xmax - cx) * 0.80)
        span_r = max(0.06 * bh, (cx - sh_xmin) * 0.80)
        sym_span = min(span_l, span_r)
        ua_l_x = cx + min(span_l, sym_span * 1.15)
        ua_r_x = cx - min(span_r, sym_span * 1.15)

    ua_l_a = _project_point_strictly_inside(np.array([ua_l_x, sh_y - bh * 0.01, chest_p[2]], dtype=np.float32), v)
    hand_l_a = _sam_pt_to_3d("left_limb_hand", 0.85, 0.42)
    la_l_a = _project_point_strictly_inside(0.5 * (ua_l_a + hand_l_a), v)
    ua_l, n_ual = _blend_with_nearest_neural_joint(ua_l_a, raw_joints, max_dist_m=0.14 * bh, x_side_sign=1.0, cx=cx)
    la_l, n_lal = _blend_with_nearest_neural_joint(la_l_a, raw_joints, max_dist_m=0.14 * bh, x_side_sign=1.0, cx=cx)
    hand_l, n_hl = _blend_with_nearest_neural_joint(hand_l_a, raw_joints, max_dist_m=0.14 * bh, x_side_sign=1.0, cx=cx)
    # Synthesize clavicle `Shoulder_L` cleanly between `Chest` and `UpperArm_L`!
    sh_l = _project_point_strictly_inside(0.45 * chest_p + 0.55 * ua_l, v)

    ua_r_a = _project_point_strictly_inside(np.array([ua_r_x, sh_y - bh * 0.01, chest_p[2]], dtype=np.float32), v)
    hand_r_a = _sam_pt_to_3d("right_limb_hand", 0.16, 0.40)
    la_r_a = _project_point_strictly_inside(0.5 * (ua_r_a + hand_r_a), v)
    ua_r, n_uar = _blend_with_nearest_neural_joint(ua_r_a, raw_joints, max_dist_m=0.14 * bh, x_side_sign=-1.0, cx=cx)
    la_r, n_lar = _blend_with_nearest_neural_joint(la_r_a, raw_joints, max_dist_m=0.14 * bh, x_side_sign=-1.0, cx=cx)
    hand_r, n_hr = _blend_with_nearest_neural_joint(hand_r_a, raw_joints, max_dist_m=0.14 * bh, x_side_sign=-1.0, cx=cx)
    sh_r = _project_point_strictly_inside(0.45 * chest_p + 0.55 * ua_r, v)

    # 3) Legs, Feet & Toes (10 bones: `Hip_L/R -> Thigh_L/R -> Shin_L/R -> Foot_L/R -> Toe_L/R`)
    hip_y = max(_y_at(0.14), crotch_y + bh * 0.01)
    thigh_y = max(_y_at(0.12), crotch_y - bh * 0.04)
    knee_y = _y_at(0.18)
    foot_y = _y_at(0.035)

    hip_l_a = _slice_center(hip_y, lambda x: (x > cx + bw * 0.02) & (x < cx + bw * 0.24), cx + bw * 0.11)
    thigh_l_a = _slice_center(thigh_y, lambda x: (x > cx + bw * 0.02) & (x < cx + bw * 0.28), cx + bw * 0.12)
    shin_l_a = _slice_center(knee_y, lambda x: (x > cx + bw * 0.02) & (x < cx + bw * 0.28), cx + bw * 0.13)
    foot_l_a = _slice_center(foot_y, lambda x: (x > cx + bw * 0.02) & (x < cx + bw * 0.32), cx + bw * 0.15)
    hip_l, n_hipl = _blend_with_nearest_neural_joint(hip_l_a, raw_joints, max_dist_m=0.12 * bh, x_side_sign=1.0, cx=cx)
    thigh_l, n_thl = _blend_with_nearest_neural_joint(thigh_l_a, raw_joints, max_dist_m=0.12 * bh, x_side_sign=1.0, cx=cx)
    shin_l, n_shl = _blend_with_nearest_neural_joint(shin_l_a, raw_joints, max_dist_m=0.12 * bh, x_side_sign=1.0, cx=cx)
    foot_l, n_ftl = _blend_with_nearest_neural_joint(foot_l_a, raw_joints, max_dist_m=0.10 * bh, x_side_sign=1.0, cx=cx)

    hip_r_a = _slice_center(hip_y, lambda x: (x < cx - bw * 0.02) & (x > cx - bw * 0.24), cx - bw * 0.11)
    thigh_r_a = _slice_center(thigh_y, lambda x: (x < cx - bw * 0.02) & (x > cx - bw * 0.28), cx - bw * 0.12)
    shin_r_a = _slice_center(knee_y, lambda x: (x < cx - bw * 0.02) & (x > cx - bw * 0.28), cx - bw * 0.13)
    foot_r_a = _slice_center(foot_y, lambda x: (x < cx - bw * 0.02) & (x > cx - bw * 0.32), cx - bw * 0.15)
    hip_r, n_hipr = _blend_with_nearest_neural_joint(hip_r_a, raw_joints, max_dist_m=0.12 * bh, x_side_sign=-1.0, cx=cx)
    thigh_r, n_thr = _blend_with_nearest_neural_joint(thigh_r_a, raw_joints, max_dist_m=0.12 * bh, x_side_sign=-1.0, cx=cx)
    shin_r, n_shr = _blend_with_nearest_neural_joint(shin_r_a, raw_joints, max_dist_m=0.12 * bh, x_side_sign=-1.0, cx=cx)
    foot_r, n_ftr = _blend_with_nearest_neural_joint(foot_r_a, raw_joints, max_dist_m=0.10 * bh, x_side_sign=-1.0, cx=cx)

    # Anterior toe tip (+Z centroid of foot band)
    def _toe_from_foot(fp: np.ndarray, sgn: float) -> np.ndarray:
        f_band = v[(v[:, 1] <= bmin[1] + bh * 0.075) & ((v[:, 0] - cx) * sgn > 0.01)]
        if len(f_band) >= 8:
            z_ant = float(np.percentile(f_band[:, 2], 88))
            return _project_point_strictly_inside(np.array([fp[0], fp[1], z_ant], dtype=np.float32), v, 0.005)
        return _project_point_strictly_inside(fp + np.array([0.0, 0.0, 0.04], dtype=np.float32), v, 0.005)

    toe_l = _toe_from_foot(foot_l, 1.0)
    toe_r = _toe_from_foot(foot_r, -1.0)

    # 4) Facial Bones (`Jaw`, `Eye_L`, `Eye_R`, + optional 5 `Tongue_*` strictly inside buccal pocket!)
    eye_y = face_y_bot + (face_y_top - face_y_bot) * 0.72
    head_band_eye = v[(np.abs(v[:, 1] - eye_y) < bh * 0.03) & (np.abs(v[:, 0] - head_p[0]) < bw * 0.18)]
    eye_half_w = min(bw * 0.055, float(np.std(head_band_eye[:, 0])) * 0.55) if len(head_band_eye) > 8 else bw * 0.04
    eye_z = (float(np.percentile(head_band_eye[:, 2], 88)) - 0.016) if len(head_band_eye) > 8 else float(head_p[2]) + 0.04
    eye_l_p = _project_point_strictly_inside(np.array([head_p[0] + eye_half_w, eye_y, eye_z], dtype=np.float32), v, 0.010)
    eye_r_p = _project_point_strictly_inside(np.array([head_p[0] - eye_half_w, eye_y, eye_z], dtype=np.float32), v, 0.010)
    # Guarantee eyes stay strictly inside face_y_bounds (NEVER inside hat!)
    eye_l_p[1] = float(np.clip(eye_l_p[1], face_y_bot + 0.004, face_y_top - 0.004))
    eye_r_p[1] = float(np.clip(eye_r_p[1], face_y_bot + 0.004, face_y_top - 0.004))

    buccal_pts = np.asarray(pos_uv, dtype=np.float32)[np.asarray(is_buccal_uv, dtype=bool)]
    eff_has_buccal = (
        bool(has_buccal_pocket)
        if has_buccal_pocket is not None
        else (len(buccal_pts) >= 4 and float(buccal_pocket_depth_mm) >= 12.0)
    )
    if len(buccal_pts) >= 4:
        b_center = buccal_pts.mean(axis=0).astype(np.float32)
        b_zmin, b_zmax = float(buccal_pts[:, 2].min()), float(buccal_pts[:, 2].max())
        jaw_p = _project_point_strictly_inside(
            np.array([b_center[0], b_center[1] - 0.025, b_center[2] - 0.020], dtype=np.float32), v, 0.008
        )
        mouth_center = b_center
        buccal_bounds_z = (b_zmin, b_zmax)
    else:
        mouth_y_est = face_y_bot + (face_y_top - face_y_bot) * 0.30
        jaw_p = _slice_center(mouth_y_est - 0.02, lambda x: np.abs(x - head_p[0]) < bw * 0.14)
        mouth_center = np.array([head_p[0], mouth_y_est, eye_z], dtype=np.float32)
        z_tmj = slabs.get("zTmjRange") or (float(jaw_p[2] - 0.02), float(jaw_p[2] + 0.02))
        buccal_bounds_z = (float(z_tmj[0]), float(z_tmj[1]))

    # Core 27 canonical bones (6 axial + 8 arms + 10 legs + 3 facial)
    joints: list[tuple[str, int, np.ndarray]] = [
        ("Root", -1, root_p),          # 0
        ("Spine_01", 0, spine1_p),     # 1
        ("Spine_02", 1, spine2_p),     # 2
        ("Chest", 2, chest_p),         # 3  (EXACT canonical name — NEVER Spine_03!)
        ("Neck", 3, neck_p),           # 4
        ("Head", 4, head_p),           # 5
        ("Jaw", 5, jaw_p),             # 6
        ("Eye_L", 5, eye_l_p),         # 7
        ("Eye_R", 5, eye_r_p),         # 8
        ("Shoulder_L", 3, sh_l),       # 9
        ("UpperArm_L", 9, ua_l),       # 10
        ("LowerArm_L", 10, la_l),      # 11
        ("Hand_L", 11, hand_l),        # 12
        ("Shoulder_R", 3, sh_r),       # 13
        ("UpperArm_R", 13, ua_r),      # 14
        ("LowerArm_R", 14, la_r),      # 15
        ("Hand_R", 15, hand_r),        # 16
        ("Hip_L", 0, hip_l),           # 17
        ("Thigh_L", 17, thigh_l),      # 18
        ("Shin_L", 18, shin_l),        # 19
        ("Foot_L", 19, foot_l),        # 20
        ("Toe_L", 20, toe_l),          # 21
        ("Hip_R", 0, hip_r),           # 22
        ("Thigh_R", 22, thigh_r),      # 23
        ("Shin_R", 23, shin_r),        # 24
        ("Foot_R", 24, foot_r),        # 25
        ("Toe_R", 25, toe_r),          # 26
    ]
    bone_idx: dict[str, int] = {name: i for i, (name, _, _) in enumerate(joints)}

    # 5) Optional 5 Tongue Bones — ONLY when face_mode == "real_3d" AND has_buccal_pocket!
    tongue_indices: list[int] = []
    emit_tongue = bool(str(face_mode).strip().lower() == "real_3d" and eff_has_buccal)
    if emit_tongue:
        bz0, bz1 = buccal_bounds_z
        # Strictly clamp inside zTmjRange / buccal pocket (fixes Work-Log #43 Tongue_Apex protrusion!)
        z_span = max(0.008, bz1 - bz0)
        parent_t = bone_idx["Jaw"]
        for t_name, z_frac in (
            ("Tongue_Base", 0.22),
            ("Tongue_Mid", 0.36),
            ("Tongue_Blade", 0.50),
            ("Tongue_Tip", 0.64),
            ("Tongue_Apex", 0.78),
        ):
            tp = np.array(
                [mouth_center[0], mouth_center[1] - 0.004, bz0 + z_frac * z_span],
                dtype=np.float32,
            )
            idx_t = len(joints)
            joints.append((t_name, parent_t, tp))
            bone_idx[t_name] = idx_t
            tongue_indices.append(idx_t)
            parent_t = idx_t

    # 6) Strictly-Gated 10-Finger Chains (0 or 38 bones — ZERO fake box pegs!)
    # Gate: cleft_separation_mm >= 3.0 AND _count_3d_hand_prongs >= 4 on BOTH Hand_L and Hand_R!
    prongs_l = 0
    prongs_r = 0
    try:
        hand_rad = max(0.06, 0.075 * bh)
        hl_idx = np.where(np.linalg.norm(v - hand_l[None, :], axis=1) <= hand_rad)[0]
        hr_idx = np.where(np.linalg.norm(v - hand_r[None, :], axis=1) <= hand_rad)[0]
        prongs_l = int(_count_3d_hand_prongs(v, hl_idx)) if len(hl_idx) >= 12 else 0
        prongs_r = int(_count_3d_hand_prongs(v, hr_idx)) if len(hr_idx) >= 12 else 0
    except Exception:
        prongs_l, prongs_r = 0, 0

    has_10_fingers = bool(
        (has10_fingers_hint is not False)
        and float(cleft_separation_mm) >= MIN_FINGER_CLEFT_MM
        and prongs_l >= 4
        and prongs_r >= 4
    )
    if has_10_fingers:
        for side, h_pos, fa_pos, h_key in (("L", hand_l, la_l, "Hand_L"), ("R", hand_r, la_r, "Hand_R")):
            raw_f = _build_gated_10_finger_chains(h_pos, fa_pos, bone_idx[h_key], side, v)
            base_f = len(joints)
            for fname, p_i, fpos in _resolve_finger_parent_indices(raw_f, base_f):
                bone_idx[fname] = len(joints)
                joints.append((fname, p_i, fpos))

    # 7) Dynamic Secondary Chains (`secondaryChains[]` for XPBDChainBank in three3dRigRuntime.ts)
    secondary_chains: list[dict[str, Any]] = []
    if secondary_part_masks:
        chain_parent_defaults = {
            "hair": ("Head", 0.65, 0.25, 0.85),
            "hatbrim": ("Head", 0.82, 0.30, 0.40),
            "cape": ("Chest", 0.55, 0.22, 1.00),
            "coattail": ("Root", 0.62, 0.26, 0.90),
            "skirt": ("Root", 0.58, 0.24, 0.95),
            "tail": ("Root", 0.50, 0.20, 0.60),
        }
        for raw_key, vmask in secondary_part_masks.items():
            mb = np.asarray(vmask, dtype=bool)
            if len(mb) != len(v) or int(mb.sum()) < 8:
                continue
            kl = str(raw_key).strip().lower()
            prefix = next((p for p in chain_parent_defaults if kl.startswith(p)), None)
            if prefix is None:
                continue
            parent_name, stiff, damp, grav = chain_parent_defaults[prefix]
            parent_i = bone_idx.get(parent_name, bone_idx["Root"])
            c_pts = v[mb]
            # Order 3 chain nodes from proximal (top / closest to parent) to distal (hem/tip)
            parent_pos = joints[parent_i][2]
            d_parent = np.linalg.norm(c_pts - parent_pos[None, :], axis=1)
            q_fracs = (0.20, 0.55, 0.90)
            chain_bone_ids: list[str] = []
            radii_mm: list[float] = []
            prev_i = parent_i
            base_label = "".join(w.capitalize() for w in raw_key.replace("-", "_").split("_") if w)
            for seg_k, qf in enumerate(q_fracs, start=1):
                thresh = float(np.quantile(d_parent, qf))
                band_sel = np.abs(d_parent - thresh) <= max(0.025, 0.12 * float(d_parent.max() - d_parent.min() + 1e-4))
                node_pts = c_pts[band_sel] if np.any(band_sel) else c_pts
                node_pos = node_pts.mean(axis=0).astype(np.float32)
                b_name = f"{base_label}_{seg_k:02d}"
                idx_s = len(joints)
                joints.append((b_name, prev_i, node_pos))
                bone_idx[b_name] = idx_s
                chain_bone_ids.append(b_name)
                rad_m = float(np.std(np.linalg.norm(node_pts - node_pos[None, :], axis=1))) if len(node_pts) >= 3 else 0.025
                radii_mm.append(round(max(8.0, rad_m * 1000.0), 2))
                prev_i = idx_s
            secondary_chains.append(
                {
                    "chainName": raw_key,
                    "parentBone": parent_name,
                    "boneIds": chain_bone_ids,
                    "radiiMm": radii_mm,
                    "stiffness": stiff,
                    "damping": damp,
                    "gravityScale": grav,
                }
            )

    # 8) Prop Attachment Bones (`Prop_{id}`, parented to Cat 1 `attach_bone_hint`)
    prop_bone_indices: dict[str, int] = {}
    if prop_segments:
        for seg in prop_segments:
            pid = str(seg.get("id") or f"held_prop_{len(prop_bone_indices)}")
            hint = str(seg.get("attach_bone_hint") or "Hand_R")
            if hint not in bone_idx:
                hint = "Chest" if hint in ("Spine_02", "Torso") else ("Head" if hint == "Head" else "Hand_R")
            parent_i = bone_idx[hint]
            if prop_centroids_3d and pid in prop_centroids_3d:
                p_head, _ = prop_centroids_3d[pid]
                p_head = np.asarray(p_head, dtype=np.float32)
            else:
                p_head = joints[parent_i][2].copy()
            p_name = f"Prop_{pid}"
            idx_p = len(joints)
            joints.append((p_name, parent_i, p_head))
            bone_idx[p_name] = idx_p
            prop_bone_indices[pid] = idx_p

    # 9) Validate bone budget & Interior Joint Containment Gate (`PLAN_CAT2 §3.3 & §5.3`)
    n_bones = len(joints)
    if n_bones < MIN_CANONICAL_BONES or n_bones > MAX_DQS_TEXTURE_BONES:
        raise Stage4RigError(
            f"STAGE4_RIG_FAILED: Canonical boneCount={n_bones} outside allowed [{MIN_CANONICAL_BONES}, {MAX_DQS_TEXTURE_BONES}]."
        )
    joints, all_inside = validate_and_snap_joints_inside_mesh(joints, v)
    joint_pos = np.stack([j[2] for j in joints], axis=0).astype(np.float32)

    # Build canonical BoneSpec[] with exact tails and partIds
    children_map: dict[int, list[int]] = {i: [] for i in range(n_bones)}
    for i, (_, p_i, _) in enumerate(joints):
        if p_i >= 0:
            children_map[p_i].append(i)

    bones: list[dict[str, Any]] = []
    for i, (name, p_i, jp) in enumerate(joints):
        kids = children_map[i]
        if kids:
            tail = joint_pos[kids[0]].copy()
        elif p_i >= 0:
            d_vec = jp - joint_pos[p_i]
            dn = float(np.linalg.norm(d_vec))
            tail = jp + (d_vec / dn * 0.05 if dn > 1e-5 else np.array([0.0, 0.05, 0.0], dtype=np.float32))
        else:
            tail = jp + np.array([0.0, 0.08, 0.0], dtype=np.float32)
        if name.startswith("Prop_") and prop_centroids_3d:
            pid_k = name[len("Prop_") :]
            if pid_k in prop_centroids_3d:
                tail = np.asarray(prop_centroids_3d[pid_k][1], dtype=np.float32)
        part_id = (
            "prop" if name.startswith("Prop_")
            else "face" if name in ("Jaw", "Eye_L", "Eye_R") or name.startswith("Tongue_")
            else "head" if name in ("Head", "Neck")
            else "hand_l" if name == "Hand_L" or "_L_" in name
            else "hand_r" if name == "Hand_R" or "_R_" in name
            else "arm_l" if name.endswith("_L") and ("Arm" in name or "Shoulder" in name)
            else "arm_r" if name.endswith("_R") and ("Arm" in name or "Shoulder" in name)
            else "leg_l" if name.endswith("_L")
            else "leg_r" if name.endswith("_R")
            else "torso"
        )
        chain_role = (
            "prop" if name.startswith("Prop_")
            else "secondary" if any(name in sc["boneIds"] for sc in secondary_chains)
            else "facial" if part_id == "face"
            else "finger" if ("_CMC" in name or "_MCP" in name or "_PIP" in name or "_DIP" in name or "_IP" in name or "_Metacarpal" in name)
            else "core"
        )
        bones.append(
            {
                "id": name,
                "name": name,
                "parentId": joints[p_i][0] if p_i >= 0 else None,
                "head": [round(float(jp[0]), 6), round(float(jp[1]), 6), round(float(jp[2]), 6)],
                "tail": [round(float(tail[0]), 6), round(float(tail[1]), 6), round(float(tail[2]), 6)],
                "partId": part_id,
                "chainRole": chain_role,
            }
        )

    # Inverse Bind Matrices (both (B, 4, 4) canonical & (B, 16) glTF column-major flat)
    ibm_4x4 = np.zeros((n_bones, 4, 4), dtype=np.float32)
    ibm_flat = np.zeros((n_bones, 16), dtype=np.float32)
    for bi in range(n_bones):
        m = np.eye(4, dtype=np.float32)
        m[:3, 3] = -joint_pos[bi]
        ibm_4x4[bi] = m
        ibm_flat[bi] = m.T.reshape(16)  # glTF 2.0 column-major!

    # Strict anatomical gates (#38 & #43 non-regression!)
    eyes_on_face_not_hat = bool(
        (face_y_bot <= joint_pos[bone_idx["Eye_L"], 1] <= face_y_top)
        and (face_y_bot <= joint_pos[bone_idx["Eye_R"], 1] <= face_y_top)
        and (joint_pos[bone_idx["Eye_L"], 2] > joint_pos[bone_idx["Head"], 2] - 0.02)
        and (joint_pos[bone_idx["Eye_R"], 2] > joint_pos[bone_idx["Head"], 2] - 0.02)
    )
    if emit_tongue:
        bz0, bz1 = buccal_bounds_z
        tongue_inside_buccal = all(
            bz0 - 0.015 <= float(joint_pos[ti, 2]) <= bz1 + 0.015 for ti in tongue_indices
        )
    else:
        tongue_inside_buccal = True

    # Map raw neural skinning probabilities (N_pc, B0) -> canonical bone space (N_pc, B)
    canonical_pc_probs: np.ndarray | None = None
    if raw_joints is not None and raw_skin_probs is not None:
        # Match every raw neural joint r to its nearest core/deforming canonical bone (excluding rigid props)
        deform_indices = [
            bi for bi, (bname, _, _) in enumerate(joints)
            if not bname.startswith("Prop_") and bname not in ("Eye_L", "Eye_R")
        ]
        deform_pos = joint_pos[deform_indices]
        c_tree = cKDTree(deform_pos)
        _, nearest_c = c_tree.query(raw_joints, k=1)
        canonical_pc_probs = np.zeros((len(raw_skin_probs), n_bones), dtype=np.float32)
        for r_i, local_ci in enumerate(np.atleast_1d(nearest_c)):
            target_b = deform_indices[int(local_ci)]
            canonical_pc_probs[:, target_b] += np.maximum(raw_skin_probs[:, r_i], 0.0)
        rs = canonical_pc_probs.sum(axis=1, keepdims=True)
        canonical_pc_probs = np.where(rs > 1e-8, canonical_pc_probs / np.maximum(rs, 1e-8), 0.0).astype(np.float32)

    cat4_facial_handoff = {
        "skeletonBoneList": bones,
        "headBoneIndex": int(bone_idx["Head"]),
        "jawBoneIndex": int(bone_idx["Jaw"]),
        "eyeLBoneIndex": int(bone_idx["Eye_L"]),
        "eyeRBoneIndex": int(bone_idx["Eye_R"]),
        "tongueBoneIndices": list(tongue_indices),
        "jointWorldPositions": joint_pos.copy(),
        "inverseBindMatrices": ibm_4x4.copy(),
    }

    return {
        "joints": joints,
        "joint_pos": joint_pos,
        "bones": bones,
        "bone_index_by_name": bone_idx,
        "ibm": ibm_flat,
        "ibm_4x4": ibm_4x4,
        "secondaryChains": secondary_chains,
        "prop_bone_indices": prop_bone_indices,
        "cat4_facial_handoff": cat4_facial_handoff,
        "canonical_pc_probs": canonical_pc_probs,
        "mouth_center": mouth_center,
        "has10Fingers": has_10_fingers,
        "cleft3dProngsL": prongs_l,
        "cleft3dProngsR": prongs_r,
        "allJointsInsideMesh": all_inside,
        "eyesOnFaceNotHat": eyes_on_face_not_hat,
        "tongueInsideBuccalPocket": tongue_inside_buccal,
    }


# ============================================================================
# 4) 3-TIER HYBRID NEURAL-BIHARMONIC & MULTI-SUBMESH SKINNING (`PLAN_CAT2 §4`)
# ============================================================================


def _prune_top4_and_normalize_weights(
    raw_weights: np.ndarray,
    fallback_bone_idx: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-4 prune + float64 -> float32 residual-absorbed L1 normalization (`sum == 1.0 ± 1e-6`)."""
    w = np.maximum(np.asarray(raw_weights, dtype=np.float64), 0.0)
    n_v, n_b = w.shape
    k_take = min(MAX_BONE_INFLUENCES, n_b)
    if n_b > k_take:
        top_idx = np.argpartition(w, -k_take, axis=1)[:, -k_take:]
        top_vals = np.take_along_axis(w, top_idx, axis=1)
        order = np.argsort(-top_vals, axis=1)
        top_idx = np.take_along_axis(top_idx, order, axis=1)
        top_vals = np.take_along_axis(top_vals, order, axis=1)
    else:
        order = np.argsort(-w, axis=1)
        top_idx = order
        top_vals = np.take_along_axis(w, order, axis=1)

    joints_0 = np.zeros((n_v, MAX_BONE_INFLUENCES), dtype=np.uint16)
    w_f64 = np.zeros((n_v, MAX_BONE_INFLUENCES), dtype=np.float64)
    joints_0[:, :k_take] = top_idx.astype(np.uint16)
    w_f64[:, :k_take] = top_vals

    rsum = w_f64.sum(axis=1)
    bad = rsum <= 1e-12
    if np.any(bad):
        joints_0[bad, 0] = int(fallback_bone_idx)
        joints_0[bad, 1:] = 0
        w_f64[bad, :] = 0.0
        w_f64[bad, 0] = 1.0
        rsum = w_f64.sum(axis=1)

    w_f32 = (w_f64 / rsum[:, None]).astype(np.float32)
    residual = np.float32(1.0) - np.sum(w_f32, axis=1, dtype=np.float32)
    max_col = np.argmax(w_f32, axis=1)
    w_f32[np.arange(n_v), max_col] = np.maximum(np.float32(0.0), w_f32[np.arange(n_v), max_col] + residual)
    return joints_0, w_f32


def project_neural_weights_to_mesh_knn(
    verts: np.ndarray,
    normals: np.ndarray,
    sample_points: np.ndarray,
    sample_normals: np.ndarray,
    sample_weights: np.ndarray,
    *,
    body_part_labels: Sequence[str] | None = None,
    sample_part_labels: Sequence[str] | None = None,
    k: int = 8,
) -> np.ndarray:
    """
    Tier A Step A2 (`PLAN_CAT2 §4.1`):
    Fast vectorized `scipy.spatial.cKDTree` normal-aligned (`max(0, n_i · n_j)^2`) & same-part-label
    k-NN projection from the 8,192 neural point cloud onto full `HeroBody` quad vertices!
    """
    v = np.asarray(verts, dtype=np.float32)
    vn = np.asarray(normals, dtype=np.float32)
    sp = np.asarray(sample_points, dtype=np.float32)
    sn = np.asarray(sample_normals, dtype=np.float32)
    sw = np.asarray(sample_weights, dtype=np.float32)

    n_v = len(v)
    n_b = sw.shape[1]
    k_eff = min(int(k), len(sp))
    tree = cKDTree(sp)
    dists, idxs = tree.query(v, k=k_eff)
    if k_eff == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    sigma = max(1e-3, float(np.median(dists[:, 0]) * 2.5 + 0.015))
    spatial_w = np.exp(-0.5 * ((dists / sigma) ** 2)).astype(np.float32)

    # Normal alignment gate: max(0, n_i · n_j)^2 prevents back-of-leg sampling front-of-leg!
    nb_n = sn[idxs]  # (V, k, 3)
    dots = np.sum(vn[:, None, :] * nb_n, axis=2)
    norm_gate = np.maximum(0.0, dots) ** 2

    # Same Cat 3 part label gate (prevents inner thigh L sampling inner thigh R!)
    if (
        body_part_labels is not None
        and sample_part_labels is not None
        and len(body_part_labels) == n_v
        and len(sample_part_labels) == len(sp)
    ):
        b_lbl_arr = np.asarray(body_part_labels, dtype=object)
        s_lbl_arr = np.asarray(sample_part_labels, dtype=object)
        same_part = (b_lbl_arr[:, None] == s_lbl_arr[idxs]).astype(np.float32)
        # Keep fallback weight if a vertex has zero same-part k-NN neighbors
        has_same = np.any(same_part > 0.5, axis=1, keepdims=True)
        part_gate = np.where(has_same, same_part, 1.0)
    else:
        part_gate = np.ones_like(spatial_w)

    comb_w = spatial_w * np.maximum(norm_gate, 1e-3) * part_gate
    c_sum = comb_w.sum(axis=1, keepdims=True)
    comb_w = np.where(c_sum > 1e-10, comb_w / np.maximum(c_sum, 1e-10), 1.0 / k_eff)

    # Weighted sum of sample weights: (V, k) x (V, k, B) -> (V, B)
    projected = np.einsum("vk,vkb->vb", comb_w, sw[idxs], optimize=True)
    p_sum = projected.sum(axis=1, keepdims=True)
    projected = np.where(p_sum > 1e-10, projected / np.maximum(p_sum, 1e-10), 0.0)
    return projected.astype(np.float32)


def skin_garment_submesh_from_body(
    garment_verts: np.ndarray,
    garment_faces: Sequence[Sequence[int]] | np.ndarray,
    garment_normals: np.ndarray | None,
    body_verts: np.ndarray,
    body_normals: np.ndarray | None,
    body_joints: np.ndarray,
    body_weights: np.ndarray,
    bone_count: int,
    *,
    bone_index_by_name: dict[str, int],
    secondary_vertex_masks: dict[str, np.ndarray] | None = None,
    secondary_chains: Sequence[dict[str, Any]] | None = None,
    k: int = 6,
    laplacian_iters: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Tier B (`PLAN_CAT2 §4.1`):
    Skins `HeroGarmentAndHair` submesh cleanly from `HeroBody`:
      1. Body-fitted zones (shirt, jacket, trousers, sleeves): normal-aligned `cKDTree` (`k = 6`,
         `dot(n_g, n_b) > 0.25`, `sign(x)` match near sagittal plane `|x| < 0.04`) + 3-iteration
         cotangent Laplacian smoothing on `HeroGarmentAndHair`'s own edge graph!
      2. Overhanging dynamic zones (`Skirt_*`, `Cape_*`, `CoatTail_*`, `Hair_*`): smooth normalized
         geodesic-distance blend `s in [0, 1]` from anchor weight (`s=0`) to `Chain_01..Chain_03` (`s=1`)!
    """
    gv = np.asarray(garment_verts, dtype=np.float32)
    bv = np.asarray(body_verts, dtype=np.float32)
    g_tris = _faces_to_triangles(garment_faces)
    gn = _compute_vertex_normals(gv, g_tris) if garment_normals is None else np.asarray(garment_normals, dtype=np.float32)
    bn = _compute_vertex_normals(bv, np.zeros((0, 3), dtype=np.int32)) if body_normals is None else np.asarray(body_normals, dtype=np.float32)

    n_g = len(gv)
    n_b = int(bone_count)
    # Expand HeroBody sparse top-4 weights to dense (V_body, B) for clean interpolation
    body_dense = np.zeros((len(bv), n_b), dtype=np.float32)
    for col in range(body_joints.shape[1]):
        j_col = np.clip(body_joints[:, col].astype(np.int32), 0, n_b - 1)
        body_dense[np.arange(len(bv)), j_col] += body_weights[:, col].astype(np.float32)

    k_query = min(max(int(k) * 2, 12), len(bv))
    tree = cKDTree(bv)
    dists, idxs = tree.query(gv, k=k_query)
    if k_query == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    cx = float(np.median(bv[:, 0]))
    nb_n = bn[idxs]  # (V_g, kq, 3)
    dots = np.sum(gn[:, None, :] * nb_n, axis=2)
    normal_ok = dots > 0.25

    # Sagittal plane hemisphere guard near |x - cx| < 0.04 (keeps left/right inner leg/jacket edges cleanly separated!)
    g_dx = gv[:, 0] - cx
    b_dx = bv[idxs, 0] - cx
    near_sagittal = np.abs(g_dx)[:, None] < 0.04
    same_side = (g_dx[:, None] * b_dx) >= -1e-5
    side_ok = np.where(near_sagittal, same_side, True)

    valid_nb = normal_ok & side_ok
    has_valid = np.any(valid_nb, axis=1, keepdims=True)
    eff_mask = np.where(has_valid, valid_nb, True)

    sigma = max(1e-3, float(np.median(dists[:, 0]) * 2.5 + 0.015))
    w_k = np.exp(-0.5 * ((dists / sigma) ** 2)).astype(np.float32) * np.maximum(dots, 0.05) * eff_mask.astype(np.float32)
    # Keep top-k valid neighbors
    if k_query > k:
        top_k = np.argpartition(-w_k, k, axis=1)[:, :k]
        w_sel = np.take_along_axis(w_k, top_k, axis=1)
        idx_sel = np.take_along_axis(idxs, top_k, axis=1)
    else:
        w_sel, idx_sel = w_k, idxs

    ws = w_sel.sum(axis=1, keepdims=True)
    w_sel = np.where(ws > 1e-10, w_sel / np.maximum(ws, 1e-10), 1.0 / w_sel.shape[1])
    garment_dense = np.einsum("vk,vkb->vb", w_sel, body_dense[idx_sel], optimize=True).astype(np.float64)

    # 3-iteration cotangent Laplacian smoothing on HeroGarmentAndHair's own edge graph!
    if laplacian_iters > 0 and len(g_tris) > 0:
        eu, ev, ew_raw, _, _ = _build_cotangent_laplacian_and_mass(gv.astype(np.float64), g_tris)
        if eu.size > 0:
            deg = np.zeros(n_g, dtype=np.float64)
            np.add.at(deg, eu, ew_raw)
            np.add.at(deg, ev, ew_raw)
            for _ in range(int(laplacian_iters)):
                acc = np.zeros_like(garment_dense)
                np.add.at(acc, eu, ew_raw[:, None] * garment_dense[ev])
                np.add.at(acc, ev, ew_raw[:, None] * garment_dense[eu])
                has_deg = deg > 1e-10
                nbr_avg = np.where(has_deg[:, None], acc / np.maximum(deg[:, None], 1e-10), garment_dense)
                garment_dense = 0.65 * garment_dense + 0.35 * nbr_avg

    # Overhanging dynamic zones (`Skirt_*`, `Cape_*`, `CoatTail_*`, `Hair_*`): smooth s in [0, 1] chain blend!
    if secondary_vertex_masks and secondary_chains:
        chain_by_name = {str(sc["chainName"]): sc for sc in secondary_chains}
        for cname, vmask in secondary_vertex_masks.items():
            sc = chain_by_name.get(str(cname))
            if sc is None:
                continue
            mb = np.asarray(vmask, dtype=bool)
            if len(mb) != n_g or not np.any(mb):
                continue
            chain_b_idxs = [bone_index_by_name[bid] for bid in sc["boneIds"] if bid in bone_index_by_name]
            if not chain_b_idxs:
                continue
            pts_c = gv[mb]
            # Approximate normalized geodesic distance s in [0, 1] from top/proximal anchor to distal hem
            y_top = float(pts_c[:, 1].max())
            y_bot = float(pts_c[:, 1].min())
            s_val = np.clip((y_top - pts_c[:, 1]) / max(1e-4, y_top - y_bot), 0.0, 1.0)
            n_c = len(chain_b_idxs)
            centers = np.linspace(0.25, 1.0, n_c, dtype=np.float64)
            chain_w = np.exp(-0.5 * (((s_val[:, None] - centers[None, :]) / 0.28) ** 2))
            chain_w /= np.maximum(chain_w.sum(axis=1, keepdims=True), 1e-10)
            chain_dense = np.zeros((len(pts_c), n_b), dtype=np.float64)
            for ci, b_i in enumerate(chain_b_idxs):
                chain_dense[:, b_i] = chain_w[:, ci]
            # Smoothstep blend: s=0 -> 100% body weight; s=1 -> 100% dynamic XPBD chain weight
            blend = s_val * s_val * (3.0 - 2.0 * s_val)
            garment_dense[mb] = (1.0 - blend[:, None]) * garment_dense[mb] + blend[:, None] * chain_dense

    return _prune_top4_and_normalize_weights(garment_dense, fallback_bone_idx=bone_index_by_name.get("Chest", 0))


def skin_rigid_prop_submesh(prop_vert_count: int, prop_bone_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Tier C (`PLAN_CAT2 §4.1`): Strictly rigid `[prop_bone_idx, 0, 0, 0]` / `[1, 0, 0, 0]` prop skinning."""
    n_v = int(prop_vert_count)
    joints_0 = np.zeros((n_v, MAX_BONE_INFLUENCES), dtype=np.uint16)
    weights_0 = np.zeros((n_v, MAX_BONE_INFLUENCES), dtype=np.float32)
    joints_0[:, 0] = int(prop_bone_index)
    weights_0[:, 0] = 1.0
    return joints_0, weights_0


def verify_submesh_dqs_weights_and_rest_residual(
    verts: np.ndarray,
    joints_0: np.ndarray,
    weights_0: np.ndarray,
    bone_count: int,
    *,
    submesh_name: str = "HeroBody",
) -> dict[str, Any]:
    """
    Enforces mandatory glTF 2.0 + Gate G4/G5 DQS mathematical invariants across EVERY submesh (`PLAN_CAT2 §4.2, §7`):
      - `weights_0 >= 0.0`, all finite
      - `max |sum(w) - 1.0| <= 1e-6`
      - `deform_vertices_dqs` identity dual-quaternion rest-pose residual `<= 1e-4` (`0.1 mm`)
    Fail-closed `Stage4RigError("STAGE4_RIG_FAILED: ...")` on any violation!
    """
    v = np.asarray(verts, dtype=np.float32)
    j0 = np.asarray(joints_0, dtype=np.uint16)
    w0 = np.asarray(weights_0, dtype=np.float32)

    if len(v) == 0:
        return {"submesh": submesh_name, "vertexCount": 0, "maxWeightNormError": 0.0, "dqsRestResidual": 0.0, "passed": True}
    if not np.all(np.isfinite(w0)) or float(w0.min()) < -1e-7:
        raise Stage4RigError(f"STAGE4_RIG_FAILED: Negative or non-finite skin weights on {submesh_name}.")
    if int(j0.max()) >= int(bone_count):
        raise Stage4RigError(f"STAGE4_RIG_FAILED: Joint index {int(j0.max())} >= boneCount {bone_count} on {submesh_name}.")

    max_w_err = float(np.max(np.abs(np.sum(w0, axis=1, dtype=np.float64) - 1.0)))
    if max_w_err > MAX_WEIGHT_NORM_ERROR:
        raise Stage4RigError(
            f"STAGE4_RIG_FAILED: {submesh_name} maxWeightNormError={max_w_err:.2e} > {MAX_WEIGHT_NORM_ERROR:.1e}."
        )

    # Identity dual quaternions: q0 = [0, 0, 0, 1], qd = [0, 0, 0, 0]
    id_rot = np.zeros((bone_count, 4), dtype=np.float32)
    id_rot[:, 3] = 1.0
    id_dual = np.zeros((bone_count, 4), dtype=np.float32)
    v_dqs = deform_vertices_dqs(v, j0, w0, id_rot, id_dual)
    rest_resid = float(np.max(np.abs(v_dqs - v)))
    if not math.isfinite(rest_resid) or rest_resid > MAX_DQS_REST_RESIDUAL_M:
        raise Stage4RigError(
            f"STAGE4_RIG_FAILED: {submesh_name} dqsRestResidual={rest_resid:.2e} > {MAX_DQS_REST_RESIDUAL_M:.1e}."
        )

    return {
        "submesh": submesh_name,
        "vertexCount": int(len(v)),
        "maxWeightNormError": max_w_err,
        "dqsRestResidual": rest_resid,
        "passed": True,
    }


# ============================================================================
# 5) UNIFIED STAGE 4A ENTRY POINTS (`build_geodesic_mat_skeleton_and_weights`
#    & `run_stage4a_neural_rig_pipeline`)
# ============================================================================


def build_geodesic_mat_skeleton_and_weights(
    verts_orig: np.ndarray,
    quad_faces: list[list[int]],
    pos_uv: np.ndarray,
    orig_idx: np.ndarray,
    is_buccal_uv: np.ndarray,
    *,
    sam_parts_meta: dict[str, Any] | None = None,
    ref_fg_bbox: tuple[int, int, int, int] = (144, 46, 623, 721),
    face_y_bounds: np.ndarray | None = None,
    neural_result: dict[str, Any] | None = None,
    body_part_labels: Sequence[str] | None = None,
    prop_segments: Sequence[dict[str, Any]] | None = None,
    prop_submeshes: dict[str, np.ndarray] | None = None,
    garment_submesh: dict[str, Any] | None = None,
    secondary_part_masks: dict[str, np.ndarray] | None = None,
    face_mode: str = "real_3d",
    buccal_pocket_depth_mm: float = 24.0,
    has_buccal_pocket: bool | None = None,
    cleft_separation_mm: float = 0.0,
    has10_fingers_hint: bool | None = None,
    enforce_strict_gates: bool = True,
) -> dict[str, Any]:
    """
    Canonical Category 2 Stage 4A Hybrid Skeleton & Multi-Submesh DQS Rig Builder (`PLAN_CAT2 §1.2, §3, §4`).
    - When `neural_result` (from `clean_stage4a_neural_rig_l4`: `Seed3D/Puppeteer` or `UniRig`) is supplied:
      canonicalizes the neural skeleton, projects the 8,192-point neural weights via normal-aligned k-NN,
      and refines via geodesic-barrier clamped cotangent screened biharmonic (`splu(A_FF)`).
    - When `neural_result` is None (deterministic baseline / CPU unit tests): builds the full canonical
      skeleton + clamped cotangent screened biharmonic weights (`ZeroTemplateMAT`).
    - Skins optional `HeroGarmentAndHair` (Tier B) and `HeroProps` (Tier C) into the SAME single `skins[0]`
      and enforces `maxWeightNormError <= 1e-6` and `dqsRestResidual <= 1e-4` across ALL submeshes!
    """
    t0 = time.perf_counter()
    v = np.asarray(verts_orig, dtype=np.float32)
    tris = _faces_to_triangles(quad_faces)
    vn = _compute_vertex_normals(v, tris)

    # Compute prop 3D centroids + principal SVD axis when prop submeshes are provided
    prop_centroids_3d: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if prop_submeshes:
        for pid, p_verts in prop_submeshes.items():
            pv = np.asarray(p_verts, dtype=np.float32)
            if len(pv) >= 3:
                c = pv.mean(axis=0).astype(np.float32)
                centered = pv - c[None, :]
                _, _, vh = np.linalg.svd(centered, full_matrices=False)
                axis = vh[0].astype(np.float32)
                ext = float(np.percentile(np.abs(centered @ axis), 90))
                prop_centroids_3d[pid] = (c, (c + axis * max(0.05, ext)).astype(np.float32))

    canon = canonicalize_neural_skeleton_to_kagit_hierarchy(
        v,
        quad_faces,
        pos_uv,
        is_buccal_uv,
        raw_joints=neural_result["raw_joints"] if neural_result is not None else None,
        raw_parents=neural_result["raw_parents"] if neural_result is not None else None,
        raw_skin_probs=neural_result["raw_skin_probs"] if neural_result is not None else None,
        sam_parts_meta=sam_parts_meta,
        ref_fg_bbox=ref_fg_bbox,
        face_y_bounds=face_y_bounds,
        face_mode=face_mode,
        buccal_pocket_depth_mm=buccal_pocket_depth_mm,
        has_buccal_pocket=has_buccal_pocket,
        cleft_separation_mm=cleft_separation_mm,
        has10_fingers_hint=has10_fingers_hint,
        prop_segments=prop_segments,
        prop_centroids_3d=prop_centroids_3d or None,
        secondary_part_masks=secondary_part_masks,
    )

    bones = canon["bones"]
    n_bones = len(bones)
    bone_idx_map = canon["bone_index_by_name"]

    # Tier A: HeroBody Hybrid Neural-Biharmonic Skinning (`PLAN_CAT2 §4.1`)
    eff_body_part_labels = (
        list(body_part_labels)
        if body_part_labels is not None and len(body_part_labels) == len(v)
        else None
    )
    prior_weights: np.ndarray | None = None
    if neural_result is not None and canon["canonical_pc_probs"] is not None:
        prior_weights = project_neural_weights_to_mesh_knn(
            v,
            vn,
            neural_result["sample_points"],
            neural_result["sample_normals"],
            canon["canonical_pc_probs"],
            body_part_labels=eff_body_part_labels,
            sample_part_labels=neural_result.get("sample_part_labels"),
            k=8,
        )

    joints_orig, weights_orig = compute_biharmonic_heat_weights(
        v,
        quad_faces,
        bones,
        max_influences=MAX_BONE_INFLUENCES,
        part_labels=eff_body_part_labels,
        adjacent_parts=CANONICAL_ADJACENT_BODY_PARTS if eff_body_part_labels is not None else None,
        prior_weights=prior_weights,
    )

    body_check = verify_submesh_dqs_weights_and_rest_residual(
        v, joints_orig, weights_orig, n_bones, submesh_name="HeroBody"
    )
    submesh_checks: list[dict[str, Any]] = [body_check]
    submesh_skinning: dict[str, dict[str, Any]] = {}

    # Tier B: HeroGarmentAndHair normal-aligned transfer + 3-iter cotangent smoothing + dynamic chain blend
    if garment_submesh is not None and len(garment_submesh.get("verts", [])) > 0:
        g_verts = np.asarray(garment_submesh["verts"], dtype=np.float32)
        g_faces = garment_submesh.get("faces", [])
        g_norms = garment_submesh.get("normals")
        g_j, g_w = skin_garment_submesh_from_body(
            g_verts,
            g_faces,
            g_norms,
            v,
            vn,
            joints_orig,
            weights_orig,
            n_bones,
            bone_index_by_name=bone_idx_map,
            secondary_vertex_masks=garment_submesh.get("secondary_vertex_masks"),
            secondary_chains=canon["secondaryChains"],
        )
        g_chk = verify_submesh_dqs_weights_and_rest_residual(
            g_verts, g_j, g_w, n_bones, submesh_name="HeroGarmentAndHair"
        )
        submesh_checks.append(g_chk)
        submesh_skinning["HeroGarmentAndHair"] = {"joints_0": g_j, "weights_0": g_w, "verification": g_chk}

    # Tier C: HeroProps strictly rigid [1, 0, 0, 0] binding on single unified skins[0]!
    if prop_submeshes:
        for pid, p_verts in prop_submeshes.items():
            pv = np.asarray(p_verts, dtype=np.float32)
            p_bidx = canon["prop_bone_indices"].get(pid, bone_idx_map.get("Hand_R", 0))
            p_j, p_w = skin_rigid_prop_submesh(len(pv), p_bidx)
            p_chk = verify_submesh_dqs_weights_and_rest_residual(
                pv, p_j, p_w, n_bones, submesh_name=f"HeroProp:{pid}"
            )
            submesh_checks.append(p_chk)
            submesh_skinning[f"HeroProp:{pid}"] = {"joints_0": p_j, "weights_0": p_w, "boneIndex": int(p_bidx), "verification": p_chk}

    joints_uv = joints_orig[orig_idx]
    weights_uv = weights_orig[orig_idx]
    max_w_err = max(c["maxWeightNormError"] for c in submesh_checks)
    max_dqs_resid = max(c["dqsRestResidual"] for c in submesh_checks)
    method_name = str(neural_result["method"]) if neural_result is not None else "ZeroTemplateMAT"

    rig_meta = {
        "method": method_name,
        "boneCount": int(n_bones),
        "useDqsTex": bool(n_bones > MAX_DQS_UNIFORM_BONES),
        "has10Fingers": bool(canon["has10Fingers"]),
        "cleftSeparationMm": round(float(cleft_separation_mm), 2),
        "cleft3dProngsL": int(canon["cleft3dProngsL"]),
        "cleft3dProngsR": int(canon["cleft3dProngsR"]),
        "artificialPegCount": 0,
        "allJointsInsideMesh": bool(canon["allJointsInsideMesh"]),
        "eyesOnFaceNotHat": bool(canon["eyesOnFaceNotHat"]),
        "tongueInsideBuccalPocket": bool(canon["tongueInsideBuccalPocket"]),
        "weightsNormalized": bool(max_w_err <= MAX_WEIGHT_NORM_ERROR),
        "maxWeightNormError": round(max_w_err, 9),
        "dqsRestResidual": round(max_dqs_resid, 7),
        "secondaryChainCount": len(canon["secondaryChains"]),
        "propBoneCount": len(canon["prop_bone_indices"]),
        "submeshChecks": submesh_checks,
        "rigSec": round(time.perf_counter() - t0, 3),
    }

    if enforce_strict_gates:
        gate_errs: list[str] = []
        if not rig_meta["allJointsInsideMesh"]:
            gate_errs.append("allJointsInsideMesh=False")
        if not rig_meta["eyesOnFaceNotHat"]:
            gate_errs.append("eyesOnFaceNotHat=False")
        if not rig_meta["tongueInsideBuccalPocket"]:
            gate_errs.append("tongueInsideBuccalPocket=False")
        if gate_errs:
            raise Stage4RigError(f"STAGE4_RIG_FAILED: Anatomical gate failure ({', '.join(gate_errs)}).")

    eye_l_pos = canon["joint_pos"][bone_idx_map["Eye_L"]]
    eye_r_pos = canon["joint_pos"][bone_idx_map["Eye_R"]]
    neck_pos = canon["joint_pos"][bone_idx_map["Neck"]]
    bmin_v, bmax_v = v.min(axis=0), v.max(axis=0)
    bh_v = max(1e-4, float(bmax_v[1] - bmin_v[1]))
    bw_v = max(1e-4, float(bmax_v[0] - bmin_v[0]))
    fy_bot = float(face_y_bounds[0]) if (face_y_bounds is not None and len(face_y_bounds) == 2) else float(bmin_v[1] + bh_v * 0.68)
    fy_top = float(face_y_bounds[1]) if (face_y_bounds is not None and len(face_y_bounds) == 2) else float(bmin_v[1] + bh_v * 0.88)

    return {
        "joints": canon["joints"],
        "joint_pos": canon["joint_pos"],
        "joints_uv": joints_uv,
        "weights_uv": weights_uv,
        "joints_orig": joints_orig,
        "weights_orig": weights_orig,
        "ibm": canon["ibm"],
        "ibm_4x4": canon["ibm_4x4"],
        "bones": bones,
        "bone_index_by_name": bone_idx_map,
        "secondaryChains": canon["secondaryChains"],
        "cat4_facial_handoff": canon["cat4_facial_handoff"],
        "submesh_skinning": submesh_skinning,
        "mouth_center": canon["mouth_center"],
        "landmarks": {
            "face_y_bot": fy_bot,
            "face_y_top": fy_top,
            "neck_y": float(neck_pos[1]),
            "eye_half_w": float(0.5 * abs(float(eye_l_pos[0] - eye_r_pos[0]))),
            "eye_y": float(0.5 * (eye_l_pos[1] + eye_r_pos[1])),
            "eye_z": float(max(eye_l_pos[2], eye_r_pos[2])),
            "mouth_center": canon["mouth_center"],
            "bh": bh_v,
            "bw": bw_v,
        },
        "rig_meta": rig_meta,
    }

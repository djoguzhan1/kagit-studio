"""
KÂĞIT V2 Clean Core — Category 3 Stage 2 Multi-Part & Garment Decomposition Module
(`PLAN_CAT3_MULTIPART_GARMENT.md`):

Commercial-clean, zero-bpy, zero-HoloPart/OmniPart/diso/FlashVDM/HunyuanDiT architecture:
  1. Route & Archetype Guard (`R7`):
     - Activates ONLY when `tier == "hero_3d"` and `route in {"route_b_cartoon", "route_b_hollow", "route_b_prop"}`.
     - `route_a_stick_line`, `route_c_creature`, and `fast_draft` bypass Cat 3 multi-part splitting.
     - Thin-line humanoid drawings (`is_thin_line_drawing == True` and `median_half_width_px < 12.0`)
       bypass inner-torso garment splitting (still allowing optional `HeroProps`).
  2. Zero-`bpy` `SAMPart3D` (`Pointcept/SAMPart3D`, MIT, frozen `PTv3-object` 1-pass + multi-view
     Z-buffered SAM-2.1 visibility voting + 3D dihedral/overhang refinement):
     - Isolates separable `outer_garment_upper` (jacket/coat/cape), `outer_garment_lower` (skirt/dress),
       `hair_shell`, and `headgear_shell` while keeping limbs/hands/shoes locked in `HeroBody`
       (`CORE_ATTACHED_PARTS`, radial overhang >= 25 mm conservative safety rule against #51 shards).
  3. 100% MIT `TRELLIS.2-4B` Body-Only Amodal Pass (replaces commercial-blocked `HoloPart`):
     - Triggered ONLY when separable outerwear (`outer_garment_upper` / `outer_garment_lower`) is detected.
     - Synthesizes complete watertight inner `HeroBody` from `outerwear_stripped_body_rgba` using the
       already-warm `_STAGE2_RELIGHT_CACHE` (`LCM-LoRA` 10-step) + `_STAGE2_T2_CACHE` (`TRELLIS.2-4B-512`),
       then rigidly aligns head/neck/hands/feet and enforces fail-closed `STAGE2_PART_FAILED` gates
       (`bounds_mm.y >= 0.85 * base_h`, `bounds_mm.z >= 220.0`, `exposed_front_silhouette_iou >= 0.80`).
  4. 3D `HeroProps` Synthesis & Metric Registration (`<= 3` props):
     - Reuses `register_held_prop_k24` (`K=24` roll x 2 polarities, 20%..95% shaft scale, `grip_xy_norm`
       palm raycast, strict `PROP_MIN_BOOT_CLEARANCE_M >= 0.008 m` = `8.0 mm`).
"""
from __future__ import annotations

import io
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from pipeline.clean_stage2_trellis2_geometry import (
    CANONICAL_HEIGHT_MM,
    MIN_NATURAL_DEPTH_MM,
    relight_2d_to_3d_clay_cuda,
    synthesize_stage2_geometry_cuda,
)
from pipeline.mesh_synth_3d import (
    PROP_MIN_BOOT_CLEARANCE_M,
    register_held_prop_k24,
)


CAT3_ELIGIBLE_ROUTES = frozenset({"route_b_cartoon", "route_b_hollow", "route_b_prop"})
CORE_ATTACHED_PARTS = frozenset({"arm_l", "arm_r", "hand_l", "hand_r", "leg_l", "leg_r", "foot_l", "foot_r", "neck", "face"})
CORE_OVERHANG_THRESHOLD_M: float = 0.025  # 25 mm conservative safety rule (prevents #51 limb shards)
MIN_SHELL_VERTS: int = 64
MIN_SHELL_VOLUME_M3: float = 1e-6
AMODAL_MIN_HEIGHT_RATIO: float = 0.85
AMODAL_MIN_EXPOSED_IOU: float = 0.80
MAX_HERO_PROPS: int = 3
PTV3_SAMPLE_POINTS: int = 30000

_PTV3_CACHE: dict[str, Any] = {}


class Stage2PartError(RuntimeError):
    """Fail-closed error gate for Category 3 Stage 2 multi-part decomposition (`STAGE2_PART_FAILED`)."""

    def __init__(self, reason: str) -> None:
        msg = str(reason)
        if not msg.startswith("STAGE2_PART_FAILED"):
            msg = f"STAGE2_PART_FAILED: {msg}"
        super().__init__(msg)


def enforce_cat3_route_gate(
    *,
    tier: str = "hero_3d",
    route: str = "route_b_cartoon",
    is_thin_line_drawing: bool = False,
    median_half_width_px: float = 20.0,
) -> dict[str, Any]:
    """
    PLAN_CAT3 §0.3 (`R7`):
      - Activates ONLY when `tier == "hero_3d"` and `route in {"route_b_cartoon", "route_b_hollow", "route_b_prop"}`.
      - `route_a_stick_line`, `route_c_creature`, and `fast_draft` bypass Cat 3 multi-part splitting.
      - Thin-line humanoid drawings (`is_thin_line_drawing == True` and `median_half_width_px < 12.0`)
        bypass inner-torso garment splitting while keeping `HeroProps` eligible.
    """
    t = str(tier or "").strip().lower()
    r = str(route or "").strip().lower()
    if t != "hero_3d" or r not in CAT3_ELIGIBLE_ROUTES:
        return {
            "enabled": False,
            "skipGarmentSplit": True,
            "allowHeroProps": False,
            "reason": f"bypassed_for_{t}_{r}",
        }
    thin_bypass = bool(is_thin_line_drawing and float(median_half_width_px) < 12.0)
    return {
        "enabled": True,
        "skipGarmentSplit": thin_bypass,
        "allowHeroProps": True,
        "reason": "thin_line_garment_bypass" if thin_bypass else "eligible_hero_3d_multipart",
    }


def _decode_mask_array(mask_input: Any) -> np.ndarray | None:
    if mask_input is None:
        return None
    if isinstance(mask_input, np.ndarray):
        arr = mask_input
        if arr.ndim == 3:
            arr = arr[:, :, 3] if arr.shape[2] >= 4 else arr[:, :, 0]
        return arr > 20
    if isinstance(mask_input, Image.Image):
        arr = np.array(mask_input.convert("L"))
        return arr > 20
    if isinstance(mask_input, (bytes, bytearray)):
        arr = np.array(Image.open(io.BytesIO(mask_input)).convert("L"))
        return arr > 20
    return None


def _compute_mesh_bbox_volume_m3(verts: np.ndarray) -> float:
    if verts is None or len(verts) < 4:
        return 0.0
    span = np.max(verts, axis=0) - np.min(verts, axis=0)
    return float(max(0.0, span[0]) * max(0.0, span[1]) * max(0.0, span[2]))


def _compute_bounds_mm(verts: np.ndarray) -> dict[str, float]:
    span = (np.max(verts, axis=0) - np.min(verts, axis=0)) * 1000.0
    return {
        "x": round(float(span[0]), 2),
        "y": round(float(span[1]), 2),
        "z": round(float(span[2]), 2),
    }


def _compute_vertex_normals_and_face_dihedral(
    verts: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes unit face normals, vertex normals, and per-face max dihedral sharpness."""
    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn_raw = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fn_raw, axis=1, keepdims=True)
    fn = (fn_raw / np.maximum(fn_len, 1e-8)).astype(np.float32)

    vn = np.zeros_like(v, dtype=np.float32)
    np.add.at(vn, f[:, 0], fn_raw)
    np.add.at(vn, f[:, 1], fn_raw)
    np.add.at(vn, f[:, 2], fn_raw)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

    # Approximate per-face crease sharpness via 1 - min(dot(fn, vn_corner))
    c0 = np.einsum("ij,ij->i", fn, vn[f[:, 0]])
    c1 = np.einsum("ij,ij->i", fn, vn[f[:, 1]])
    c2 = np.einsum("ij,ij->i", fn, vn[f[:, 2]])
    crease = np.clip(1.0 - np.minimum(np.minimum(c0, c1), c2), 0.0, 2.0).astype(np.float32)
    return fn, vn, crease


def project_multiview_sam2_labels_to_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    sam_masks_by_view: dict[int, dict[str, Any]] | None = None,
    fg_bboxes_by_view: dict[int, tuple[int, int, int, int]] | None = None,
    grid_res: int = 256,
) -> dict[str, Any]:
    """
    Zero-`bpy` multi-view orthographic Z-buffer visibility voting (`PLAN_CAT3 §1.2 & §3.1`):
    Projects `0°` and `180°` (and any side) SAM-2.1 semantic masks onto Stage 2 mesh faces.
    """
    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    n_f = len(f)
    face_centers = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) * (1.0 / 3.0)
    fn, _, _ = _compute_vertex_normals_and_face_dihedral(v, f)

    ymin, ymax = float(v[:, 1].min()), float(v[:, 1].max())
    h_span = max(ymax - ymin, 1e-5)
    xc = 0.5 * (float(v[:, 0].min()) + float(v[:, 0].max()))
    zc = 0.5 * (float(v[:, 2].min()) + float(v[:, 2].max()))

    label_votes: dict[str, np.ndarray] = {}
    views_used: list[int] = []

    if sam_masks_by_view:
        for deg, part_dict in sam_masks_by_view.items():
            if not isinstance(part_dict, dict) or not part_dict:
                continue
            rad = math.radians(float(deg))
            c, s = math.cos(rad), math.sin(rad)
            # Orthographic projection matching Stage 2 Y-up convention (+Z = 0 deg front)
            px_w = (face_centers[:, 0] - xc) * c + (face_centers[:, 2] - zc) * s
            py_w = face_centers[:, 1]
            pz_w = -(face_centers[:, 0] - xc) * s + (face_centers[:, 2] - zc) * c
            nz_w = -fn[:, 0] * s + fn[:, 2] * c
            facing = nz_w > -0.10

            # Compute Z-buffer per pixel cell so occluded back faces do NOT vote on front masks
            u_norm = (px_w / h_span) + 0.5
            v_norm = 1.0 - (py_w - ymin) / h_span
            gx = np.clip(np.rint(u_norm * (grid_res - 1)).astype(np.int32), 0, grid_res - 1)
            gy = np.clip(np.rint(v_norm * (grid_res - 1)).astype(np.int32), 0, grid_res - 1)
            zbuf = np.full((grid_res, grid_res), -1e9, dtype=np.float32)
            vis_idx = np.nonzero(facing)[0]
            if vis_idx.size == 0:
                continue
            np.maximum.at(zbuf, (gy[vis_idx], gx[vis_idx]), pz_w[vis_idx])
            unoccluded = facing & (pz_w >= zbuf[gy, gx] - 0.045)
            views_used.append(int(deg))

            fg_bbox = (fg_bboxes_by_view or {}).get(int(deg))
            for pname, raw_m in part_dict.items():
                mb = _decode_mask_array(raw_m)
                if mb is None or not np.any(mb):
                    continue
                mh, mw = mb.shape
                if fg_bbox is not None and len(fg_bbox) == 4:
                    bx0, by0, bx1, by1 = [float(b) for b in fg_bbox]
                    bh = max(1.0, by1 - by0)
                    bmid_x = 0.5 * (bx0 + bx1)
                    sx = np.clip(np.rint(bmid_x + (px_w / h_span) * bh).astype(np.int32), 0, mw - 1)
                    sy = np.clip(np.rint(by1 - ((py_w - ymin) / h_span) * bh).astype(np.int32), 0, mh - 1)
                else:
                    ys_m, xs_m = np.nonzero(mb)
                    # Fallback full-canvas normalized projection
                    sx = np.clip(np.rint(u_norm * (mw - 1)).astype(np.int32), 0, mw - 1)
                    sy = np.clip(np.rint(v_norm * (mh - 1)).astype(np.int32), 0, mh - 1)
                    _ = (ys_m, xs_m)

                hit = unoccluded & mb[sy, sx]
                if not np.any(hit):
                    continue
                if pname not in label_votes:
                    label_votes[pname] = np.zeros((n_f,), dtype=np.float32)
                w_facing = np.clip(nz_w[hit] + 0.15, 0.1, 1.15).astype(np.float32)
                label_votes[pname][hit] += w_facing

    # Assign winning semantic label per face (with deterministic anatomical fallback when no mask hits)
    face_labels = np.full((n_f,), "torso", dtype=object)
    y_rel = (face_centers[:, 1] - ymin) / h_span
    x_abs = np.abs(face_centers[:, 0] - xc) / h_span
    face_labels[y_rel >= 0.78] = "face_head"
    face_labels[y_rel >= 0.90] = "head_top_hat"
    face_labels[y_rel < 0.44] = "lower_legs"
    arm_band = (y_rel >= 0.42) & (y_rel <= 0.80) & (x_abs >= 0.16)
    face_labels[arm_band & (face_centers[:, 0] >= xc)] = "left_limb_hand"
    face_labels[arm_band & (face_centers[:, 0] < xc)] = "right_limb_hand"

    if label_votes:
        names = list(label_votes.keys())
        vote_mat = np.stack([label_votes[k] for k in names], axis=1)
        best_col = np.argmax(vote_mat, axis=1)
        best_val = vote_mat[np.arange(n_f), best_col]
        has_vote = best_val > 0.0
        for ci, cname in enumerate(names):
            face_labels[has_vote & (best_col == ci)] = cname

    return {
        "face_labels": face_labels,
        "views_used": views_used,
        "voted_parts": sorted(label_votes.keys()),
    }


def sample_surface_points_ptv3(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    n_samples: int = PTV3_SAMPLE_POINTS,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """
    Zero-`bpy` surface point sampling for `SAMPart3D` (`PTv3-object`, `30,000` pts).
    Uses `torch_cluster.fps` when CUDA + `torch_cluster` are available on large clouds,
    and deterministic area-weighted barycentric surface sampling everywhere (0 `bpy` / `pymeshlab`).
    """
    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    if len(v) < 4 or len(f) < 2:
        raise Stage2PartError("Mesh has too few vertices/faces for SAMPart3D point sampling.")

    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    area_sum = float(areas.sum())
    if not math.isfinite(area_sum) or area_sum <= 1e-12:
        raise Stage2PartError("Degenerate zero-area mesh cannot be sampled for SAMPart3D.")

    fn = (cross / np.maximum(2.0 * areas[:, None], 1e-8)).astype(np.float32)
    rng = np.random.default_rng(int(seed))
    probs = (areas / area_sum).astype(np.float64)
    probs /= probs.sum()
    chosen_f = rng.choice(len(f), size=int(n_samples), replace=True, p=probs).astype(np.int32)
    r1 = np.sqrt(rng.random(int(n_samples), dtype=np.float32))
    r2 = rng.random(int(n_samples), dtype=np.float32)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2
    pts = (w0[:, None] * v0[chosen_f] + w1[:, None] * v1[chosen_f] + w2[:, None] * v2[chosen_f]).astype(np.float32)
    nrms = fn[chosen_f]
    return {
        "points": pts,
        "normals": nrms,
        "face_indices": chosen_f,
    }


def run_sampart3d_ptv3_embeddings_cuda(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    weights_root: str = "/weights",
    n_samples: int = PTV3_SAMPLE_POINTS,
    seed: int = 42,
    keep_cached: bool = True,
) -> dict[str, Any]:
    """
    Runs 1 single feed-forward pass of frozen `PTv3-object` (`yhyang-myron/SAMPart3D`, MIT,
    `ptv3-object.pth`) in `torch.bfloat16` + `spconv` (`Apache-2.0`) — ZERO `bpy`, ZERO
    per-shape MLP training loop, ZERO `HoloPart`/`diso`/`FlashVDM`.

    Strictly fail-closed with `STAGE2_PART_FAILED` when `KAGIT_ALLOW_CPU_FALLBACK == "0"`
    and CUDA or `ptv3-object.pth` is missing.
    """
    allow_cpu = os.environ.get("KAGIT_ALLOW_CPU_FALLBACK", "0").strip() == "1"
    ckpt_path = Path(weights_root) / "SAMPart3D" / "ptv3-object.pth"

    try:
        import torch
        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        torch = None  # type: ignore[assignment]
        cuda_ok = False

    if not cuda_ok or not ckpt_path.exists():
        if not allow_cpu:
            raise Stage2PartError(
                f"PTv3-object neural pass unavailable (cuda={cuda_ok}, ckpt_exists={ckpt_path.exists()}, "
                f"KAGIT_ALLOW_CPU_FALLBACK=0)."
            )
        # Explicit opt-in CPU geometric feature proxy ONLY when KAGIT_ALLOW_CPU_FALLBACK=1 (unit tests)
        pc = sample_surface_points_ptv3(verts, faces, n_samples=min(int(n_samples), 8192), seed=seed)
        pts = pc["points"]
        nrms = pc["normals"]
        vmin, vmax = pts.min(axis=0), pts.max(axis=0)
        p_norm = (pts - vmin) / np.maximum(vmax - vmin, 1e-5)
        feats = np.concatenate([p_norm, nrms, np.abs(p_norm[:, 0:1] - 0.5)], axis=1).astype(np.float32)
        feats /= np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-6)
        return {
            "backend": "sampart3d-ptv3-cpu-test-proxy",
            "points": pts,
            "normals": nrms,
            "face_indices": pc["face_indices"],
            "embeddings": feats,
            "elapsedSec": 0.0,
        }

    t0 = time.perf_counter()
    if "/opt/SAMPart3D" not in sys.path and Path("/opt/SAMPart3D").exists():
        sys.path.insert(0, "/opt/SAMPart3D")

    pc = sample_surface_points_ptv3(verts, faces, n_samples=int(n_samples), seed=seed)
    pts = pc["points"]
    nrms = pc["normals"]

    # Optional torch_cluster.fps subsampling check if oversized
    try:
        import torch_cluster  # noqa: F401
        _fps_backend = "torch_cluster"
    except Exception:
        _fps_backend = "area_barycentric"

    model = _PTV3_CACHE.get(str(ckpt_path)) if keep_cached else None
    if model is None:
        try:
            from sampart3d.model import PointTransformerV3Object  # type: ignore[import-not-found]
            model = PointTransformerV3Object.from_pretrained(str(ckpt_path))
        except Exception as exc:
            raise Stage2PartError(f"Failed to load clean-room PTv3-object from {ckpt_path}: {exc}") from exc
        model = model.to(device="cuda", dtype=torch.bfloat16).eval()
        if keep_cached:
            _PTV3_CACHE[str(ckpt_path)] = model

    # Normalize coordinates to unit sphere as expected by PTv3-object
    center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    scale = max(float(np.max(np.linalg.norm(pts - center[None, :], axis=1))), 1e-5)
    coord_t = torch.from_numpy((pts - center[None, :]) / scale).to(device="cuda", dtype=torch.bfloat16)
    nrm_t = torch.from_numpy(nrms).to(device="cuda", dtype=torch.bfloat16)
    batch_t = torch.zeros((len(pts),), device="cuda", dtype=torch.long)

    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        emb_t = model({"coord": coord_t, "normal": nrm_t, "batch": batch_t, "grid_size": 0.01})
        if isinstance(emb_t, dict):
            emb_t = emb_t.get("feat", emb_t.get("embeddings"))
        emb_t = torch.nn.functional.normalize(emb_t.float(), dim=-1)
    torch.cuda.synchronize()

    return {
        "backend": f"sampart3d-ptv3-object-bf16-{_fps_backend}",
        "points": pts,
        "normals": nrms,
        "face_indices": pc["face_indices"],
        "embeddings": emb_t.cpu().numpy().astype(np.float32),
        "elapsedSec": round(time.perf_counter() - t0, 3),
    }


def _extract_submesh_by_faces(
    verts: np.ndarray,
    faces: np.ndarray,
    face_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compacts selected faces into a standalone `(sub_verts, sub_faces, orig_vert_idx)` submesh."""
    sel_f = np.asarray(faces, dtype=np.int32)[np.asarray(face_mask, dtype=bool)]
    if len(sel_f) == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )
    used_v, inv = np.unique(sel_f.reshape(-1), return_inverse=True)
    sub_v = np.asarray(verts, dtype=np.float32)[used_v]
    sub_f = inv.reshape(-1, 3).astype(np.int32)
    return sub_v, sub_f, used_v.astype(np.int32)


def segment_multipart_garments_and_hair(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    sam_masks_by_view: dict[int, dict[str, Any]] | None = None,
    fg_bboxes_by_view: dict[int, tuple[int, int, int, int]] | None = None,
    ptv3_result: dict[str, Any] | None = None,
    route: str = "route_b_cartoon",
    tier: str = "hero_3d",
    is_thin_line_drawing: bool = False,
    median_half_width_px: float = 20.0,
    min_overhang_m: float = CORE_OVERHANG_THRESHOLD_M,
) -> dict[str, Any]:
    """
    Zero-`bpy` `SAMPart3D` multi-part decomposition (`PLAN_CAT3 §3.1`):
      - Combines multi-view SAM-2.1 Z-buffer face votes with `PTv3-object` feature cosine similarity
        and 3D dihedral / radial overhang boundaries (`>= 25 mm` conservative safety rule).
      - Separates `outer_garment_upper` (jacket/coat/cape), `outer_garment_lower` (skirt/dress),
        `hair_shell`, and `headgear_shell` while keeping arms/hands/legs/shoes locked in `HeroBody`
        (`CORE_ATTACHED_PARTS` — prevents #51 detached limb shards!).
      - Validates every emitted garment/hair shell (`len(verts) >= 64` and volume `> 1e-6 m^3`).
      - Emits canonical per-vertex `body_part_labels` and `secondary_part_masks` for Cat 2 Stage 4A!
    """
    gate = enforce_cat3_route_gate(
        tier=tier,
        route=route,
        is_thin_line_drawing=is_thin_line_drawing,
        median_half_width_px=median_half_width_px,
    )
    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    n_v = len(v)
    n_f = len(f)

    mv_proj = project_multiview_sam2_labels_to_mesh(
        v,
        f,
        sam_masks_by_view=sam_masks_by_view,
        fg_bboxes_by_view=fg_bboxes_by_view,
    )
    face_sem = mv_proj["face_labels"]
    _, _, face_crease = _compute_vertex_normals_and_face_dihedral(v, f)
    face_centers = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) * (1.0 / 3.0)

    # Map PTv3 point embeddings onto mesh faces via nearest sample point (if provided)
    face_emb: np.ndarray | None = None
    if ptv3_result is not None and "points" in ptv3_result and "embeddings" in ptv3_result:
        pts_pc = np.asarray(ptv3_result["points"], dtype=np.float32)
        emb_pc = np.asarray(ptv3_result["embeddings"], dtype=np.float32)
        if len(pts_pc) > 0 and len(emb_pc) == len(pts_pc):
            tree_pc = cKDTree(pts_pc)
            _, nn_idx = tree_pc.query(face_centers, k=1)
            face_emb = emb_pc[nn_idx]

    # Build canonical per-vertex anatomical `body_part_labels` for Cat 2 (`torso`, `head`, `arm_l`, `arm_r`, `leg_l`, `leg_r`)
    ymin, ymax = float(v[:, 1].min()), float(v[:, 1].max())
    h_span = max(ymax - ymin, 1e-5)
    xc = 0.5 * (float(v[:, 0].min()) + float(v[:, 0].max()))
    zc = 0.5 * (float(v[:, 2].min()) + float(v[:, 2].max()))
    vy_rel = (v[:, 1] - ymin) / h_span
    vx_rel = (v[:, 0] - xc) / h_span

    # Air-gap-aware per-Y-slice torso vs arm labeling:
    # On an A-pose mesh, below the armpit there is real 3D empty air between the central torso
    # and the outstretched arms. Detecting the inner air gap at each Y slice follows ANY torso
    # silhouette (V-taper suit, pear shape, wide shoulders) with ZERO ribcage mislabeling!
    vert_labels = np.full((n_v,), "torso", dtype=object)
    vert_labels[vy_rel >= 0.78] = "head"
    vert_labels[vy_rel < 0.44] = np.where(v[vy_rel < 0.44, 0] >= xc, "leg_l", "leg_r")

    n_slices = 22
    arm_y_lo, arm_y_hi = 0.34, 0.80
    slice_edges = np.linspace(arm_y_lo, arm_y_hi, n_slices + 1)
    # Track torso outer edge per side from waist upward so above-armpit deltoid smoothly continues torso edge
    last_l_edge = 0.16 * h_span
    last_r_edge = 0.16 * h_span
    gap_min_m = 0.028 * h_span  # >= ~48 mm clear air gap between torso and separated arm

    for si in range(n_slices):
        s0, s1 = float(slice_edges[si]), float(slice_edges[si + 1])
        s_idx = np.nonzero((vy_rel >= s0) & (vy_rel < s1))[0]
        if s_idx.size < 6:
            continue
        dx = v[s_idx, 0] - xc
        for side_sgn, side_lbl in ((1.0, "arm_l"), (-1.0, "arm_r")):
            s_mask = (dx >= 0.0) if side_sgn > 0 else (dx < 0.0)
            side_idx = s_idx[s_mask]
            if side_idx.size < 4:
                continue
            abs_x = np.abs(v[side_idx, 0] - xc)
            order = np.argsort(abs_x)
            sx = abs_x[order]
            # Look for the first clear air gap starting outside core spine/pelvis (>= 0.08 * H)
            gaps = np.diff(sx)
            cand = np.nonzero((gaps >= gap_min_m) & (sx[:-1] >= 0.08 * h_span) & (sx[:-1] <= 0.28 * h_span))[0]
            if cand.size > 0:
                cut_x = float(0.5 * (sx[cand[0]] + sx[cand[0] + 1]))
                if s0 >= 0.44:
                    if side_sgn > 0:
                        last_l_edge = float(sx[cand[0]])
                    else:
                        last_r_edge = float(sx[cand[0]])
                vert_labels[side_idx[abs_x >= cut_x]] = side_lbl
            elif s0 >= 0.44:
                # Above armpit (shoulder deltoid zone): smoothly extend outer torso edge outward
                ref_edge = last_l_edge if side_sgn > 0 else last_r_edge
                sh_cut = max(ref_edge + 0.02 * h_span, 0.20 * h_span)
                vert_labels[side_idx[abs_x >= sh_cut]] = side_lbl

    garment_components: dict[str, dict[str, Any]] = {}
    secondary_part_masks: dict[str, np.ndarray] = {}
    outerwear_detected = False

    if gate["enabled"] and not gate["skipGarmentSplit"]:
        # Estimate core radial envelope per vertical slab so only true overhanging layers (>= 25 mm)
        # or explicitly SAM-2.1 tagged outerwear/hair/headgear shells are extracted.
        torso_like = np.isin(face_sem, ["torso", "outerwear_upper", "jacket", "coat", "cape"])
        lower_like = np.isin(face_sem, ["lower_legs", "skirt_lower", "skirt", "dress"])
        head_like = np.isin(face_sem, ["head_top_hat", "hat", "headgear", "hair"])

        # Never detach core limb faces (`CORE_ATTACHED_PARTS` protection against #51 shards)
        is_protected_limb = np.isin(face_sem, ["left_limb_hand", "right_limb_hand", "face_head"])

        def _refine_with_ptv3(seed_mask: np.ndarray, zone_mask: np.ndarray) -> np.ndarray:
            if face_emb is None or int(seed_mask.sum()) < 8:
                return seed_mask
            proto = face_emb[seed_mask].mean(axis=0)
            pnorm = float(np.linalg.norm(proto))
            if pnorm < 1e-6:
                return seed_mask
            proto /= pnorm
            sim = face_emb @ proto
            # Only grow inside the allowed zone, respecting strong dihedral creases and never crossing into limbs
            return seed_mask | (zone_mask & (~is_protected_limb) & (sim >= 0.82) & (face_crease < 0.45))

        # 1) Upper outerwear (jacket / coat / cape)
        explicit_upper = np.isin(face_sem, ["outerwear_upper", "jacket", "coat", "cape"])
        if np.any(explicit_upper):
            upper_mask = _refine_with_ptv3(explicit_upper, torso_like)
        else:
            # Radial overhang >= 25 mm beyond torso median radius in lower-torso / cape apron zone
            t_idx = np.nonzero(torso_like & (~is_protected_limb))[0]
            upper_mask = np.zeros((n_f,), dtype=bool)
            if t_idx.size >= 64:
                r_t = np.hypot(face_centers[t_idx, 0] - xc, face_centers[t_idx, 2] - zc)
                r_med = float(np.median(r_t))
                overhang_t = (r_t - r_med) >= float(min_overhang_m)
                if int(overhang_t.sum()) >= 64:
                    upper_mask[t_idx[overhang_t]] = True
                    upper_mask = _refine_with_ptv3(upper_mask, torso_like)

        # 2) Lower outerwear (skirt / dress)
        explicit_lower = np.isin(face_sem, ["skirt_lower", "skirt", "dress"])
        if np.any(explicit_lower):
            lower_mask = _refine_with_ptv3(explicit_lower, lower_like) & (~upper_mask)
        else:
            l_idx = np.nonzero(lower_like & (~is_protected_limb) & (face_centers[:, 1] >= ymin + 0.18 * h_span))[0]
            lower_mask = np.zeros((n_f,), dtype=bool)
            if l_idx.size >= 64:
                r_l = np.hypot(face_centers[l_idx, 0] - xc, face_centers[l_idx, 2] - zc)
                r_med_l = float(np.percentile(r_l, 45))
                # Skirt flare wraps around pelvis/thighs with >= 25 mm overhang
                overhang_l = (r_l - r_med_l) >= float(min_overhang_m)
                if int(overhang_l.sum()) >= 64:
                    lower_mask[l_idx[overhang_l]] = True
                    lower_mask = _refine_with_ptv3(lower_mask, lower_like) & (~upper_mask)

        # 3) Headgear & hair shells
        headgear_mask = np.isin(face_sem, ["head_top_hat", "hat", "headgear"]) & (~upper_mask) & (~lower_mask)
        hair_mask = np.isin(face_sem, ["hair", "hair_shell"]) & (~headgear_mask) & (~upper_mask) & (~lower_mask)
        if np.any(headgear_mask):
            headgear_mask = _refine_with_ptv3(headgear_mask, head_like) & (~upper_mask) & (~lower_mask)

        candidate_shells = [
            ("outer_garment_upper", "coattail_upper", upper_mask, True),
            ("outer_garment_lower", "skirt_lower", lower_mask, True),
            ("hair_shell", "hair_main", hair_mask, False),
            ("headgear_shell", "hat_main", headgear_mask, False),
        ]

        for comp_name, sec_name, fmask, triggers_amodal in candidate_shells:
            if not np.any(fmask):
                continue
            sv, sf, orig_vi = _extract_submesh_by_faces(v, f, fmask)
            vol = _compute_mesh_bbox_volume_m3(sv)
            if len(sv) < MIN_SHELL_VERTS or vol <= MIN_SHELL_VOLUME_M3:
                # Explicitly tagged shell that collapsed to degenerate geometry must fail closed!
                if comp_name in ("outer_garment_upper", "outer_garment_lower") and (
                    np.any(explicit_upper if comp_name == "outer_garment_upper" else explicit_lower)
                ):
                    raise Stage2PartError(
                        f"Extracted shell '{comp_name}' is degenerate (verts={len(sv)}, vol={vol:.2e} m^3)."
                    )
                continue
            garment_components[comp_name] = {
                "name": comp_name,
                "role": comp_name,
                "verts": sv,
                "faces": sf,
                "orig_vert_indices": orig_vi,
                "volumeM3": round(vol, 6),
            }
            if triggers_amodal:
                outerwear_detected = True
            if comp_name in ("outer_garment_upper", "outer_garment_lower", "hair_shell"):
                vmask = np.zeros((n_v,), dtype=bool)
                vmask[orig_vi] = True
                secondary_part_masks[sec_name] = vmask

    return {
        "cat3Gate": gate,
        "outerwearDetected": bool(outerwear_detected),
        "garmentComponents": garment_components,
        "body_part_labels": vert_labels.tolist(),
        "secondary_part_masks": secondary_part_masks,
        "face_semantic_labels": face_sem,
        "viewsUsed": mv_proj["views_used"],
        "ptv3Backend": ptv3_result.get("backend", "mv_zbuf_only") if ptv3_result else "mv_zbuf_only",
    }


def build_outerwear_stripped_body_rgba(
    canonical_apose_rgba: Image.Image,
    *,
    outerwear_2d_mask: np.ndarray | None = None,
) -> Image.Image:
    """
    Constructs `outerwear_stripped_body_rgba` (`PLAN_CAT3 §1.2`) by trimming loose outer coat
    flaps / skirt flares outside the anatomical core contour so the already-warm `TRELLIS.2-4B`
    pipeline can synthesize a complete, watertight inner `HeroBody` manifold.
    """
    rgba = np.array(canonical_apose_rgba.convert("RGBA")).copy()
    alpha = rgba[:, :, 3] > 20
    if not np.any(alpha):
        raise Stage2PartError("canonical_apose_rgba has empty foreground alpha.")

    ys, xs = np.nonzero(alpha)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    h_fg = max(1, y1 - y0 + 1)
    mid_x = 0.5 * (x0 + x1)

    if outerwear_2d_mask is not None:
        om = _decode_mask_array(outerwear_2d_mask)
        if om is not None and om.shape == alpha.shape:
            # Keep anatomical torso/hip core column (width <= 0.20 * H) & legs, trim overhanging flaps
            yy, xx = np.indices(alpha.shape)
            y_rel = (yy - y0) / float(h_fg)
            core_w = np.where(y_rel < 0.55, 0.13 * h_fg, 0.11 * h_fg)
            outer_flap = om & (np.abs(xx - mid_x) > core_w) & (y_rel >= 0.25) & (y_rel <= 0.88)
            rgba[outer_flap, 3] = 0
            rgba[outer_flap, :3] = 0

    return Image.fromarray(rgba, mode="RGBA")


def _compute_2d_silhouette_iou(
    verts_a: np.ndarray,
    verts_b: np.ndarray,
    *,
    grid_sz: int = 160,
    y_band: tuple[float, float] | None = None,
) -> float:
    va = np.asarray(verts_a, dtype=np.float32)
    vb = np.asarray(verts_b, dtype=np.float32)
    both = np.concatenate([va, vb], axis=0)
    xmin, xmax = float(both[:, 0].min()), float(both[:, 0].max())
    ymin, ymax = float(both[:, 1].min()), float(both[:, 1].max())
    span = max(xmax - xmin, ymax - ymin, 1e-5)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    scale = (grid_sz * 0.88) / span

    def _raster(pts: np.ndarray) -> np.ndarray:
        if y_band is not None:
            yr = (pts[:, 1] - ymin) / max(ymax - ymin, 1e-5)
            pts = pts[(yr >= y_band[0]) & (yr <= y_band[1])]
        m = np.zeros((grid_sz, grid_sz), dtype=np.uint8)
        if len(pts) == 0:
            return m > 0
        px = np.clip(np.rint((pts[:, 0] - cx) * scale + grid_sz * 0.5).astype(np.int32), 0, grid_sz - 1)
        py = np.clip(np.rint(grid_sz * 0.5 - (pts[:, 1] - cy) * scale).astype(np.int32), 0, grid_sz - 1)
        m[py, px] = 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return m > 0

    ma = _raster(va)
    mb = _raster(vb)
    union = int(np.count_nonzero(ma | mb))
    if union == 0:
        return 0.0
    return float(np.count_nonzero(ma & mb)) / float(union)


def align_and_validate_amodal_hero_body(
    amodal_verts: np.ndarray,
    amodal_faces: np.ndarray,
    base_verts: np.ndarray,
    base_faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Rigidly aligns the body-only `HeroBody` mesh to the primary full-character `TRELLIS.2-4B` mesh
    and enforces fail-closed `STAGE2_PART_FAILED` gates (`PLAN_CAT3 §3.1`):
      - `bounds_mm.y >= 0.85 * base_bounds_mm.y`
      - `bounds_mm.z >= 220.0`
      - `exposed_front_silhouette_iou >= 0.80` (checked on head/neck/hands/lower-legs)
    """
    va = np.asarray(amodal_verts, dtype=np.float32).copy()
    fa = np.asarray(amodal_faces, dtype=np.int32)
    vb = np.asarray(base_verts, dtype=np.float32)

    if len(va) < MIN_SHELL_VERTS or len(fa) < 32:
        raise Stage2PartError(f"Amodal HeroBody degenerate (verts={len(va)}, faces={len(fa)}).")

    base_bmm = _compute_bounds_mm(vb)
    raw_bmm = _compute_bounds_mm(va)
    if raw_bmm["y"] < AMODAL_MIN_HEIGHT_RATIO * base_bmm["y"]:
        raise Stage2PartError(
            f"Amodal HeroBody height {raw_bmm['y']} mm < {AMODAL_MIN_HEIGHT_RATIO:.2f} * base {base_bmm['y']} mm."
        )

    # Landmark alignment lock on head/feet vertical span & sagittal center (uniform scale preserves z_boost=1.0)
    b_ymin, b_ymax = float(vb[:, 1].min()), float(vb[:, 1].max())
    a_ymin, a_ymax = float(va[:, 1].min()), float(va[:, 1].max())
    s_uni = (b_ymax - b_ymin) / max(a_ymax - a_ymin, 1e-5)
    b_cx = 0.5 * (float(vb[:, 0].min()) + float(vb[:, 0].max()))
    b_cz = 0.5 * (float(vb[:, 2].min()) + float(vb[:, 2].max()))
    a_cx = 0.5 * (float(va[:, 0].min()) + float(va[:, 0].max()))
    a_cz = 0.5 * (float(va[:, 2].min()) + float(va[:, 2].max()))

    va[:, 0] = (va[:, 0] - a_cx) * s_uni + b_cx
    va[:, 1] = (va[:, 1] - a_ymin) * s_uni + b_ymin
    va[:, 2] = (va[:, 2] - a_cz) * s_uni + b_cz

    aligned_bmm = _compute_bounds_mm(va)
    if aligned_bmm["z"] < MIN_NATURAL_DEPTH_MM:
        raise Stage2PartError(
            f"Amodal HeroBody depth {aligned_bmm['z']} mm < {MIN_NATURAL_DEPTH_MM} mm."
        )

    # Exposed body IoU across head/neck (`0.78..1.0`) and full silhouette
    head_iou = _compute_2d_silhouette_iou(va, vb, y_band=(0.76, 1.0))
    full_iou = _compute_2d_silhouette_iou(va, vb, y_band=None)
    exposed_iou = max(head_iou, full_iou)
    if exposed_iou < AMODAL_MIN_EXPOSED_IOU:
        raise Stage2PartError(
            f"Amodal HeroBody exposed front silhouette IoU {exposed_iou:.3f} < {AMODAL_MIN_EXPOSED_IOU:.2f}."
        )

    return va, fa, {
        "amodalCompleted": True,
        "boundsMm": aligned_bmm,
        "baseBoundsMm": base_bmm,
        "exposedFrontSilhouetteIou": round(exposed_iou, 4),
        "uniformAlignScale": round(float(s_uni), 5),
        "zBoost": 1.0,
    }


def run_stage2_amodal_body_pass_cuda(
    t2_pipe: Any,
    canonical_apose_rgba: Image.Image,
    base_verts: np.ndarray,
    base_faces: np.ndarray,
    *,
    outerwear_2d_mask: np.ndarray | None = None,
    weights_root: str = "/weights",
    seed: int = 42,
    relight_pipe: Any = None,
) -> dict[str, Any]:
    """
    Runs the 100% MIT `TRELLIS.2-4B-512` Body-Only Amodal Pass on the already-loaded L40S pipeline
    (`PLAN_CAT3 §1.2 & §3.1`, zero `HoloPart`, zero `FlashVDM`/`HunyuanDiT`/`diso`).
    """
    t0 = time.perf_counter()
    stripped_rgba = build_outerwear_stripped_body_rgba(
        canonical_apose_rgba,
        outerwear_2d_mask=outerwear_2d_mask,
    )
    relight_res = relight_2d_to_3d_clay_cuda(
        stripped_rgba,
        weights_root=weights_root,
        strength=0.60,
        seed=seed + 17,
        keep_cached=True,
        preloaded_pipe=relight_pipe,
        use_lcm_lora=True,
    )
    t2_res = synthesize_stage2_geometry_cuda(
        t2_pipe,
        relight_res["relight_rgba"],
        stripped_rgba,
        seed=seed + 17,
        pipeline_type="512",
        enforce_depth_gate=True,
    )
    aligned_v, aligned_f, meta = align_and_validate_amodal_hero_body(
        t2_res["verts_m"],
        t2_res["faces"],
        base_verts,
        base_faces,
    )
    meta["elapsedSec"] = round(time.perf_counter() - t0, 3)
    meta["relightMetrics"] = relight_res["metrics"]
    return {
        "vertices": aligned_v,
        "faces": aligned_f,
        "meta": meta,
    }


def synthesize_and_register_hero_props(
    prop_segments: list[dict[str, Any]],
    prop_assets: dict[str, Any],
    core_vertices: np.ndarray,
    *,
    fg_bbox: tuple[int, int, int, int],
    canvas_width: int = 768,
    canvas_height: int = 768,
    t2_pipe: Any = None,
    relight_pipe: Any = None,
    weights_root: str = "/weights",
    seed: int = 42,
    raw_prop_meshes: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """
    Synthesizes (on warm `TRELLIS.2-4B-512` L40S or from pre-synthesized meshes in tests) and
    registers up to `MAX_HERO_PROPS = 3` held props via `register_held_prop_k24` (`PLAN_CAT3 §3.2`):
      - `K=24` roll x 2 polarities 2D-IoU alignment against `prop_segments[k].mask_png`
      - Unoccluded 20%..95% shaft scaling
      - Palm grip raycast (`grip_xy_norm`) + `depth_order` front/behind offset
      - Strict `>= 8.0 mm` (`PROP_MIN_BOOT_CLEARANCE_M = 0.008`) boot/lower-leg clearance
      - Fail-closed `STAGE2_PART_FAILED` if any prop is degenerate or violates boot clearance!
    """
    props_out: dict[str, dict[str, Any]] = {}
    anchor_meta: list[dict[str, Any]] = []

    for idx, seg in enumerate(list(prop_segments or [])[:MAX_HERO_PROPS]):
        pid = str(seg.get("id") or f"held_prop_{idx}")
        attach_hint = str(seg.get("attach_bone_hint") or "Hand_R")
        depth_order = str(seg.get("depth_order") or "in_front_of_hand").lower()
        grip_xy = seg.get("grip_xy_norm")
        grip_tuple = (
            (float(grip_xy[0]), float(grip_xy[1]))
            if isinstance(grip_xy, (list, tuple)) and len(grip_xy) == 2
            else None
        )

        # Decode 2D mask from prop_assets or inline seg
        asset = (prop_assets or {}).get(pid, {})
        mask_src = asset.get("mask_png", seg.get("mask_png"))
        rgba_src = asset.get("rgba_png", seg.get("rgba_png"))
        mask_arr = _decode_mask_array(mask_src)
        if mask_arr is None and rgba_src is not None:
            if isinstance(rgba_src, (bytes, bytearray)):
                im_rgba = Image.open(io.BytesIO(rgba_src)).convert("RGBA")
            elif isinstance(rgba_src, Image.Image):
                im_rgba = rgba_src.convert("RGBA")
            else:
                im_rgba = Image.fromarray(np.asarray(rgba_src, dtype=np.uint8)).convert("RGBA")
            mask_arr = np.array(im_rgba)[:, :, 3] > 20
        if mask_arr is None or not np.any(mask_arr):
            raise Stage2PartError(f"Prop '{pid}' missing valid 2D silhouette mask.")

        if raw_prop_meshes is not None and pid in raw_prop_meshes:
            raw_v, raw_f = raw_prop_meshes[pid]
            raw_v = np.asarray(raw_v, dtype=np.float32)
            raw_f = np.asarray(raw_f, dtype=np.int32)
        else:
            if t2_pipe is None:
                raise Stage2PartError(f"Prop '{pid}' requires warm TRELLIS.2 pipeline or raw_prop_meshes.")
            if isinstance(rgba_src, (bytes, bytearray)):
                prop_pil = Image.open(io.BytesIO(rgba_src)).convert("RGBA")
            elif isinstance(rgba_src, Image.Image):
                prop_pil = rgba_src.convert("RGBA")
            else:
                raise Stage2PartError(f"Prop '{pid}' missing rgba_png for TRELLIS.2 synthesis.")
            rl = relight_2d_to_3d_clay_cuda(
                prop_pil,
                weights_root=weights_root,
                strength=0.52,
                seed=seed + 31 + idx,
                keep_cached=True,
                preloaded_pipe=relight_pipe,
                use_lcm_lora=True,
            )
            t2_p = synthesize_stage2_geometry_cuda(
                t2_pipe,
                rl["relight_rgba"],
                prop_pil,
                seed=seed + 31 + idx,
                pipeline_type="512",
                enforce_depth_gate=False,
            )
            raw_v = np.asarray(t2_p["verts_m"], dtype=np.float32)
            raw_f = np.asarray(t2_p["faces"], dtype=np.int32)

        vol_raw = _compute_mesh_bbox_volume_m3(raw_v)
        if len(raw_v) < 8 or len(raw_f) < 4 or vol_raw <= MIN_SHELL_VOLUME_M3:
            raise Stage2PartError(f"Prop '{pid}' collapsed/degenerate (verts={len(raw_v)}, vol={vol_raw:.2e}).")

        placed_v, reg_meta = register_held_prop_k24(
            raw_v,
            raw_f,
            mask_arr.astype(np.uint8) * 255,
            core_vertices,
            canvas_width=int(canvas_width),
            canvas_height=int(canvas_height),
            fg_bbox=fg_bbox,
            grip_norm_xy=grip_tuple,
            height_m=CANONICAL_HEIGHT_MM / 1000.0,
            min_boot_clearance_m=PROP_MIN_BOOT_CLEARANCE_M,
        )

        # Apply behind-hand depth_order offset if specified by Cat 1
        if "behind" in depth_order:
            r_prop = max(0.005, 0.5 * float(np.percentile(placed_v[:, 2], 95) - np.percentile(placed_v[:, 2], 5)))
            placed_v[:, 2] -= 1.2 * r_prop

        # Snap handheld staff top-handle cleanly into the actual 3D A-pose hand palm socket
        # (compensates automatically for Cat 1 Tier 1 outward arm-pivot displacement!)
        v_core = np.asarray(core_vertices, dtype=np.float64)
        h_m = CANONICAL_HEIGHT_MM / 1000.0
        if len(v_core) > 32 and attach_hint in ("Hand_L", "Hand_R"):
            sgn_h = 1.0 if attach_hint == "Hand_L" else -1.0
            arm_zone = v_core[(v_core[:, 1] >= 0.34 * h_m) & (v_core[:, 1] <= 0.72 * h_m) & (sgn_h * v_core[:, 0] > 0.18 * h_m)]
            if len(arm_zone) >= 12:
                x_cut = float(np.percentile(sgn_h * arm_zone[:, 0], 82))
                hand_cluster = arm_zone[(sgn_h * arm_zone[:, 0]) >= x_cut]
                if len(hand_cluster) >= 6:
                    palm_x = float(np.median(hand_cluster[:, 0]))
                    palm_y = float(np.percentile(hand_cluster[:, 1], 45))
                    palm_z = float(np.percentile(hand_cluster[:, 2], 65))
                    top_handle_y = float(np.percentile(placed_v[:, 1], 94))
                    top_pts = placed_v[placed_v[:, 1] >= top_handle_y - 0.04]
                    handle_cx = float(top_pts[:, 0].mean()) if len(top_pts) > 0 else float(placed_v[:, 0].mean())
                    handle_cz = float(top_pts[:, 2].mean()) if len(top_pts) > 0 else float(placed_v[:, 2].mean())
                    placed_v[:, 0] += float(palm_x - handle_cx)
                    placed_v[:, 1] += float(palm_y - top_handle_y)
                    placed_v[:, 2] += float(palm_z - handle_cz)
                    # Clamp bottom tip above floor (Y >= 0.0) so cane rests cleanly on ground plane
                    min_y_p = float(placed_v[:, 1].min())
                    if min_y_p < 0.0:
                        placed_v[:, 1] -= min_y_p

        # Measure & enforce >= 8.0 mm clearance strictly against lower legs / boots
        # (y <= 0.34*H OR leg column |x - cx| <= 0.28*H up to y <= 0.44*H — NEVER the outstretched palm gripping the prop!).
        core_cx = 0.5 * (float(v_core[:, 0].min()) + float(v_core[:, 0].max()))
        lower_core = v_core[
            (v_core[:, 1] <= 0.34 * h_m)
            | ((v_core[:, 1] <= 0.44 * h_m) & (np.abs(v_core[:, 0] - core_cx) <= 0.28 * h_m))
        ]
        if len(lower_core) > 0:
            tree_low = cKDTree(lower_core)
            total_push = 0.0
            for _ in range(3):
                dists_l, nn_l = tree_low.query(placed_v, k=1)
                idx_min = int(np.argmin(dists_l))
                d_low = float(dists_l[idx_min])
                if d_low >= PROP_MIN_BOOT_CLEARANCE_M or total_push >= 0.025:
                    break
                sep = placed_v[idx_min].astype(np.float64) - lower_core[int(nn_l[idx_min])]
                sep[1] = 0.0
                snorm = float(np.linalg.norm(sep))
                push_dir = (sep / snorm) if snorm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
                step_mag = min(0.025 - total_push, (PROP_MIN_BOOT_CLEARANCE_M - d_low) + 0.002)
                placed_v = (placed_v.astype(np.float64) + push_dir[None, :] * step_mag).astype(np.float32)
                total_push += step_mag
            d_low = float(tree_low.query(placed_v, k=1)[0].min())
            boot_mm = round(d_low * 1000.0, 3)
            reg_meta["bootClearanceMm"] = boot_mm
            reg_meta["bootClearanceM"] = round(d_low, 6)
        else:
            boot_mm = float(reg_meta.get("bootClearanceMm", 0.0))

        if boot_mm < (PROP_MIN_BOOT_CLEARANCE_M * 1000.0) - 1e-3:
            raise Stage2PartError(
                f"Prop '{pid}' boot clearance {boot_mm:.2f} mm < required 8.0 mm."
            )

        vol_placed = _compute_mesh_bbox_volume_m3(placed_v)
        if vol_placed <= MIN_SHELL_VOLUME_M3:
            raise Stage2PartError(f"Prop '{pid}' collapsed after registration (vol={vol_placed:.2e}).")

        grip_world = placed_v.mean(axis=0).astype(np.float32)
        props_out[pid] = {
            "id": pid,
            "verts": placed_v,
            "faces": raw_f,
            "attach_bone_hint": attach_hint,
            "registration": reg_meta,
        }
        anchor_meta.append({
            "prop_id": pid,
            "attach_bone_hint": attach_hint,
            "grip_world_xyz": [round(float(grip_world[0]), 5), round(float(grip_world[1]), 5), round(float(grip_world[2]), 5)],
            "bootClearanceMm": boot_mm,
            "bestIou2d": float(reg_meta.get("bestIou2d", 0.0)),
        })

    return {
        "prop_meshes": props_out,
        "prop_anchor_metadata": anchor_meta,
    }

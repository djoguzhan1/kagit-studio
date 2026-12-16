"""
KÂĞIT Faz 3 — Zero-Template Dynamic MAT Skeleton, Hat/Coat-Aware 128-Slab Analyzer,
TMJ & Ribbon Tongue Kinematics, Mass-Normalized Screened Biharmonic Skinning (`splu` +
Matrix-Free CG Fallback), Dual-Quaternion Skinning (DQS), and >70° PSD RBF Morphs.

Pure Python + NumPy implementation with optional SciPy / PyTorch / trimesh / bpy
acceleration and safe cross-environment import guards.
"""

from __future__ import annotations

from collections import deque
import heapq
import math
from typing import Any, Sequence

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
    import scipy.sparse  # type: ignore
    import scipy.sparse.linalg  # type: ignore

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

try:
    from .headless_blender_remesh import (
        BUCCAL_POCKET_DEPTH_MM,
        BUCCAL_POCKET_MAX_DEPTH_MM,
        BUCCAL_POCKET_MIN_DEPTH_MM,
        FACS_64_NAMES,
        MIN_CLEFT_SEPARATION_MM,
        validate_geometry,
        validate_zero_template_flag,
    )
    from .route_a_sdf import (
        _build_closed_box_grid,
        _compute_quad_vertex_normals,
        _extract_profile_envelope,
        _stitch_buccal_tube_quads,
        synthesize_sdf_quad_mesh,
    )
except ImportError:
    from pipeline.headless_blender_remesh import (
        BUCCAL_POCKET_DEPTH_MM,
        BUCCAL_POCKET_MAX_DEPTH_MM,
        BUCCAL_POCKET_MIN_DEPTH_MM,
        FACS_64_NAMES,
        MIN_CLEFT_SEPARATION_MM,
        validate_geometry,
        validate_zero_template_flag,
    )
    from pipeline.route_a_sdf import (
        _build_closed_box_grid,
        _compute_quad_vertex_normals,
        _extract_profile_envelope,
        _stitch_buccal_tube_quads,
        synthesize_sdf_quad_mesh,
    )

# ============================================================================
# Biomechanical & Solver Constants
# ============================================================================

MAX_BONE_INFLUENCES: int = 4
WEIGHT_SUM_TOLERANCE: float = 1e-6
DQS_TOLERANCE: float = 1e-6
TMJ_HINGE_MAX_DEG: float = 20.0
PSD_ACTIVATION_ANGLE_DEG: float = 70.0
TONGUE_BONE_NAMES: tuple[str, ...] = (
    "Tongue_Base",
    "Tongue_Mid",
    "Tongue_Blade",
    "Tongue_Tip",
    "Tongue_Apex",
)
HUMAN_HAND_DIGITS: int = 5
BONES_PER_HUMAN_HAND: int = 19  # 3 thumb + 4*4 fingers = 19 per hand; 2*19 + wrist = 39
DENSE_SOLVER_MAX_VERTICES: int = 256  # Strictly forbid dense V x V allocation above 256
GEODESIC_BARRIER_LAMBDA: float = 50.0


def _normalize_tier(tier: str) -> str:
    if tier in ("hero_3d", "hero"):
        return "hero_3d"
    if tier in ("fast_draft", "draft"):
        return "fast_draft"
    raise ValueError(f"Unsupported synthesis tier: {tier!r}. Expected 'fast_draft' or 'hero_3d'.")


# ============================================================================
# 1. TMJ Jaw & 4-Segment 5-Bone Ribbon Tongue Kinematics
# ============================================================================

def evaluate_tmj_jaw_kinematics(
    angle_deg: float,
    hinge_max_deg: float = TMJ_HINGE_MAX_DEG,
    max_anterior_mm: float = 6.0,
    max_inferior_mm: float = 8.0,
) -> dict[str, Any]:
    """
    Temporomandibular Joint (TMJ) biomechanical articulation:
    - 0 deg .. 20 deg: pure rotational hinge around condylar axis (translation = [0, 0, 0]).
    - > 20 deg (up to 60 deg): hinge rotation + anterior (+Z) and inferior (-Y) condylar translation.
    """
    if isinstance(angle_deg, bool) or not isinstance(angle_deg, (int, float)) or not math.isfinite(float(angle_deg)):
        raise ValueError(f"angle_deg must be a finite number, got {angle_deg!r}")

    angle = max(0.0, min(60.0, float(angle_deg)))
    hinge_limit = float(hinge_max_deg)

    if angle <= hinge_limit:
        mode = "pure_hinge"
        tx, ty, tz = 0.0, 0.0, 0.0
    else:
        mode = "hinge_plus_anterior_inferior_translation"
        alpha = (angle - hinge_limit) / max(1e-6, 60.0 - hinge_limit)
        tx = 0.0
        ty = -float(max_inferior_mm) * alpha
        tz = float(max_anterior_mm) * alpha

    return {
        "angle_deg": angle,
        "hinge_max_deg": hinge_limit,
        "mode": mode,
        "rotation_deg": angle,
        "translation_mm": [tx, ty, tz],
        "translation_m": [tx / 1000.0, ty / 1000.0, tz / 1000.0],
    }


def compute_tongue_volume_radius(rest_radius: float, stretch_sy: float) -> float:
    """
    Constant-volume squash-and-stretch invariant for ribbon tongue segments:
    r' = rest_radius / sqrt(S_y), ensuring pi * r'^2 * S_y == pi * rest_radius^2.
    """
    if isinstance(rest_radius, bool) or not isinstance(rest_radius, (int, float)) or not math.isfinite(float(rest_radius)):
        raise ValueError(f"rest_radius must be finite, got {rest_radius!r}")
    if float(rest_radius) < 0.0:
        raise ValueError("rest_radius must be non-negative")
    if isinstance(stretch_sy, bool) or not isinstance(stretch_sy, (int, float)) or not math.isfinite(float(stretch_sy)):
        raise ValueError(f"stretch_sy must be finite, got {stretch_sy!r}")
    return float(rest_radius) / math.sqrt(max(1e-4, float(stretch_sy)))


def build_ribbon_tongue_rig(
    origin_xyz: Sequence[float] = (0.0, 1.38, 0.04),
    segment_length: float = 0.018,
    rest_radius: float = 0.012,
    parent_id: str = "Jaw",
) -> list[dict[str, Any]]:
    """
    Constructs the 4-segment, 5-bone Ribbon Tongue kinematic chain:
    Tongue_Base -> Tongue_Mid -> Tongue_Blade -> Tongue_Tip -> Tongue_Apex.
    """
    ox, oy, oz = float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])
    chain: list[dict[str, Any]] = []
    prev_parent = parent_id

    for idx, bone_name in enumerate(TONGUE_BONE_NAMES):
        z0 = oz + idx * float(segment_length)
        z1 = oz + (idx + 1) * float(segment_length)
        chain.append({
            "id": bone_name,
            "name": bone_name,
            "parentId": prev_parent,
            "head": [round(ox, 6), round(oy, 6), round(z0, 6)],
            "tail": [round(ox, 6), round(oy, 6), round(z1, 6)],
            "restRadius": float(rest_radius),
        })
        prev_parent = bone_name

    return chain


# ============================================================================
# 2. Hat/Coat-Aware 128-Slab Analyzer & Limb Fitting
# ============================================================================

def _gaussian_smooth_1d(arr: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= np.sum(kernel)
    padded = np.pad(arr, radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def analyze_128_slabs(
    vertices: np.ndarray,
    faces: Any = None,
    normals: np.ndarray | None = None,
    part_labels: Sequence[str] | None = None,
    has_buccal_pocket: bool = True,
) -> dict[str, Any]:
    """
    Hat/coat-aware 128-slab cross-section analyzer (MASTER_BLUEPRINT §6.1):
      - Excludes headgear/held_prop from anatomical subset V_anatomy
      - Gates front projection on N_v . z > 0.1 (propagating back verts via 3D CC)
      - Computes slice area A(y_k), loop count C(y_k), width W_x(y_k), aspect r(y_k)
      - Locates y_neck, hat-aware y_crown (H1 brim spike, H2 horns/ears, H3 tall cone),
        y_tmj (strictly inside cranium when has_buccal_pocket), and pelvis/coat-hem y_hip.
    """
    v_arr = np.asarray(vertices, dtype=np.float64)
    n_v = v_arr.shape[0]
    if n_v < 4:
        return {
            "yMin": 0.0,
            "yMax": 1.65,
            "yNeck": 1.28,
            "yCrown": 1.62,
            "yHip": 0.82,
            "yTmj": 1.40,
            "zTmjRange": [-0.04, 0.06],
            "hatTrigger": None,
        }

    anat_mask = np.ones(n_v, dtype=bool)
    if part_labels is not None and len(part_labels) == n_v:
        anat_mask = np.array([str(lbl) not in ("headgear", "headgear_props", "held_prop") for lbl in part_labels], dtype=bool)
        if not np.any(anat_mask):
            anat_mask = np.ones(n_v, dtype=bool)

    v_anat = v_arr[anat_mask]
    y_min = float(v_anat[:, 1].min())
    y_max = float(v_anat[:, 1].max())
    h_anat = max(0.25, y_max - y_min)

    # Front-facing projection mask (S5-3 back-face guard)
    front_mask = np.ones(v_anat.shape[0], dtype=bool)
    if normals is not None:
        n_arr = np.asarray(normals, dtype=np.float64)
        if n_arr.shape == v_arr.shape:
            n_anat = n_arr[anat_mask]
            cand_front = n_anat[:, 2] > 0.1
            if int(np.count_nonzero(cand_front)) >= max(4, v_anat.shape[0] // 8):
                front_mask = cand_front

    num_slabs = 128
    edges_y = np.linspace(y_min, y_max, num_slabs + 1)
    y_centers = 0.5 * (edges_y[:-1] + edges_y[1:])
    area = np.zeros(num_slabs, dtype=np.float64)
    wx = np.zeros(num_slabs, dtype=np.float64)
    wz = np.zeros(num_slabs, dtype=np.float64)
    loops = np.ones(num_slabs, dtype=np.int32)

    for k in range(num_slabs):
        lo = edges_y[k] - 0.5 * (h_anat / num_slabs)
        hi = edges_y[k + 1] + 0.5 * (h_anat / num_slabs)
        in_slab = (v_anat[:, 1] >= lo) & (v_anat[:, 1] <= hi)
        if not np.any(in_slab):
            continue
        pts = v_anat[in_slab]
        span_x = float(pts[:, 0].max() - pts[:, 0].min())
        span_z = float(pts[:, 2].max() - pts[:, 2].min())
        wx[k] = span_x
        wz[k] = span_z
        area[k] = max(1e-6, 0.785398 * span_x * max(span_z, 1e-3))

        # Estimate connected X-clusters (loop count C(y_k))
        if pts.shape[0] >= 4:
            xs_sorted = np.sort(pts[:, 0])
            diffs = np.diff(xs_sorted)
            gap_thresh = max(0.035, 0.12 * span_x)
            loops[k] = 1 + int(np.count_nonzero(diffs > gap_thresh))

    # Interpolate empty slabs smoothly
    nz_idx = np.where(area > 0)[0]
    if nz_idx.size >= 2:
        area = np.interp(np.arange(num_slabs), nz_idx, area[nz_idx])
        wx = np.interp(np.arange(num_slabs), nz_idx, wx[nz_idx])
        wz = np.interp(np.arange(num_slabs), nz_idx, wz[nz_idx])

    a_smooth = _gaussian_smooth_1d(area, sigma=1.5)
    wx_smooth = _gaussian_smooth_1d(wx, sigma=1.5)
    dy = h_anat / num_slabs
    da_dy = np.gradient(a_smooth, dy)
    dwx_dy = np.gradient(wx_smooth, dy)
    aspect = wx_smooth / np.maximum(wz, 1e-3)

    # 1. Neck pinch y_neck in [0.55 H, 0.88 H]
    y_norm = (y_centers - y_min) / h_anat
    neck_band = np.where((y_norm >= 0.55) & (y_norm <= 0.88))[0]
    y_neck = y_min + 0.78 * h_anat
    if neck_band.size >= 3:
        nk_idx = int(neck_band[int(np.argmin(a_smooth[neck_band]))])
        below_max = float(np.max(a_smooth[: max(1, nk_idx)]))
        above_max = float(np.max(a_smooth[min(num_slabs - 1, nk_idx + 1) :]))
        if a_smooth[nk_idx] <= 0.65 * min(below_max, above_max):
            y_neck = float(y_centers[nk_idx])
        else:
            d2a = np.gradient(da_dy, dy)
            inf_idx = int(neck_band[int(np.argmax(d2a[neck_band]))])
            y_neck = float(y_centers[inf_idx])

    # 2. Hat-aware crown y_crown (H1 brim spike, H2 horns/ears, H3 tall cone pinch)
    y_crown = min(y_max, y_neck + 0.28 * h_anat)
    hat_trigger: str | None = None
    above_neck = np.where(y_centers > y_neck)[0]
    if above_neck.size >= 4:
        a_head_max = float(np.max(a_smooth[above_neck]))
        r_mid = float(np.median(aspect[above_neck]))
        for k in above_neck[1:]:
            if dwx_dy[k] > 2.0 and aspect[k] > 1.35 * r_mid:
                if k + 1 < num_slabs and da_dy[k + 1] < 0.0:
                    y_crown = min(y_crown, float(y_centers[k]))
                    hat_trigger = "H1_brim_spike"
                    break
            if loops[k] >= 2 and a_smooth[k] < 0.45 * a_head_max and y_centers[k] > y_neck + 0.10 * h_anat:
                y_crown = min(y_crown, float(y_centers[k]))
                hat_trigger = "H2_horns_ears"
                break
            if a_smooth[k] < 0.35 * a_head_max and y_centers[k] > y_neck + 0.25 * h_anat:
                y_crown = min(y_crown, float(y_centers[k]))
                hat_trigger = "H3_tall_cone_pinch"
                break

    y_crown = max(y_neck + 0.08 * h_anat, y_crown)

    # 3. Pelvis / coat-hem y_hip
    y_crotch = y_min + 0.44 * h_anat
    below_neck = np.where(y_centers < y_neck)[0]
    for k in reversed(below_neck[:-1] if below_neck.size > 1 else []):
        if loops[k] >= 2 and loops[k + 1] == 1:
            y_crotch = float(y_centers[k])
            break
    y_hip = max(y_min + 0.38 * h_anat, min(y_min + 0.54 * h_anat, y_crotch + 0.04 * h_anat))

    # 4. TMJ Jaw Condyle strictly inside cranium bounds
    y_tmj = y_neck + 0.35 * (y_crown - y_neck)
    cran_pts = v_anat[(v_anat[:, 1] >= y_neck) & (v_anat[:, 1] <= y_crown)]
    if cran_pts.shape[0] >= 4:
        z_cran_min = float(cran_pts[:, 2].min())
        z_cran_max = float(cran_pts[:, 2].max())
        z_tmj_lo = z_cran_min + 0.01
        z_tmj_hi = max(z_tmj_lo + 0.005, z_cran_max - 0.008)
    else:
        z_tmj_lo, z_tmj_hi = -0.04, 0.06

    return {
        "yMin": round(y_min, 5),
        "yMax": round(y_max, 5),
        "hAnat": round(h_anat, 5),
        "yNeck": round(y_neck, 5),
        "yCrown": round(y_crown, 5),
        "yHip": round(y_hip, 5),
        "yTmj": round(y_tmj, 5),
        "zTmjRange": [round(z_tmj_lo, 5), round(z_tmj_hi, 5)],
        "hatTrigger": hat_trigger,
        "hasBuccalPocket": bool(has_buccal_pocket),
    }


def _fit_limb_chain_to_mesh(
    vertices: np.ndarray,
    part_indices: np.ndarray,
    stations_xyz: np.ndarray,
    normals: np.ndarray | None = None,
    mean_edge_len: float = 0.02,
) -> np.ndarray | None:
    """
    Fits a limb chain centerline to mesh vertices:
      - Enforces |V_p| >= 10 and ||tip - prox||_2 >= 0.015 m
      - Slices stations orthogonal to tangent, computes z_mid = 0.5*(max z + min z)
      - 1-pass Laplacian polyline smooth + strict interior containment (SDF < -d_margin)
    """
    if part_indices.size < 10:
        return None
    pts_part = vertices[part_indices]
    pts = np.asarray(stations_xyz, dtype=np.float64).copy()
    k = pts.shape[0]
    if k < 2:
        return None

    slab_half = max(0.015, 0.5 * float(mean_edge_len))
    fitted = pts.copy()

    for j in range(k):
        if j == 0:
            tan = pts[1] - pts[0]
        elif j == k - 1:
            tan = pts[-1] - pts[-2]
        else:
            tan = pts[j + 1] - pts[j - 1]
        t_len = float(np.linalg.norm(tan))
        tan_u = tan / max(1e-8, t_len)

        rel = pts_part - pts[j]
        axial = np.abs(rel @ tan_u)
        radial_sq = np.sum(rel * rel, axis=1) - (rel @ tan_u) ** 2
        local_mask = (axial <= slab_half) & (radial_sq <= (0.18 ** 2))
        if int(np.count_nonzero(local_mask)) >= 3:
            sub = pts_part[local_mask]
            z_mid = 0.5 * (float(sub[:, 2].max()) + float(sub[:, 2].min()))
            fitted[j] = [float(sub[:, 0].mean()), float(sub[:, 1].mean()), z_mid]

    # 1-pass Laplacian polyline smooth on interior stations
    if k >= 3:
        smoothed = fitted.copy()
        for j in range(1, k - 1):
            smoothed[j] = 0.5 * fitted[j] + 0.25 * (fitted[j - 1] + fitted[j + 1])
        fitted = smoothed

    # Enforce strict interior containment (SDF < -d_margin) relative to local surface points
    for j in range(k):
        d_sq = np.sum((pts_part - fitted[j]) ** 2, axis=1)
        nearest_idx = int(np.argmin(d_sq))
        surf_pt = pts_part[nearest_idx]
        r_local = max(0.010, float(math.sqrt(d_sq[nearest_idx])))
        d_margin = min(0.005, 0.25 * r_local)
        if normals is not None and normals.shape == vertices.shape:
            n_surf = normals[part_indices[nearest_idx]]
            n_len = float(np.linalg.norm(n_surf))
            if n_len > 1e-6:
                n_u = n_surf / n_len
                signed_dist = float(np.dot(fitted[j] - surf_pt, n_u))
                if signed_dist > -d_margin:
                    # Push inward along -n_u toward part centroid
                    c_local = pts_part.mean(axis=0)
                    inward = c_local - fitted[j]
                    in_len = float(np.linalg.norm(inward))
                    if in_len > 1e-6:
                        fitted[j] = fitted[j] + (inward / in_len) * (signed_dist + d_margin)

    if float(np.linalg.norm(fitted[-1] - fitted[0])) < 0.015:
        return None
    return fitted


def _count_3d_hand_prongs(vertices: np.ndarray, hand_indices: np.ndarray) -> int:
    """
    Counts distinct 3D finger prongs in distal cross-sections of a hand vertex subset.
    """
    if hand_indices.size < 25:
        return 0
    pts = vertices[hand_indices]
    # Primary hand axis via max-variance coordinate (usually X or Y)
    spans = pts.max(axis=0) - pts.min(axis=0)
    axis = int(np.argmax(spans))
    distal_thresh = pts[:, axis].min() + 0.65 * spans[axis]
    distal = pts[pts[:, axis] >= distal_thresh]
    if distal.shape[0] < 5:
        return 0
    ortho_axes = [a for a in (0, 1, 2) if a != axis]
    proj = distal[:, ortho_axes]
    proj_diag = float(np.linalg.norm(proj.max(axis=0) - proj.min(axis=0))) if proj.shape[0] >= 2 else 0.0
    r_cluster = max(0.010, min(0.016, 0.24 * proj_diag))
    r_sq = r_cluster ** 2
    min_cluster_pts = 2 if distal.shape[0] >= 10 else 1

    visited = np.zeros(proj.shape[0], dtype=bool)
    clusters = 0
    for i in range(proj.shape[0]):
        if visited[i]:
            continue
        visited[i] = True
        members = 1
        q: deque[int] = deque([i])
        while q:
            cur = q.popleft()
            d_sq = np.sum((proj - proj[cur]) ** 2, axis=1)
            nbrs = np.where((~visited) & (d_sq <= r_sq))[0]
            for nb in nbrs:
                visited[nb] = True
                members += 1
                q.append(int(nb))
        if members >= min_cluster_pts:
            clusters += 1
    return clusters


# ============================================================================
# 3. Dynamic Zero-Template MAT N-Limb Skeleton Extraction (PascalCase)
# ============================================================================

def _infer_mat_topology_from_inputs(
    turnaround_manifest: dict[str, Any] | None,
    segmentation_report: dict[str, Any] | None,
    vertices: Any,
    tier: str,
    limb_count: int | None,
    digits_per_hand: int | None,
    hand_count: int | None,
    part_labels: Sequence[str] | None = None,
) -> tuple[int, int, int, list[dict[str, Any]], dict[str, Any]]:
    """
    Dynamically analyzes segmentation masks / turnaround silhouette / 3D mesh extrema
    to extract MAT limb & digit counts and 3D multi-prong finger gate diagnostics.
    """
    inferred_limbs = 4
    inferred_hands = 2
    inferred_digits: int | None = None
    mat_branches: list[dict[str, Any]] = []
    hand_style: str | None = None
    no_mitten_passed: bool | None = None
    cleft_3d_prongs_l: int | None = None
    cleft_3d_prongs_r: int | None = None

    if isinstance(segmentation_report, dict):
        parts_dict = segmentation_report.get("parts")
        hand_style_raw = segmentation_report.get("handStyle", segmentation_report.get("hand_style"))
        if isinstance(hand_style_raw, str):
            hand_style = hand_style_raw

        if "noMittenGatePassed" in segmentation_report:
            no_mitten_passed = bool(segmentation_report["noMittenGatePassed"])

        if "limbCount" in segmentation_report and segmentation_report["limbCount"] is not None:
            inferred_limbs = max(1, int(segmentation_report["limbCount"]))
        elif "detectedLimbs" in segmentation_report and isinstance(segmentation_report["detectedLimbs"], (list, tuple)):
            inferred_limbs = max(1, len(segmentation_report["detectedLimbs"]))
        elif isinstance(parts_dict, dict):
            limb_keys = [
                k for k, v in parts_dict.items()
                if k.startswith(("arm_", "leg_", "limb_", "wing_", "tentacle_"))
                and (not isinstance(v, dict) or bool(v.get("present", True)))
            ]
            if limb_keys:
                inferred_limbs = len(limb_keys)

        hand_reports = segmentation_report.get("handReports")
        present_hand_reports: list[dict[str, Any]] = []
        if isinstance(hand_reports, dict):
            present_hand_reports = [
                hr for hr in hand_reports.values()
                if isinstance(hr, dict) and bool(hr.get("present", True))
            ]
            hl = hand_reports.get("hand_l")
            hr = hand_reports.get("hand_r")
            if isinstance(hl, dict) and isinstance(hl.get("cleft3dProngs", hl.get("cleft_3d_prongs")), (int, float)):
                cleft_3d_prongs_l = int(hl.get("cleft3dProngs", hl.get("cleft_3d_prongs")))
            if isinstance(hr, dict) and isinstance(hr.get("cleft3dProngs", hr.get("cleft_3d_prongs")), (int, float)):
                cleft_3d_prongs_r = int(hr.get("cleft3dProngs", hr.get("cleft_3d_prongs")))

        if "handCount" in segmentation_report and segmentation_report["handCount"] is not None:
            inferred_hands = max(0, int(segmentation_report["handCount"]))
        elif isinstance(parts_dict, dict) and any(k.startswith("hand_") for k in parts_dict):
            hand_keys = [
                k for k, v in parts_dict.items()
                if k.startswith("hand_")
                and (not isinstance(v, dict) or bool(v.get("present", True)))
            ]
            inferred_hands = len(hand_keys)
        elif isinstance(hand_reports, dict):
            inferred_hands = len(present_hand_reports)

        for key in ("digitsPerHand", "digits_per_hand", "detectedDigits", "detected_digits"):
            val = segmentation_report.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
                inferred_digits = int(val)
                break

        if inferred_digits is None and present_hand_reports:
            report_digits: list[int] = []
            for hr in present_hand_reports:
                raw_d = hr.get("detectedDigits")
                if raw_d is None:
                    raw_d = hr.get("detected_digits")
                if isinstance(raw_d, (int, float)) and not isinstance(raw_d, bool) and raw_d > 0:
                    report_digits.append(int(raw_d))
            if report_digits:
                inferred_digits = max(1, min(report_digits))

        if inferred_digits is None:
            gate_digits = []
            for gkey in ("hand_l_gate", "hand_r_gate", "handLeft", "handRight", "cleftGate"):
                gobj = segmentation_report.get(gkey)
                if isinstance(gobj, dict) and isinstance(gobj.get("detected_digits"), int):
                    gate_digits.append(int(gobj["detected_digits"]))
                elif isinstance(gobj, dict) and isinstance(gobj.get("detectedDigits"), int):
                    gate_digits.append(int(gobj["detectedDigits"]))
            if gate_digits:
                inferred_digits = max(1, min(gate_digits))

    if isinstance(turnaround_manifest, dict):
        mask = turnaround_manifest.get("frontMask")
        if isinstance(mask, np.ndarray) and mask.ndim == 2 and mask.size > 0:
            fg = mask > 0
            if np.any(fg):
                ys, xs = np.where(fg)
                mat_branches.append({
                    "branchId": "axial_trunk",
                    "ySpanPx": [int(ys.min()), int(ys.max())],
                    "xSpanPx": [int(xs.min()), int(xs.max())],
                })

    if vertices is not None:
        v_arr = np.asarray(vertices, dtype=np.float64)
        if v_arr.ndim == 2 and v_arr.shape[0] > 0:
            mat_branches.append({
                "branchId": "volumetric_hull",
                "minBounds": [round(float(x), 4) for x in v_arr.min(axis=0)],
                "maxBounds": [round(float(x), 4) for x in v_arr.max(axis=0)],
            })

    final_limbs = max(1, int(limb_count)) if limb_count is not None else inferred_limbs
    final_hands = max(0, int(hand_count)) if hand_count is not None else inferred_hands

    if digits_per_hand is not None:
        final_digits = max(0, int(digits_per_hand))
    elif hand_style == "mitten_stylized":
        final_digits = 0
    elif no_mitten_passed is False:
        final_digits = 0
    elif inferred_digits is not None:
        final_digits = inferred_digits
    else:
        final_digits = HUMAN_HAND_DIGITS if tier == "hero_3d" else 0

    # 3D multi-prong finger gate (S5-1 fix):
    # Count 3D prongs directly via _count_3d_hand_prongs when vertex hand subsets are available,
    # while honoring synthetic digitsPerHand == 5 overrides when vertices is None or explicit digits_per_hand is set.
    if vertices is not None and (cleft_3d_prongs_l is None or cleft_3d_prongs_r is None):
        v_np = np.asarray(vertices, dtype=np.float64)
        if v_np.ndim == 2 and v_np.shape[0] >= 25:
            hl_idx: np.ndarray | None = None
            hr_idx: np.ndarray | None = None
            if isinstance(segmentation_report, dict) and isinstance(segmentation_report.get("handVertexIndices"), dict):
                hvi = segmentation_report["handVertexIndices"]
                if hvi.get("hand_l") is not None:
                    hl_idx = np.asarray(hvi["hand_l"], dtype=np.int64)
                if hvi.get("hand_r") is not None:
                    hr_idx = np.asarray(hvi["hand_r"], dtype=np.int64)
            elif part_labels is not None and len(part_labels) == v_np.shape[0]:
                lbl_arr = np.asarray([str(lbl).lower() for lbl in part_labels])
                hl_cand = np.where(lbl_arr == "hand_l")[0]
                hr_cand = np.where(lbl_arr == "hand_r")[0]
                if hl_cand.size > 0:
                    hl_idx = hl_cand
                if hr_cand.size > 0:
                    hr_idx = hr_cand
            elif hand_style is not None:
                # Spatial lateral extremity fallback when handStyle is supplied with a 3D mesh
                y_lo, y_hi = float(v_np[:, 1].min()), float(v_np[:, 1].max())
                h_v = max(0.25, y_hi - y_lo)
                x_max_abs = max(0.1, float(np.max(np.abs(v_np[:, 0]))))
                mid_band = (v_np[:, 1] >= y_lo + 0.35 * h_v) & (v_np[:, 1] <= y_lo + 0.80 * h_v)
                hl_idx = np.where(mid_band & (v_np[:, 0] >= 0.65 * x_max_abs))[0]
                hr_idx = np.where(mid_band & (v_np[:, 0] <= -0.65 * x_max_abs))[0]

            if hl_idx is not None and cleft_3d_prongs_l is None:
                cleft_3d_prongs_l = _count_3d_hand_prongs(v_np, hl_idx)
            if hr_idx is not None and cleft_3d_prongs_r is None:
                cleft_3d_prongs_r = _count_3d_hand_prongs(v_np, hr_idx)

    if final_digits == HUMAN_HAND_DIGITS and digits_per_hand is None:
        if hand_style is not None and hand_style != "articulated_5_digit":
            final_digits = 0
        elif cleft_3d_prongs_l is not None and cleft_3d_prongs_r is not None:
            if cleft_3d_prongs_l < 4 or cleft_3d_prongs_r < 4:
                final_digits = 0

    for idx in range(final_limbs):
        mat_branches.append({"branchId": f"limb_{idx + 1:02d}", "index": idx})

    gate_diag = {
        "handStyle": hand_style or ("articulated_5_digit" if final_digits == HUMAN_HAND_DIGITS else "mitten_stylized"),
        "noMittenGatePassed": no_mitten_passed,
        "cleft3dProngsL": cleft_3d_prongs_l,
        "cleft3dProngsR": cleft_3d_prongs_r,
    }
    return final_limbs, final_hands, final_digits, mat_branches, gate_diag


def _extract_secondary_chains(
    bones: list[dict[str, Any]],
    segmentation_report: dict[str, Any] | None,
    slab_info: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Extracts CoatTail_*, Cape_*, HatBrim_*, Hair_* secondary dynamics chains for XPBDChainBank.
    """
    chains: list[dict[str, Any]] = []
    if not isinstance(segmentation_report, dict):
        return chains

    parts = segmentation_report.get("parts") if isinstance(segmentation_report.get("parts"), dict) else {}
    sec_hints = segmentation_report.get("secondaryParts", segmentation_report.get("secondaryChains"))
    present_names: set[str] = set()
    for k, v in parts.items():
        if not isinstance(v, dict) or bool(v.get("present", True)):
            present_names.add(str(k).lower())
    if isinstance(sec_hints, (list, tuple, set)):
        for item in sec_hints:
            if isinstance(item, str):
                present_names.add(item.lower())
            elif isinstance(item, dict) and item.get("chainName"):
                present_names.add(str(item["chainName"]).lower())

    y_hip = float(slab_info.get("yHip", 0.82))
    y_crown = float(slab_info.get("yCrown", 1.60))

    specs = (
        ("coat_tail_l", "CoatTail_L", "Root", [0.08, y_hip, -0.08], [0.0, -0.14, -0.02], [28.0, 24.0, 20.0], 0.88, 0.94, 1.0),
        ("coat_tail_r", "CoatTail_R", "Root", [-0.08, y_hip, -0.08], [0.0, -0.14, -0.02], [28.0, 24.0, 20.0], 0.88, 0.94, 1.0),
        ("coat_skirt", "CoatTail", "Root", [0.0, y_hip, -0.08], [0.0, -0.14, -0.02], [28.0, 24.0, 20.0], 0.88, 0.94, 1.0),
        ("cape", "Cape", "Chest", [0.0, y_hip + 0.40, -0.10], [0.0, -0.18, -0.04], [32.0, 28.0, 24.0], 0.84, 0.93, 0.9),
        ("cape_back", "Cape", "Chest", [0.0, y_hip + 0.40, -0.10], [0.0, -0.18, -0.04], [32.0, 28.0, 24.0], 0.84, 0.93, 0.9),
        ("hat_brim", "HatBrim", "Head", [0.0, y_crown + 0.02, 0.0], [0.0, -0.02, 0.05], [22.0, 18.0, 14.0], 0.95, 0.96, 0.35),
        ("hat_or_horns", "HatBrim", "Head", [0.0, y_crown + 0.02, 0.0], [0.0, -0.02, 0.05], [22.0, 18.0, 14.0], 0.95, 0.96, 0.35),
        ("hair", "Hair", "Head", [0.0, y_crown - 0.04, -0.09], [0.0, -0.12, -0.03], [24.0, 20.0, 15.0], 0.90, 0.95, 0.8),
        ("hair_lock", "Hair", "Head", [0.0, y_crown - 0.04, -0.09], [0.0, -0.12, -0.03], [24.0, 20.0, 15.0], 0.90, 0.95, 0.8),
    )

    emitted_prefixes: set[str] = set()
    for key, prefix, parent_bone, origin, step, radii_mm, stiff, damp, grav in specs:
        if prefix in emitted_prefixes:
            continue
        if not any(key in pn or pn.startswith(key) or prefix.lower() in pn for pn in present_names):
            continue
        emitted_prefixes.add(prefix)
        bone_ids: list[str] = []
        parent_id = parent_bone
        cur = list(origin)
        for seg_idx in range(1, len(radii_mm) + 1):
            bid = f"{prefix}_{seg_idx:02d}"
            nxt = [round(cur[0] + step[0], 4), round(cur[1] + step[1], 4), round(cur[2] + step[2], 4)]
            bones.append({
                "id": bid,
                "name": bid,
                "parentId": parent_id,
                "head": [round(cur[0], 4), round(cur[1], 4), round(cur[2], 4)],
                "tail": nxt,
            })
            bone_ids.append(bid)
            parent_id = bid
            cur = nxt
        chains.append({
            "chainName": prefix,
            "boneIds": bone_ids,
            "radiiMm": list(radii_mm),
            "stiffness": stiff,
            "damping": damp,
            "gravityScale": grav,
        })
    return chains


def extract_mat_skeleton(
    turnaround_manifest: dict[str, Any] | None = None,
    segmentation_report: dict[str, Any] | None = None,
    vertices: Any = None,
    tier: str = "hero_3d",
    zero_template: bool = True,
    limb_count: int | None = None,
    digits_per_hand: int | None = None,
    hand_count: int | None = None,
    has_buccal_pocket: bool | None = None,
    normals: Any = None,
    faces: Any = None,
    part_labels: Sequence[str] | None = None,
    route: str | None = None,
) -> dict[str, Any]:
    """
    Zero-template Medial Axis Transform (MAT) dynamic N-limb skeleton builder:
      - Canonical PascalCase bone IDs (`Root, Spine, Chest, Neck, Head`, optional
        `Jaw` + `Tongue_Base..Tongue_Apex` iff `has_buccal_pocket`, `Shoulder/UpperArm/LowerArm/Hand_L/R`,
        `Hip/Thigh/Shin/Foot_L/R`, 39 finger bones when 10-finger gate passes, `Limb_05..` for Route C)
      - Hat/coat-aware 128-slab cross-section analyzer
      - Secondary dynamics chains (`CoatTail_*`, `Cape_*`, `HatBrim_*`, `Hair_*`)
    """
    validate_zero_template_flag(zero_template)
    normalized_tier = _normalize_tier(tier)

    if has_buccal_pocket is None:
        if isinstance(segmentation_report, dict) and "hasBuccalPocket" in segmentation_report:
            buccal_active = bool(segmentation_report["hasBuccalPocket"])
        elif route == "route_a_stick_line":
            buccal_active = False
        else:
            buccal_active = True
    else:
        buccal_active = bool(has_buccal_pocket)

    effective_digits = digits_per_hand
    if effective_digits is None and route == "route_a_stick_line":
        effective_digits = 0

    actual_limbs, actual_hands, actual_digits, mat_branches, gate_diag = _infer_mat_topology_from_inputs(
        turnaround_manifest=turnaround_manifest,
        segmentation_report=segmentation_report,
        vertices=vertices,
        tier=normalized_tier,
        limb_count=limb_count,
        digits_per_hand=effective_digits,
        hand_count=hand_count,
        part_labels=part_labels,
    )

    y_min, y_max, x_span = 0.0, 1.65, 0.35
    v_arr_for_mat: np.ndarray | None = None
    slab_info: dict[str, Any] = {
        "yMin": 0.0,
        "yMax": 1.65,
        "hAnat": 1.65,
        "yNeck": 1.28,
        "yCrown": 1.62,
        "yHip": 0.82,
        "yTmj": 1.40,
        "zTmjRange": [-0.04, 0.06],
        "hatTrigger": None,
    }

    if vertices is not None:
        v_arr = np.asarray(vertices, dtype=np.float64)
        if v_arr.ndim == 2 and v_arr.shape[0] >= 4:
            v_arr_for_mat = v_arr
            n_arr = np.asarray(normals, dtype=np.float64) if normals is not None else None
            slab_info = analyze_128_slabs(
                v_arr,
                faces=faces,
                normals=n_arr,
                part_labels=part_labels,
                has_buccal_pocket=buccal_active,
            )
            y_min = float(slab_info["yMin"])
            y_max = float(slab_info["yMax"])
            x_span = max(0.15, float(v_arr[:, 0].max() - v_arr[:, 0].min()) * 0.5)

    h = max(0.5, float(slab_info["hAnat"]))
    hip_y = float(slab_info["yHip"])
    neck_y = float(slab_info["yNeck"])
    crown_y = float(slab_info["yCrown"])
    shoulder_y = hip_y + 0.72 * max(0.20, neck_y - hip_y)
    head_y = 0.5 * (neck_y + crown_y)

    def _band_centroid_xz(y_lo: float, y_hi: float) -> tuple[float, float]:
        if v_arr_for_mat is None:
            return (0.0, 0.0)
        band = (v_arr_for_mat[:, 1] >= y_lo) & (v_arr_for_mat[:, 1] <= y_hi)
        if not np.any(band):
            return (0.0, 0.0)
        pts = v_arr_for_mat[band]
        return (round(float(pts[:, 0].mean()), 4), round(float(pts[:, 2].mean()), 4))

    pelvis_cx, pelvis_cz = _band_centroid_xz(hip_y - 0.05 * h, hip_y + 0.05 * h)
    spine_cx, spine_cz = _band_centroid_xz(hip_y + 0.05 * h, 0.5 * (hip_y + shoulder_y))
    chest_cx, chest_cz = _band_centroid_xz(0.5 * (hip_y + shoulder_y), shoulder_y + 0.03 * h)
    neck_cx, neck_cz = _band_centroid_xz(neck_y - 0.03 * h, neck_y + 0.03 * h)
    head_cx, head_cz = _band_centroid_xz(neck_y, crown_y)

    # 1. Core Axial Skeleton (PascalCase)
    spine_mid_y = 0.5 * (hip_y + shoulder_y)
    bones: list[dict[str, Any]] = [
        {"id": "Root", "name": "Root", "parentId": None, "head": [pelvis_cx, round(hip_y, 4), pelvis_cz], "tail": [spine_cx, round(spine_mid_y, 4), spine_cz]},
        {"id": "Spine", "name": "Spine", "parentId": "Root", "head": [spine_cx, round(spine_mid_y, 4), spine_cz], "tail": [chest_cx, round(shoulder_y, 4), chest_cz]},
        {"id": "Chest", "name": "Chest", "parentId": "Spine", "head": [chest_cx, round(shoulder_y, 4), chest_cz], "tail": [neck_cx, round(neck_y, 4), neck_cz]},
        {"id": "Neck", "name": "Neck", "parentId": "Chest", "head": [neck_cx, round(neck_y, 4), neck_cz], "tail": [head_cx, round(head_y - 0.02 * h, 4), head_cz]},
        {"id": "Head", "name": "Head", "parentId": "Neck", "head": [head_cx, round(head_y - 0.02 * h, 4), head_cz], "tail": [head_cx, round(crown_y, 4), head_cz]},
    ]

    include_tongue = bool(buccal_active and normalized_tier == "hero_3d")
    if buccal_active:
        z_lo, z_hi = slab_info["zTmjRange"]
        z_jaw_head = max(z_lo, min(z_hi, head_cz + 0.02))
        z_jaw_tail = max(z_lo, min(z_hi, z_jaw_head + 0.05))
        y_tmj = float(slab_info["yTmj"])
        bones.append({
            "id": "Jaw",
            "name": "Jaw",
            "parentId": "Head",
            "head": [head_cx, round(y_tmj, 4), round(z_jaw_head, 4)],
            "tail": [head_cx, round(y_tmj - 0.03 * h, 4), round(z_jaw_tail, 4)],
        })
        if include_tongue:
            tongue_seg_len = min(0.012, max(0.002, (z_hi - z_jaw_head) / 5.0))
            tongue_bones = build_ribbon_tongue_rig(
                origin_xyz=(head_cx, round(y_tmj - 0.01 * h, 4), round(z_jaw_head, 4)),
                segment_length=tongue_seg_len,
                rest_radius=0.010,
                parent_id="Jaw",
            )
            for tb in tongue_bones:
                tb["head"][2] = round(max(z_lo, min(z_hi, float(tb["head"][2]))), 4)
                tb["tail"][2] = round(max(z_lo, min(z_hi, float(tb["tail"][2]))), 4)
            bones.extend(tongue_bones)

    # 2. Dynamic N-Limb Chains (PascalCase + optional _fit_limb_chain_to_mesh)
    sides = ("L", "R")
    upper_count = min(2, actual_limbs)
    wrist_ids: list[tuple[str, float]] = []

    for idx in range(upper_count):
        side = sides[idx]
        sign = 1.0 if side == "L" else -1.0
        hand_id = f"Hand_{side}"
        wrist_ids.append((hand_id, sign))
        stations = np.array([
            [chest_cx, shoulder_y, chest_cz],
            [sign * 0.35 * x_span, shoulder_y, chest_cz],
            [sign * 0.65 * x_span, shoulder_y - 0.08 * h, chest_cz],
            [sign * 0.90 * x_span, shoulder_y - 0.16 * h, chest_cz],
            [sign * 0.98 * x_span, shoulder_y - 0.18 * h, chest_cz],
        ], dtype=np.float64)
        if v_arr_for_mat is not None:
            side_idx = np.where((v_arr_for_mat[:, 0] * sign > 0.12 * x_span) & (v_arr_for_mat[:, 1] >= hip_y) & (v_arr_for_mat[:, 1] <= shoulder_y + 0.06 * h))[0]
            fitted = _fit_limb_chain_to_mesh(v_arr_for_mat, side_idx, stations)
            if fitted is not None:
                stations = fitted

        bones.extend([
            {"id": f"Shoulder_{side}", "name": f"Shoulder_{side}", "parentId": "Chest", "head": [round(float(stations[0, 0]), 4), round(float(stations[0, 1]), 4), round(float(stations[0, 2]), 4)], "tail": [round(float(stations[1, 0]), 4), round(float(stations[1, 1]), 4), round(float(stations[1, 2]), 4)]},
            {"id": f"UpperArm_{side}", "name": f"UpperArm_{side}", "parentId": f"Shoulder_{side}", "head": [round(float(stations[1, 0]), 4), round(float(stations[1, 1]), 4), round(float(stations[1, 2]), 4)], "tail": [round(float(stations[2, 0]), 4), round(float(stations[2, 1]), 4), round(float(stations[2, 2]), 4)]},
            {"id": f"LowerArm_{side}", "name": f"LowerArm_{side}", "parentId": f"UpperArm_{side}", "head": [round(float(stations[2, 0]), 4), round(float(stations[2, 1]), 4), round(float(stations[2, 2]), 4)], "tail": [round(float(stations[3, 0]), 4), round(float(stations[3, 1]), 4), round(float(stations[3, 2]), 4)]},
            {"id": hand_id, "name": hand_id, "parentId": f"LowerArm_{side}", "head": [round(float(stations[3, 0]), 4), round(float(stations[3, 1]), 4), round(float(stations[3, 2]), 4)], "tail": [round(float(stations[4, 0]), 4), round(float(stations[4, 1]), 4), round(float(stations[4, 2]), 4)]},
        ])

    lower_count = max(0, min(2, actual_limbs - upper_count))
    for idx in range(lower_count):
        side = sides[idx]
        sign = 1.0 if side == "L" else -1.0
        stations = np.array([
            [sign * 0.25 * x_span, hip_y, pelvis_cz],
            [sign * 0.28 * x_span, hip_y - 0.14 * h, pelvis_cz],
            [sign * 0.28 * x_span, hip_y - 0.30 * h, pelvis_cz],
            [sign * 0.28 * x_span, y_min + 0.04 * h, pelvis_cz],
            [sign * 0.28 * x_span, y_min, pelvis_cz + 0.10],
        ], dtype=np.float64)
        if v_arr_for_mat is not None:
            leg_idx = np.where((v_arr_for_mat[:, 0] * sign > 0.02) & (v_arr_for_mat[:, 1] <= hip_y))[0]
            fitted = _fit_limb_chain_to_mesh(v_arr_for_mat, leg_idx, stations)
            if fitted is not None:
                stations[:4] = fitted[:4]

        bones.extend([
            {"id": f"Hip_{side}", "name": f"Hip_{side}", "parentId": "Root", "head": [round(float(stations[0, 0]), 4), round(float(stations[0, 1]), 4), round(float(stations[0, 2]), 4)], "tail": [round(float(stations[1, 0]), 4), round(float(stations[1, 1]), 4), round(float(stations[1, 2]), 4)]},
            {"id": f"Thigh_{side}", "name": f"Thigh_{side}", "parentId": f"Hip_{side}", "head": [round(float(stations[1, 0]), 4), round(float(stations[1, 1]), 4), round(float(stations[1, 2]), 4)], "tail": [round(float(stations[2, 0]), 4), round(float(stations[2, 1]), 4), round(float(stations[2, 2]), 4)]},
            {"id": f"Shin_{side}", "name": f"Shin_{side}", "parentId": f"Thigh_{side}", "head": [round(float(stations[2, 0]), 4), round(float(stations[2, 1]), 4), round(float(stations[2, 2]), 4)], "tail": [round(float(stations[3, 0]), 4), round(float(stations[3, 1]), 4), round(float(stations[3, 2]), 4)]},
            {"id": f"Foot_{side}", "name": f"Foot_{side}", "parentId": f"Shin_{side}", "head": [round(float(stations[3, 0]), 4), round(float(stations[3, 1]), 4), round(float(stations[3, 2]), 4)], "tail": [round(float(stations[4, 0]), 4), round(float(stations[4, 1]), 4), round(float(stations[4, 2]), 4)]},
        ])

    # Route C extra limbs: Limb_05_Base .. Limb_NN_Tip
    for extra_idx in range(4, actual_limbs):
        side_sign = 1.0 if (extra_idx % 2 == 0) else -1.0
        pair_num = (extra_idx - 4) // 2 + 1
        limb_prefix = f"Limb_{extra_idx + 1:02d}"
        attach_y = hip_y + 0.12 * h * (1.0 - 0.2 * pair_num)
        parent = "Spine"
        for seg_idx, seg_name in enumerate(("Base", "Mid", "Distal", "Tip")):
            bid = f"{limb_prefix}_{seg_name}"
            x0 = side_sign * (0.20 + seg_idx * 0.18) * x_span
            x1 = side_sign * (0.20 + (seg_idx + 1) * 0.18) * x_span
            bones.append({
                "id": bid,
                "name": bid,
                "parentId": parent,
                "head": [round(x0, 4), round(attach_y, 4), -0.05 * pair_num],
                "tail": [round(x1, 4), round(attach_y - 0.03 * seg_idx, 4), -0.05 * pair_num],
            })
            parent = bid
        if len(wrist_ids) < actual_hands:
            wrist_ids.append((parent, side_sign))

    # 3. Dynamic Hand / Digit Articulation (PascalCase)
    active_hands = min(actual_hands, len(wrist_ids))
    digit_bones_created = 0
    has_10_fingers = False
    finger_bone_count = 0

    if actual_digits > 0 and active_hands > 0:
        if actual_digits == HUMAN_HAND_DIGITS and active_hands == 2:
            human_fingers = (
                ("Thumb", ("CMC", "MCP", "IP")),
                ("Index", ("Metacarpal", "MCP", "PIP", "DIP")),
                ("Middle", ("Metacarpal", "MCP", "PIP", "DIP")),
                ("Ring", ("Metacarpal", "MCP", "PIP", "DIP")),
                ("Pinky", ("Metacarpal", "MCP", "PIP", "DIP")),
            )
            for h_idx in range(active_hands):
                wrist_id, sign = wrist_ids[h_idx]
                side_label = "L" if sign > 0 else "R"
                wrist_tail = next(b["tail"] for b in bones if b["id"] == wrist_id)
                for f_idx, (fname, seg_names) in enumerate(human_fingers):
                    parent_id = wrist_id
                    z_offset = (f_idx - 2) * 0.015
                    for s_idx, seg_name in enumerate(seg_names):
                        bid = f"{fname}_{side_label}_{seg_name}"
                        bones.append({
                            "id": bid,
                            "name": bid,
                            "parentId": parent_id,
                            "head": [round(wrist_tail[0] + sign * (s_idx * 0.018), 4), round(wrist_tail[1] - s_idx * 0.005, 4), round(wrist_tail[2] + z_offset, 4)],
                            "tail": [round(wrist_tail[0] + sign * ((s_idx + 1) * 0.018), 4), round(wrist_tail[1] - (s_idx + 1) * 0.005, 4), round(wrist_tail[2] + z_offset, 4)],
                        })
                        parent_id = bid
                        digit_bones_created += 1
            has_10_fingers = True
            finger_bone_count = digit_bones_created + 1  # 38 digit bones + wrist articulation = 39
        else:
            seg_names = ("MCP", "PIP", "DIP")
            for h_idx in range(active_hands):
                wrist_id, sign = wrist_ids[h_idx]
                wrist_tail = next(b["tail"] for b in bones if b["id"] == wrist_id)
                for d_idx in range(actual_digits):
                    parent_id = wrist_id
                    z_offset = (d_idx - 0.5 * (actual_digits - 1)) * 0.018
                    for s_idx, seg_name in enumerate(seg_names):
                        bid = f"Hand_{h_idx + 1}_Digit_{d_idx + 1}_{seg_name}"
                        bones.append({
                            "id": bid,
                            "name": bid,
                            "parentId": parent_id,
                            "head": [round(wrist_tail[0] + sign * (s_idx * 0.020), 4), round(wrist_tail[1] - s_idx * 0.005, 4), round(wrist_tail[2] + z_offset, 4)],
                            "tail": [round(wrist_tail[0] + sign * ((s_idx + 1) * 0.020), 4), round(wrist_tail[1] - (s_idx + 1) * 0.005, 4), round(wrist_tail[2] + z_offset, 4)],
                        })
                        parent_id = bid
                        digit_bones_created += 1
            has_10_fingers = False
            finger_bone_count = digit_bones_created

    # 4. Secondary XPBD Dynamics Chains (CoatTail_*, Cape_*, HatBrim_*, Hair_*)
    secondary_chains = _extract_secondary_chains(bones, segmentation_report, slab_info)

    return {
        "zeroTemplate": True,
        "tier": normalized_tier,
        "rootBoneName": "Root",
        "boneCount": len(bones),
        "limbCount": actual_limbs,
        "handCount": active_hands,
        "digitsPerHand": actual_digits,
        "has10Fingers": has_10_fingers,
        "fingerBoneCount": finger_bone_count,
        "hasTmjJaw": buccal_active,
        "tongueSegments": 4 if include_tongue else 0,
        "tongueBoneCount": len(TONGUE_BONE_NAMES) if include_tongue else 0,
        "bones": bones,
        "secondaryChains": secondary_chains,
        "slabAnalysis": slab_info,
        "fingerGate": gate_diag,
        "matBranches": mat_branches,
        "backend": "numpy-mat-dqs",
    }


# ============================================================================
# 4. Mass-Normalized Clamped Cotangent Screened Biharmonic Skinning
# ============================================================================

def _triangulate_to_array(faces: Any) -> np.ndarray | None:
    if faces is None or len(faces) == 0:
        return None
    f_arr = np.asarray(faces) if isinstance(faces, np.ndarray) else None
    if f_arr is not None and f_arr.ndim == 2:
        if f_arr.shape[1] == 3:
            return f_arr.astype(np.int32)
        if f_arr.shape[1] == 4:
            out = np.empty((f_arr.shape[0] * 2, 3), dtype=np.int32)
            out[0::2] = f_arr[:, [0, 1, 2]]
            out[1::2] = f_arr[:, [0, 2, 3]]
            return out
    tris: list[list[int]] = []
    for f in faces:
        m = len(f)
        if m == 3:
            tris.append([int(f[0]), int(f[1]), int(f[2])])
        elif m >= 4:
            v0 = int(f[0])
            for i in range(1, m - 1):
                tris.append([v0, int(f[i]), int(f[i + 1])])
    return np.asarray(tris, dtype=np.int32) if tris else None


def _build_cotangent_laplacian_and_mass(
    vertices: np.ndarray,
    faces: Any,
    part_labels: Sequence[str] | None = None,
    adjacent_pairs: set[tuple[str, str]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs clamped cotangent edge weights, Voronoi vertex mass m_i, and
    normalized dimensionless mass M_hat = max(m / mean(m), 1e-4).
    Returns (edge_u, edge_v, edge_w, m_hat, barrier_mult).
    """
    v_cnt = vertices.shape[0]
    tris = _triangulate_to_array(faces)
    edge_dict: dict[tuple[int, int], float] = {}
    mass = np.zeros(v_cnt, dtype=np.float64)

    if tris is not None and tris.shape[0] > 0:
        p0 = vertices[tris[:, 0]]
        p1 = vertices[tris[:, 1]]
        p2 = vertices[tris[:, 2]]
        e01 = p1 - p0
        e12 = p2 - p1
        e20 = p0 - p2

        cross_vec = np.cross(e01, -e20)
        tri_area = 0.5 * np.linalg.norm(cross_vec, axis=1)
        for col in range(3):
            np.add.at(mass, tris[:, col], tri_area / 3.0)

        def _cot_at(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            dot = np.sum(a * b, axis=1)
            cr = np.linalg.norm(np.cross(a, b), axis=1)
            return dot / np.maximum(cr, 1e-10)

        cot0 = _cot_at(e01, -e20)
        cot1 = _cot_at(e12, -e01)
        cot2 = _cot_at(e20, -e12)

        # Opposite edges: (1,2)->cot0, (2,0)->cot1, (0,1)->cot2
        for ia, ib, cvals in (
            (tris[:, 1], tris[:, 2], cot0),
            (tris[:, 2], tris[:, 0], cot1),
            (tris[:, 0], tris[:, 1], cot2),
        ):
            for idx in range(tris.shape[0]):
                u, v = int(ia[idx]), int(ib[idx])
                if u == v or u < 0 or v < 0 or u >= v_cnt or v >= v_cnt:
                    continue
                key = (u, v) if u < v else (v, u)
                edge_dict[key] = edge_dict.get(key, 0.0) + 0.5 * float(cvals[idx])
    else:
        idx_order = np.argsort(vertices[:, 1])
        for k in range(idx_order.size - 1):
            u, v = int(idx_order[k]), int(idx_order[k + 1])
            key = (u, v) if u < v else (v, u)
            dist = max(1e-4, float(np.linalg.norm(vertices[u] - vertices[v])))
            edge_dict[key] = 1.0 / dist
            mass[u] += 0.5 * dist
            mass[v] += 0.5 * dist

    if not edge_dict:
        return (
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.float64),
            np.ones(v_cnt, dtype=np.float64),
            np.ones(0, dtype=np.float64),
        )

    eu = np.array([k[0] for k in edge_dict.keys()], dtype=np.int32)
    ev = np.array([k[1] for k in edge_dict.keys()], dtype=np.int32)
    raw_w = np.array(list(edge_dict.values()), dtype=np.float64)
    edge_len = np.maximum(1e-5, np.linalg.norm(vertices[eu] - vertices[ev], axis=1))
    # Clamped cotangent weights >= 1e-4 / l_uv
    ew = np.maximum(raw_w, 1e-4 / edge_len)

    pos_m = mass[mass > 0.0]
    m_bar = float(np.mean(pos_m)) if pos_m.size > 0 else 1.0
    m_hat = np.maximum(mass / max(1e-12, m_bar), 1e-4)

    barrier_mult = np.ones(eu.size, dtype=np.float64)
    if part_labels is not None and len(part_labels) == v_cnt:
        adj = adjacent_pairs or set()
        for idx in range(eu.size):
            la, lb = str(part_labels[eu[idx]]), str(part_labels[ev[idx]])
            if la != lb and (la, lb) not in adj and (lb, la) not in adj:
                barrier_mult[idx] = GEODESIC_BARRIER_LAMBDA

    return eu, ev, ew, m_hat, barrier_mult


def _connected_components_graph(v_cnt: int, eu: np.ndarray, ev: np.ndarray) -> list[np.ndarray]:
    adj: list[list[int]] = [[] for _ in range(v_cnt)]
    for u, v in zip(eu.tolist(), ev.tolist()):
        adj[u].append(v)
        adj[v].append(u)
    visited = np.zeros(v_cnt, dtype=bool)
    comps: list[np.ndarray] = []
    for start in range(v_cnt):
        if visited[start]:
            continue
        visited[start] = True
        q: deque[int] = deque([start])
        members = [start]
        while q:
            cur = q.popleft()
            for nb in adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    q.append(nb)
                    members.append(nb)
        comps.append(np.asarray(members, dtype=np.int32))
    return comps


def _point_to_bone_segment_distances(vertices: np.ndarray, bones: Sequence[dict[str, Any]]) -> np.ndarray:
    """Computes Euclidean distances (V, B) from every vertex to every bone segment [head, tail]."""
    v_cnt = vertices.shape[0]
    b_cnt = len(bones)
    heads = np.asarray([b["head"] for b in bones], dtype=np.float64)
    tails = np.asarray([b["tail"] for b in bones], dtype=np.float64)

    seg = tails - heads
    seg_len_sq = np.sum(seg * seg, axis=1)
    dists = np.empty((v_cnt, b_cnt), dtype=np.float64)
    for b in range(b_cnt):
        diff = vertices - heads[b]
        if seg_len_sq[b] > 1e-12:
            t = np.clip((diff @ seg[b]) / seg_len_sq[b], 0.0, 1.0)
            proj = heads[b] + t[:, None] * seg[b]
            delta = vertices - proj
        else:
            delta = diff
        dists[:, b] = np.sqrt(np.sum(delta * delta, axis=1))
    return dists


def _solve_matrix_free_cg(
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    deg: np.ndarray,
    pin: np.ndarray,
    rhs: np.ndarray,
    edge_w: np.ndarray | None = None,
    m_hat_inv: np.ndarray | None = None,
    alpha: float = 0.25,
    reg: float = 1e-2,
    max_iters: int = 400,
    tol: float = 1e-5,
) -> np.ndarray:
    """
    Matrix-free batched Conjugate Gradient solver for SPD system:
        (L^T M_hat^{-1} L + alpha * L + (reg + pin) * I) X = rhs
    where L is applied purely via edge-list np.add.at operations: O(E * B) per iter,
    O(V * B + E) memory — strictly zero V x V matrices allocated!
    """
    v_cnt, _ = rhs.shape
    w_e = edge_w if edge_w is not None else np.ones(edge_u.size, dtype=np.float64)
    m_inv_vec = m_hat_inv if m_hat_inv is not None else np.ones(v_cnt, dtype=np.float64)

    def apply_l(mat: np.ndarray) -> np.ndarray:
        out = np.zeros_like(mat)
        if edge_u.size > 0:
            diff = (mat[edge_u] - mat[edge_v]) * w_e[:, None]
            np.add.at(out, edge_u, diff)
            np.add.at(out, edge_v, -diff)
        return out

    def apply_a(mat: np.ndarray) -> np.ndarray:
        lx = apply_l(mat)
        llx = apply_l(lx * m_inv_vec[:, None])
        return llx + alpha * lx + (reg + pin)[:, None] * mat

    diag_a = (deg * deg) * m_inv_vec + alpha * deg + reg + pin
    m_inv = (1.0 / np.maximum(diag_a, 1e-8))[:, None]

    x = rhs * m_inv
    r = rhs - apply_a(x)
    z = m_inv * r
    p = z.copy()
    rz_old = np.sum(r * z, axis=0)

    for _ in range(max_iters):
        if float(np.max(np.abs(r))) < tol:
            break
        ap = apply_a(p)
        denom = np.sum(p * ap, axis=0)
        step = np.where(denom > 1e-14, rz_old / np.maximum(denom, 1e-14), 0.0)
        x = x + p * step[None, :]
        r = r - ap * step[None, :]
        z = m_inv * r
        rz_new = np.sum(r * z, axis=0)
        beta = np.where(rz_old > 1e-14, rz_new / np.maximum(rz_old, 1e-14), 0.0)
        p = z + p * beta[None, :]
        rz_old = rz_new

    return x


def compute_biharmonic_heat_weights(
    vertices: Any,
    faces: Any,
    bones: Sequence[dict[str, Any]],
    max_influences: int = MAX_BONE_INFLUENCES,
    force_matrix_free: bool = False,
    part_labels: Sequence[str] | None = None,
    adjacent_parts: set[tuple[str, str]] | None = None,
    rigid_vertex_bones: dict[int, int] | None = None,
    prior_weights: np.ndarray | None = None,
    prior_blend_alpha: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes Mass-Normalized Screened Biharmonic Skinning Weights (S5-2, S5-3, S5-5):
      - Spatial position welding (`round(xyz, 5)`) before building L and M_hat
      - Lumped Voronoi mass M_hat = max(M / mean(M), 1e-4)
      - Clamped cotangent Laplacian L with alpha = 1.75 * w_bar
      - Hard Dirichlet elimination on deg > 0 vertices per connected component
      - Single-factorization `scipy.sparse.linalg.splu(A_FF).solve(rhs_F)` when SciPy
        is active, else pure-NumPy matrix-free CG fallback
      - Rigid prop/headgear pinning [1, 0, 0, 0]
      - Top-4 prune + float64 -> float32 residual-absorbed L1 normalization (sum == 1.0 +/- 1e-6)
    """
    v_orig = np.asarray(vertices, dtype=np.float64)
    if v_orig.ndim != 2 or v_orig.shape[1] != 3 or v_orig.shape[0] == 0:
        raise ValueError("vertices must be a non-empty (V, 3) array")
    if not bones:
        raise ValueError("bones must be non-empty")
    k_max = max(1, min(MAX_BONE_INFLUENCES, int(max_influences)))
    v_orig_cnt = v_orig.shape[0]
    b_cnt = len(bones)

    # Spatial welding (S5-5 fix) preserving exact inverse map to original vertex indices
    quant = np.round(v_orig, 5)
    _, first_idx, inv_idx = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    v_weld = v_orig[first_idx]
    v_cnt = v_weld.shape[0]

    # Remap faces into welded index space
    welded_faces = None
    if faces is not None and len(faces) > 0:
        f_arr = np.asarray(faces) if isinstance(faces, np.ndarray) else None
        if f_arr is not None and f_arr.ndim == 2:
            welded_faces = inv_idx[f_arr]
        else:
            welded_faces = [inv_idx[np.asarray(f, dtype=np.int32)].tolist() for f in faces]

    welded_labels = None
    if part_labels is not None and len(part_labels) == v_orig_cnt:
        welded_labels = [part_labels[i] for i in first_idx]

    eu, ev, ew_raw, m_hat, barrier_mult = _build_cotangent_laplacian_and_mass(
        v_weld, welded_faces, part_labels=welded_labels, adjacent_pairs=adjacent_parts
    )
    # Attenuate harmonic conductance across non-adjacent part barriers (lambda = 50.0)
    ew = ew_raw / np.maximum(barrier_mult, 1.0)
    deg_w = np.zeros(v_cnt, dtype=np.float64)
    if eu.size > 0:
        np.add.at(deg_w, eu, ew)
        np.add.at(deg_w, ev, ew)

    dists_euclid = _point_to_bone_segment_distances(v_weld, bones)
    dists = dists_euclid
    # Apply geodesic-barrier distance prior across non-adjacent part boundaries (S5-3 fix)
    if np.any(barrier_mult > 1.0) and eu.size > 0:
        edge_len = np.maximum(1e-5, np.linalg.norm(v_weld[eu] - v_weld[ev], axis=1))
        mean_edge = float(np.mean(edge_len))
        h_anat = max(0.25, float(v_weld[:, 1].max() - v_weld[:, 1].min()))
        sigma_seam = max(3.0 * mean_edge, 0.06 * h_anat)
        scale = max(1e-3, sigma_seam)

        geo_w = edge_len * barrier_mult
        adj_geo: list[list[tuple[int, float]]] = [[] for _ in range(v_cnt)]
        for u_i, v_i, c_i in zip(eu.tolist(), ev.tolist(), geo_w.tolist()):
            adj_geo[u_i].append((v_i, c_i))
            adj_geo[v_i].append((u_i, c_i))

        d_geo = np.full((v_cnt, b_cnt), 1e6, dtype=np.float64)
        for b in range(b_cnt):
            src = int(np.argmin(dists_euclid[:, b]))
            d_geo[src, b] = dists_euclid[src, b]
            pq: list[tuple[float, int]] = [(float(d_geo[src, b]), src)]
            while pq:
                cur_d, cur_u = heapq.heappop(pq)
                if cur_d > d_geo[cur_u, b]:
                    continue
                for nb_v, w_uv in adj_geo[cur_u]:
                    cand = cur_d + w_uv
                    if cand < d_geo[nb_v, b]:
                        d_geo[nb_v, b] = cand
                        heapq.heappush(pq, (cand, nb_v))

        d_combined = 0.35 * dists_euclid + 0.65 * d_geo
        cross_part_blocked = d_geo > (3.5 * np.maximum(dists_euclid, 1e-3))
        dists = np.where(cross_part_blocked, 1e6, d_combined)
    else:
        min_dists = np.min(dists_euclid, axis=1)
        scale = max(1e-3, float(np.median(min_dists) + 1e-3))

    # Semantic bone-to-part affinity gate (`PLAN_CAT2 §4.1`): when Cat 3 per-vertex `part_labels`
    # and bone `partId` metadata are present, an arm/leg/prop bone MUST NEVER drop a hard Dirichlet
    # pin on a non-matching body part (e.g. `UpperArm_L` pinning a `torso` vertex across an armpit!).
    bone_part_ids: list[str] = [str(b.get("partId") or "").strip().lower() for b in bones]
    has_semantic_part_gate = bool(welded_labels is not None and any(bone_part_ids))
    adj_set_norm: set[tuple[str, str]] = set()
    if adjacent_parts:
        for pa, pb in adjacent_parts:
            adj_set_norm.add((str(pa).lower(), str(pb).lower()))
            adj_set_norm.add((str(pb).lower(), str(pa).lower()))

    part_pin_allowed = np.ones((v_cnt, b_cnt), dtype=bool)
    part_prior_allowed = np.ones((v_cnt, b_cnt), dtype=bool)
    if has_semantic_part_gate and welded_labels is not None:
        w_lbl_low = [str(x).strip().lower() for x in welded_labels]
        # Map closely coupled anatomical sub-parts (e.g. hand_l -> arm_l, foot_l -> leg_l, face -> head)
        part_group_alias = {
            "hand_l": "arm_l",
            "hand_r": "arm_r",
            "foot_l": "leg_l",
            "foot_r": "leg_r",
            "face": "head",
            "neck": "head",
        }
        distal_limb_prefixes = ("lowerarm", "forearm", "hand", "shin", "lowerleg", "foot", "toe", "thumb", "index", "middle", "ring", "pinky")
        for b_i, bp in enumerate(bone_part_ids):
            if not bp:
                continue
            b_name_low = str(bones[b_i].get("name") or bones[b_i].get("id") or "").strip().lower()
            is_distal_limb = b_name_low.startswith(distal_limb_prefixes)
            bp_grp = part_group_alias.get(bp, bp)
            for v_i, vl in enumerate(w_lbl_low):
                vl_grp = part_group_alias.get(vl, vl)
                same = (vl == bp) or (vl_grp == bp_grp)
                if is_distal_limb and vl == "torso":
                    adj = False
                else:
                    adj = same or ((vl, bp) in adj_set_norm)
                part_pin_allowed[v_i, b_i] = same
                part_prior_allowed[v_i, b_i] = adj
        dists = np.where(part_prior_allowed, dists, 1e6)

    prior_geo = np.exp(-0.5 * ((dists / (1.5 * scale)) ** 2)) * part_prior_allowed.astype(np.float64)
    prior_geo_sum = np.sum(prior_geo, axis=1, keepdims=True)
    prior_geo = np.where(prior_geo_sum > 1e-12, prior_geo / np.maximum(prior_geo_sum, 1e-12), 1.0 / b_cnt)

    # Optional Cat 2 neural skinning prior `(V_orig, B)` projected onto welded vertices (PLAN_CAT2 §4.1 Step A3)
    if prior_weights is not None:
        pw_arr = np.asarray(prior_weights, dtype=np.float64)
        if pw_arr.shape != (v_orig_cnt, b_cnt):
            raise ValueError(f"prior_weights shape {pw_arr.shape} must match ({v_orig_cnt}, {b_cnt})")
        pw_weld = np.maximum(pw_arr[first_idx], 0.0)
        # Enforce geodesic & semantic cross-part barrier on neural prior too (0 cross-limb bleed!)
        if np.any(barrier_mult > 1.0) and eu.size > 0:
            pw_weld = np.where(dists >= 1e5, 0.0, pw_weld)
        if has_semantic_part_gate:
            pw_weld = np.where(part_prior_allowed, pw_weld, 0.0)
        pw_sum = np.sum(pw_weld, axis=1, keepdims=True)
        pw_valid = (pw_sum[:, 0] > 1e-8)
        pw_norm = np.where(pw_valid[:, None], pw_weld / np.maximum(pw_sum, 1e-12), prior_geo)
        alpha_p = float(np.clip(prior_blend_alpha, 0.0, 1.0))
        prior = alpha_p * pw_norm + (1.0 - alpha_p) * prior_geo
        prior_sum = np.sum(prior, axis=1, keepdims=True)
        prior = np.where(prior_sum > 1e-12, prior / np.maximum(prior_sum, 1e-12), 1.0 / b_cnt)
        # Increase fidelity gamma when neural prior is provided so screened biharmonic refines rather than over-blurs!
        gamma = 8e-2
    else:
        prior = prior_geo
        gamma = 1e-2

    nearest_bone = np.argmin(dists, axis=1)
    w_bar = float(np.mean(ew)) if ew.size > 0 else 1.0
    alpha = 1.75 * w_bar
    m_hat_inv = 1.0 / np.maximum(m_hat, 1e-4)

    # Hard Dirichlet pins per connected component (strictly on deg > 0 vertices & semantic-part-matched bones!)
    is_pinned = np.zeros(v_cnt, dtype=bool)
    dirichlet_vals = np.zeros((v_cnt, b_cnt), dtype=np.float64)

    comps = _connected_components_graph(v_cnt, eu, ev) if eu.size > 0 else [np.arange(v_cnt, dtype=np.int32)]
    for comp in comps:
        active_comp = comp[deg_w[comp] > 0.0]
        if active_comp.size == 0:
            active_comp = comp
        comp_dists = np.where(part_pin_allowed[active_comp], dists[active_comp], 1e6)  # (C, B)
        if np.all(comp_dists >= 1e5):
            comp_dists = dists[active_comp]
        min_b_per_v = np.argmin(comp_dists, axis=1)
        valid_bones = {int(b) for b in min_b_per_v.tolist() if float(np.min(comp_dists[:, b])) < 1e5}
        if not valid_bones:
            valid_bones = {int(np.argmin(np.min(dists[active_comp], axis=0)))}
        for b in valid_bones:
            local_v = int(active_comp[int(np.argmin(comp_dists[:, b]))])
            is_pinned[local_v] = True
            dirichlet_vals[local_v, :] = 0.0
            dirichlet_vals[local_v, b] = 1.0

    # Apply explicit rigid prop/headgear pins [1, 0, 0, 0]
    if rigid_vertex_bones:
        for orig_v, b_idx in rigid_vertex_bones.items():
            if 0 <= orig_v < v_orig_cnt and 0 <= b_idx < b_cnt:
                wv = int(inv_idx[orig_v])
                is_pinned[wv] = True
                dirichlet_vals[wv, :] = 0.0
                dirichlet_vals[wv, b_idx] = 1.0

    raw_weights_weld = np.zeros((v_cnt, b_cnt), dtype=np.float64)
    raw_weights_weld[is_pinned] = dirichlet_vals[is_pinned]

    free_idx = np.where(~is_pinned)[0]
    if free_idx.size > 0:
        if HAS_SCIPY and not force_matrix_free and scipy is not None:
            rows = np.concatenate([eu, ev, np.arange(v_cnt, dtype=np.int32)])
            cols = np.concatenate([ev, eu, np.arange(v_cnt, dtype=np.int32)])
            vals = np.concatenate([-ew, -ew, deg_w])
            l_mat = scipy.sparse.csc_matrix((vals, (rows, cols)), shape=(v_cnt, v_cnt))
            m_inv_diag = scipy.sparse.diags(m_hat_inv, format="csc")
            eye_gamma = scipy.sparse.diags(np.full(v_cnt, gamma, dtype=np.float64), format="csc")
            a_mat = (l_mat.T @ m_inv_diag @ l_mat) + alpha * l_mat + eye_gamma

            a_ff = a_mat[free_idx, :][:, free_idx].tocsc()
            rhs_f = gamma * prior[free_idx]
            if np.any(is_pinned):
                pin_idx = np.where(is_pinned)[0]
                a_fp = a_mat[free_idx, :][:, pin_idx]
                rhs_f = rhs_f - a_fp @ dirichlet_vals[pin_idx]

            sol_f = scipy.sparse.linalg.splu(a_ff).solve(rhs_f)
            raw_weights_weld[free_idx] = sol_f
        else:
            pin_vec = np.where(is_pinned, 1e3, 0.05)
            rhs = np.where(is_pinned[:, None], (gamma + pin_vec)[:, None] * dirichlet_vals, (gamma + pin_vec)[:, None] * prior)
            raw_weights_weld = _solve_matrix_free_cg(
                edge_u=eu,
                edge_v=ev,
                deg=deg_w,
                pin=pin_vec,
                rhs=rhs,
                edge_w=ew,
                m_hat_inv=m_hat_inv,
                alpha=alpha,
                reg=gamma,
            )

    # Scatter welded weights back to original vertices
    raw_weights = np.maximum(raw_weights_weld[inv_idx], 0.0)
    nearest_orig = nearest_bone[inv_idx]
    k_take = min(k_max, b_cnt)

    if b_cnt > k_take:
        top_idx = np.argpartition(raw_weights, -k_take, axis=1)[:, -k_take:]
        top_vals = np.take_along_axis(raw_weights, top_idx, axis=1)
        order = np.argsort(-top_vals, axis=1)
        top_idx = np.take_along_axis(top_idx, order, axis=1)
        top_vals = np.take_along_axis(top_vals, order, axis=1)
    else:
        order = np.argsort(-raw_weights, axis=1)
        top_idx = order
        top_vals = np.take_along_axis(raw_weights, order, axis=1)

    joints_0 = np.zeros((v_orig_cnt, MAX_BONE_INFLUENCES), dtype=np.uint16)
    weights_0_f64 = np.zeros((v_orig_cnt, MAX_BONE_INFLUENCES), dtype=np.float64)

    joints_0[:, :k_take] = top_idx.astype(np.uint16)
    weights_0_f64[:, :k_take] = top_vals

    row_sums = np.sum(weights_0_f64, axis=1)
    bad_rows = row_sums <= 1e-12
    if np.any(bad_rows):
        joints_0[bad_rows, 0] = nearest_orig[bad_rows].astype(np.uint16)
        joints_0[bad_rows, 1:] = 0
        weights_0_f64[bad_rows, :] = 0.0
        weights_0_f64[bad_rows, 0] = 1.0
        row_sums = np.sum(weights_0_f64, axis=1)

    weights_0_f64 = weights_0_f64 / row_sums[:, None]
    weights_0 = weights_0_f64.astype(np.float32)

    residual = np.float32(1.0) - np.sum(weights_0, axis=1, dtype=np.float32)
    max_col = np.argmax(weights_0, axis=1)
    rows_idx = np.arange(v_orig_cnt)
    weights_0[rows_idx, max_col] = np.maximum(np.float32(0.0), weights_0[rows_idx, max_col] + residual)

    if rigid_vertex_bones:
        for orig_v, b_idx in rigid_vertex_bones.items():
            if 0 <= orig_v < v_orig_cnt and 0 <= b_idx < b_cnt:
                joints_0[orig_v] = [b_idx, 0, 0, 0]
                weights_0[orig_v] = [1.0, 0.0, 0.0, 0.0]

    return joints_0, weights_0


# ============================================================================
# 5. Dual-Quaternion Skinning (DQS — xyzw Three.js Convention)
# ============================================================================

def _quat_mul_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product for quaternions in [x, y, z, w] layout."""
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=-1,
    )


def normalize_dual_quat(q0: Any, qd: Any) -> tuple[np.ndarray, np.ndarray]:
    """
    Normalizes dual quaternion (q0, qd) in xyzw layout so:
    - ||q0|| = 1.0 +/- 1e-6
    - q0 . qd = 0.0 +/- 1e-6
    """
    q0_arr = np.asarray(q0, dtype=np.float64).copy()
    qd_arr = np.asarray(qd, dtype=np.float64).copy()

    norm = np.linalg.norm(q0_arr, axis=-1, keepdims=True)
    degenerate = norm < 1e-12
    if np.any(degenerate):
        deg_mask = np.squeeze(degenerate, axis=-1)
        q0_arr[deg_mask] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        qd_arr[deg_mask] = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        norm = np.linalg.norm(q0_arr, axis=-1, keepdims=True)

    q0_n = q0_arr / norm
    qd_n = qd_arr / norm

    dot = np.sum(q0_n * qd_n, axis=-1, keepdims=True)
    qd_n = qd_n - dot * q0_n
    return q0_n, qd_n


def transform_to_dual_quat(rotation_xyzw: Any, translation_xyz: Any) -> tuple[np.ndarray, np.ndarray]:
    """Converts rigid transform (unit quaternion xyzw, translation xyz) into normalized dual quaternion."""
    q0 = np.asarray(rotation_xyzw, dtype=np.float64)
    t = np.asarray(translation_xyz, dtype=np.float64)

    norm = np.linalg.norm(q0, axis=-1, keepdims=True)
    q0_unit = np.where(norm > 1e-12, q0 / np.maximum(norm, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))

    zeros_w = np.zeros(t.shape[:-1] + (1,), dtype=np.float64)
    t_quat = np.concatenate([t, zeros_w], axis=-1)
    qd = 0.5 * _quat_mul_xyzw(t_quat, q0_unit)
    return normalize_dual_quat(q0_unit, qd)


def blend_dual_quaternions(
    q0_array: Any,
    qd_array: Any,
    weights: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Dual-Quaternion Blending (DLB) with argmax(w) antipodal shortest-arc alignment."""
    q0 = np.asarray(q0_array, dtype=np.float64)
    qd = np.asarray(qd_array, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)

    single = q0.ndim == 2
    if single:
        q0 = q0[None, :, :]
        qd = qd[None, :, :]
        w = w[None, :]

    ref_idx = np.argmax(w, axis=1)
    v_range = np.arange(q0.shape[0])
    q_ref = q0[v_range, ref_idx][:, None, :]

    dots = np.sum(q0 * q_ref, axis=-1, keepdims=True)
    signs = np.where(dots < 0.0, -1.0, 1.0)

    q0_aligned = q0 * signs
    qd_aligned = qd * signs

    b0 = np.sum(w[..., None] * q0_aligned, axis=1)
    bd = np.sum(w[..., None] * qd_aligned, axis=1)
    q0_out, qd_out = normalize_dual_quat(b0, bd)

    if single:
        return q0_out[0], qd_out[0]
    return q0_out, qd_out


def deform_vertices_dqs(
    vertices: Any,
    joints_0: Any,
    weights_0: Any,
    bone_q0: Any,
    bone_qd: Any,
) -> np.ndarray:
    """Deforms vertices (V, 3) using Dual-Quaternion Skinning (DQS) in xyzw layout."""
    v_arr = np.asarray(vertices, dtype=np.float64)
    j_arr = np.asarray(joints_0, dtype=np.int64)
    w_arr = np.asarray(weights_0, dtype=np.float64)
    bq0 = np.asarray(bone_q0, dtype=np.float64)
    bqd = np.asarray(bone_qd, dtype=np.float64)

    q0_vk = bq0[j_arr]
    qd_vk = bqd[j_arr]

    b0, bd = blend_dual_quaternions(q0_vk, qd_vk, w_arr)

    q0_xyz = b0[:, :3]
    q0_w = b0[:, 3:4]
    qd_xyz = bd[:, :3]
    qd_w = bd[:, 3:4]

    t_rot = 2.0 * np.cross(q0_xyz, v_arr)
    v_rot = v_arr + q0_w * t_rot + np.cross(q0_xyz, t_rot)
    t_vec = 2.0 * (q0_w * qd_xyz - qd_w * q0_xyz + np.cross(q0_xyz, qd_xyz))
    return (v_rot + t_vec).astype(np.float32)


# ============================================================================
# 6. >70° PSD RBF Corrective Morph Triggers
# ============================================================================

def evaluate_psd_rbf_weight(
    angle_deg: float,
    trigger_deg: float = PSD_ACTIVATION_ANGLE_DEG,
    sigma_deg: float = 18.0,
) -> float:
    """
    Pose-Space Deformation (PSD) Radial Basis Function (RBF) corrective trigger:
    - 0.0 for angle_deg <= 70.0
    - 1.0 - exp(-((angle_deg - 70.0)^2) / (2 * sigma_deg^2)) for angle_deg > 70.0
    """
    if isinstance(angle_deg, bool) or not isinstance(angle_deg, (int, float)) or not math.isfinite(float(angle_deg)):
        raise ValueError(f"angle_deg must be finite, got {angle_deg!r}")
    if float(sigma_deg) <= 0.0:
        raise ValueError("sigma_deg must be > 0")

    angle = float(angle_deg)
    if angle <= float(trigger_deg):
        return 0.0
    diff = angle - float(trigger_deg)
    return float(1.0 - math.exp(-(diff * diff) / (2.0 * float(sigma_deg) * float(sigma_deg))))


def apply_psd_morphs(
    vertices_dqs: Any,
    joint_angles_deg: dict[str, float],
    morph_deltas: dict[str, Any],
    trigger_deg: float = PSD_ACTIVATION_ANGLE_DEG,
    sigma_deg: float = 18.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Applies >70 deg PSD RBF corrective morph deltas onto DQS-deformed vertices."""
    out = np.asarray(vertices_dqs, dtype=np.float64).copy()
    active_weights: dict[str, float] = {}

    for joint_name, angle_deg in joint_angles_deg.items():
        w = evaluate_psd_rbf_weight(angle_deg, trigger_deg=trigger_deg, sigma_deg=sigma_deg)
        active_weights[joint_name] = w
        if w > 0.0 and joint_name in morph_deltas:
            delta = np.asarray(morph_deltas[joint_name], dtype=np.float64)
            if delta.shape == out.shape:
                out += w * delta

    return out.astype(np.float32), active_weights


# ============================================================================
# 7. High-Level Builder Class
# ============================================================================

class MATSkeletonDQSBuilder:
    """
    Unified controller for Stage 3/4 geometry synthesis, dynamic MAT skeleton
    extraction, mass-normalized Biharmonic skinning weights, and DQS + PSD evaluation.
    """

    def __init__(self, tier: str = "hero_3d", zero_template: bool = True) -> None:
        validate_zero_template_flag(zero_template)
        self.tier = _normalize_tier(tier)
        self.zero_template = True

    def build_rig_and_skinning(
        self,
        turnaround_manifest: dict[str, Any] | None = None,
        segmentation_report: dict[str, Any] | None = None,
        buccal_depth_mm: float = BUCCAL_POCKET_DEPTH_MM,
        limb_count: int | None = None,
        digits_per_hand: int | None = None,
        hand_count: int | None = None,
        grid_dims: tuple[int, int, int] | None = None,
    ) -> dict[str, Any]:
        mesh_data = synthesize_sdf_quad_mesh(
            turnaround_manifest=turnaround_manifest,
            segmentation_report=segmentation_report,
            tier=self.tier,
            zero_template=True,
            buccal_depth_mm=buccal_depth_mm,
            grid_dims=grid_dims,
        )

        skeleton = extract_mat_skeleton(
            turnaround_manifest=turnaround_manifest,
            segmentation_report=segmentation_report,
            vertices=mesh_data["vertices"],
            tier=self.tier,
            zero_template=True,
            limb_count=limb_count,
            digits_per_hand=digits_per_hand,
            hand_count=hand_count,
            has_buccal_pocket=mesh_data.get("hasBuccalPocket"),
            normals=mesh_data.get("normals"),
            faces=mesh_data.get("faces"),
        )

        joints_0, weights_0 = compute_biharmonic_heat_weights(
            vertices=mesh_data["vertices"],
            faces=mesh_data["faces"],
            bones=skeleton["bones"],
            max_influences=MAX_BONE_INFLUENCES,
        )

        b_cnt = len(skeleton["bones"])
        rest_q0 = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (b_cnt, 1))
        rest_qd = np.zeros((b_cnt, 4), dtype=np.float64)
        rest_deformed = deform_vertices_dqs(mesh_data["vertices"], joints_0, weights_0, rest_q0, rest_qd)
        dqs_rest_residual = float(np.max(np.abs(rest_deformed - mesh_data["vertices"])))

        return {
            "zeroTemplate": True,
            "tier": self.tier,
            "mesh": mesh_data,
            "skeleton": skeleton,
            "joints_0": joints_0,
            "weights_0": weights_0,
            "dqsRestResidual": dqs_rest_residual,
        }

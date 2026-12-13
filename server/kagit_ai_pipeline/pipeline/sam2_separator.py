"""
KÂĞIT Faz 3 — Stage 2: SAM-2 Semantic Limb Separator & "No-Mitten-Hand" Cleft Gate.

Implements:
  - Semantic 10-part character limb segmentation (head, torso, arm_l/r, hand_l/r, leg_l/r, foot_l/r).
  - Vectorized NumPy binary morphology (erode, dilate, open) and 8-connected components.
  - Vectorized Zhang-Suen medial axis thinning + skeleton-guided adaptive dilation
    to protect thin (< 4 px) finger strokes from erosion amputation.
  - Interdigital U-cleft valley carving (D_cleft >= 3.0 mm) with Voronoi midline protection
    and fused-mitten lane carving fallback.
  - Automated "No-Mitten-Hand" ("Eldiven El Yok") quality gate catching both narrow clefts
    and single-blob webbing, with Δr = +1.5 mm auto-retry loop.
"""

from __future__ import annotations

import math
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

from .headless_blender_remesh import MIN_CLEFT_SEPARATION_MM, validate_zero_template_flag
from .turnaround_generator import (
    DEFAULT_CANVAS_SIZE,
    _compute_exact_edt,
    _normalize_tier,
    normalize_silhouette_input,
)

SEMANTIC_LIMB_LABELS: tuple[str, ...] = (
    "head",
    "torso",
    "arm_l",
    "arm_r",
    "hand_l",
    "hand_r",
    "leg_l",
    "leg_r",
    "foot_l",
    "foot_r",
)

RETRY_RADIUS_STEP_MM: float = 1.5
MAX_CLEFT_RETRY_ATTEMPTS: int = 4
THIN_STROKE_THRESHOLD_PX: float = 4.0
SKELETAL_DILATION_RADIUS_PX: int = 4
DEFAULT_PX_PER_MM: float = 0.59


def _to_bool_mask_2d(mask: Any) -> np.ndarray:
    if HAS_PIL and Image is not None and isinstance(mask, Image.Image):
        arr = np.asarray(mask)
    elif isinstance(mask, np.ndarray):
        arr = mask
    else:
        raise ValueError(f"Unsupported mask type: {type(mask).__name__}")

    if arr.ndim == 3:
        if arr.shape[2] == 4:
            return arr[:, :, 3] > 16
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        else:
            return np.any(arr > 0, axis=2)

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {arr.shape}")

    if arr.dtype == np.bool_:
        return arr.copy()
    if float(np.max(arr)) > 16.0:
        return arr > 16
    return arr > 0


def _disk_struct(radius_px: int) -> np.ndarray:
    r = max(0, int(radius_px))
    if r == 0:
        return np.ones((1, 1), dtype=bool)
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= (r * r)


def _disk_offsets(radius_px: int) -> list[tuple[int, int]]:
    r = max(0, int(radius_px))
    if r == 0:
        return [(0, 0)]
    r2 = r * r
    return [
        (dy, dx)
        for dy in range(-r, r + 1)
        for dx in range(-r, r + 1)
        if dx * dx + dy * dy <= r2
    ]


def morphological_dilate(mask: Any, radius_px: int) -> np.ndarray:
    """Vectorized 2D binary morphological dilation with a Euclidean disk of `radius_px`."""
    fg = _to_bool_mask_2d(mask)
    r = int(radius_px)
    if r <= 0 or not np.any(fg):
        return fg.copy()

    if HAS_SCIPY and scipy is not None:
        return scipy.ndimage.binary_dilation(fg, structure=_disk_struct(r)).astype(bool)

    h, w = fg.shape
    padded = np.pad(fg, r, mode="constant", constant_values=False)
    out = np.zeros((h, w), dtype=bool)
    for dy, dx in _disk_offsets(r):
        out |= padded[r + dy : r + dy + h, r + dx : r + dx + w]
    return out


def morphological_erode(mask: Any, radius_px: int) -> np.ndarray:
    """Vectorized 2D binary morphological erosion with a Euclidean disk of `radius_px`."""
    fg = _to_bool_mask_2d(mask)
    r = int(radius_px)
    if r <= 0 or not np.any(fg):
        return fg.copy()

    if HAS_SCIPY and scipy is not None:
        return scipy.ndimage.binary_erosion(
            fg, structure=_disk_struct(r), border_value=0
        ).astype(bool)

    h, w = fg.shape
    padded = np.pad(fg, r, mode="constant", constant_values=False)
    out = np.ones((h, w), dtype=bool)
    for dy, dx in _disk_offsets(r):
        out &= padded[r + dy : r + dy + h, r + dx : r + dx + w]
    return out


def morphological_open(mask: Any, radius_px: int) -> np.ndarray:
    """Vectorized 2D binary morphological opening (erosion followed by dilation)."""
    eroded = morphological_erode(mask, radius_px)
    return morphological_dilate(eroded, radius_px)


def zhang_suen_skeletonize(mask: Any, max_iters: int = 64) -> np.ndarray:
    """
    Vectorized Zhang-Suen 2-subiteration medial axis thinning using 8 shifted NumPy slice views.
    Zero Python per-pixel nested loops; preserves 1-px connected skeleton topology.
    """
    fg = _to_bool_mask_2d(mask)
    if not np.any(fg):
        return fg.copy()

    h, w = fg.shape
    img = np.zeros((h + 2, w + 2), dtype=np.uint8)
    img[1:-1, 1:-1] = fg.astype(np.uint8)

    for _ in range(max(1, int(max_iters))):
        changed = False

        # Sub-iteration 1
        p1 = img[1:-1, 1:-1]
        p2 = img[:-2, 1:-1]
        p3 = img[:-2, 2:]
        p4 = img[1:-1, 2:]
        p5 = img[2:, 2:]
        p6 = img[2:, 1:-1]
        p7 = img[2:, :-2]
        p8 = img[1:-1, :-2]
        p9 = img[:-2, :-2]

        b1 = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
        a1 = (
            ((p2 == 0) & (p3 == 1)).astype(np.uint8)
            + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
            + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
            + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
            + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
            + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
            + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
            + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
        )
        del1 = (
            (p1 == 1)
            & (b1 >= 2)
            & (b1 <= 6)
            & (a1 == 1)
            & ((p2 * p4 * p6) == 0)
            & ((p4 * p6 * p8) == 0)
        )
        if np.any(del1):
            p1[del1] = 0
            changed = True

        # Sub-iteration 2 (re-evaluate views over updated img)
        p1 = img[1:-1, 1:-1]
        p2 = img[:-2, 1:-1]
        p3 = img[:-2, 2:]
        p4 = img[1:-1, 2:]
        p5 = img[2:, 2:]
        p6 = img[2:, 1:-1]
        p7 = img[2:, :-2]
        p8 = img[1:-1, :-2]
        p9 = img[:-2, :-2]

        b2 = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
        a2 = (
            ((p2 == 0) & (p3 == 1)).astype(np.uint8)
            + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
            + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
            + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
            + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
            + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
            + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
            + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
        )
        del2 = (
            (p1 == 1)
            & (b2 >= 2)
            & (b2 <= 6)
            & (a2 == 1)
            & ((p2 * p4 * p8) == 0)
            & ((p2 * p6 * p8) == 0)
        )
        if np.any(del2):
            p1[del2] = 0
            changed = True

        if not changed:
            break

    return img[1:-1, 1:-1] > 0


def skeleton_guided_dilate(
    mask: Any,
    radius_px: int = SKELETAL_DILATION_RADIUS_PX,
    thin_threshold_px: float = THIN_STROKE_THRESHOLD_PX,
) -> np.ndarray:
    """
    Protects thin (< 4 px) finger strokes from morphological amputation by identifying
    thin skeleton pixels S_thin via exact 2D EDT thickness estimation and applying
    localized dilation: X_dilated = X | (S_thin ⊕ B_r).
    """
    fg = _to_bool_mask_2d(mask)
    if not np.any(fg):
        return fg.copy()

    skel = zhang_suen_skeletonize(fg)
    edt = _compute_exact_edt(fg)
    # Discrete stroke width at pixel center: 1-px -> 1.0, 2-px -> 1.0, 3-px -> 3.0, 5-px -> 5.0
    local_thickness_px = np.maximum(1.0, 2.0 * edt - 1.0)
    thin_skel = skel & (local_thickness_px < float(thin_threshold_px))

    if not np.any(thin_skel):
        return fg.copy()

    return fg | morphological_dilate(thin_skel, int(radius_px))


def connected_components_8(mask: Any) -> tuple[np.ndarray, int]:
    """
    Vectorized 8-connected component labeling.
    Uses `scipy.ndimage.label` when available, else pure-NumPy vectorized
    Shiloach-Vishkin union-find with pointer jumping (zero per-pixel nested loops).
    """
    fg = _to_bool_mask_2d(mask)
    h, w = fg.shape
    if not np.any(fg):
        return np.zeros((h, w), dtype=np.int32), 0

    if HAS_SCIPY and scipy is not None:
        structure = np.ones((3, 3), dtype=np.int32)
        labels, count = scipy.ndimage.label(fg, structure=structure)
        return labels.astype(np.int32), int(count)

    ys, xs = np.nonzero(fg)
    n = ys.size
    idx_grid = np.full((h, w), -1, dtype=np.int32)
    idx_grid[ys, xs] = np.arange(n, dtype=np.int32)

    edge_u_parts: list[np.ndarray] = []
    edge_v_parts: list[np.ndarray] = []

    # East
    m_e = fg[:, :-1] & fg[:, 1:]
    if np.any(m_e):
        edge_u_parts.append(idx_grid[:, :-1][m_e])
        edge_v_parts.append(idx_grid[:, 1:][m_e])
    # South
    m_s = fg[:-1, :] & fg[1:, :]
    if np.any(m_s):
        edge_u_parts.append(idx_grid[:-1, :][m_s])
        edge_v_parts.append(idx_grid[1:, :][m_s])
    # South-East
    m_se = fg[:-1, :-1] & fg[1:, 1:]
    if np.any(m_se):
        edge_u_parts.append(idx_grid[:-1, :-1][m_se])
        edge_v_parts.append(idx_grid[1:, 1:][m_se])
    # North-East
    m_ne = fg[1:, :-1] & fg[:-1, 1:]
    if np.any(m_ne):
        edge_u_parts.append(idx_grid[1:, :-1][m_ne])
        edge_v_parts.append(idx_grid[:-1, 1:][m_ne])

    parent = np.arange(n, dtype=np.int32)
    if edge_u_parts:
        edge_u = np.concatenate(edge_u_parts)
        edge_v = np.concatenate(edge_v_parts)
        for _ in range(64):
            pu = parent[edge_u]
            pv = parent[edge_v]
            diff = pu != pv
            if not np.any(diff):
                break
            pu_d = pu[diff]
            pv_d = pv[diff]
            hi = np.maximum(pu_d, pv_d)
            lo = np.minimum(pu_d, pv_d)
            np.minimum.at(parent, hi, lo)
            while True:
                nxt = parent[parent]
                if np.array_equal(nxt, parent):
                    break
                parent = nxt

    _, inv = np.unique(parent, return_inverse=True)
    labels = np.zeros((h, w), dtype=np.int32)
    labels[ys, xs] = (inv + 1).astype(np.int32)
    return labels, int(labels.max())


def _detect_distal_direction(crop: np.ndarray) -> str:
    """Detects whether distal fingertips point up, down, left, or right."""
    bh, bw = crop.shape
    if bh == 0 or bw == 0:
        return "up"

    if bw > int(round(bh * 1.2)):
        split = max(1, int(round(0.45 * bw)))
        _, n_left = connected_components_8(crop[:, :split])
        _, n_right = connected_components_8(crop[:, bw - split :])
        if n_left > n_right:
            return "left"
        if n_right > n_left:
            return "right"
        tip = max(1, int(round(0.15 * bw)))
        l_span = int(np.count_nonzero(np.any(crop[:, :tip], axis=1)))
        r_span = int(np.count_nonzero(np.any(crop[:, bw - tip :], axis=1)))
        return "left" if l_span >= r_span else "right"

    split = max(1, int(round(0.45 * bh)))
    _, n_top = connected_components_8(crop[:split, :])
    _, n_bot = connected_components_8(crop[bh - split :, :])
    if n_top > n_bot:
        return "up"
    if n_bot > n_top:
        return "down"

    tip = max(1, int(round(0.15 * bh)))
    top_cols = np.nonzero(np.any(crop[:tip, :], axis=0))[0]
    bot_cols = np.nonzero(np.any(crop[bh - tip :, :], axis=0))[0]
    top_span = int(top_cols[-1] - top_cols[0] + 1) if top_cols.size else 0
    bot_span = int(bot_cols[-1] - bot_cols[0] + 1) if bot_cols.size else 0
    return "up" if top_span >= bot_span else "down"


def _orient_to_distal_up(crop: np.ndarray, direction: str) -> np.ndarray:
    if direction == "up":
        return crop
    if direction == "down":
        return np.flipud(crop)
    if direction == "left":
        return np.rot90(crop, k=-1)
    if direction == "right":
        return np.rot90(crop, k=1)
    return crop


def _unorient_from_distal_up(crop: np.ndarray, direction: str) -> np.ndarray:
    if direction == "up":
        return crop
    if direction == "down":
        return np.flipud(crop)
    if direction == "left":
        return np.rot90(crop, k=1)
    if direction == "right":
        return np.rot90(crop, k=-1)
    return crop


def _compute_pairwise_min_gap_px(labels: np.ndarray, comp_ids: list[int]) -> float:
    """
    Computes minimum inter-component background gap in pixels across distinct components
    using vectorized Euclidean distance transform from each component.
    """
    if len(comp_ids) < 2:
        return 0.0

    min_center_dist = float("inf")
    for idx in range(len(comp_ids)):
        cid = comp_ids[idx]
        comp_mask = labels == cid
        # EDT on ~comp_mask gives distance from every pixel to nearest pixel of `comp_mask`
        dist_from_comp = _compute_exact_edt(~comp_mask)
        other_mask = (labels > 0) & (labels != cid)
        if np.any(other_mask):
            d = float(np.min(dist_from_comp[other_mask]))
            if d < min_center_dist:
                min_center_dist = d

    if not math.isfinite(min_center_dist):
        return 0.0
    # Two pixels separated by `k` background pixels have center-to-center distance `k + 1`
    return max(0.0, min_center_dist - 1.0)


def evaluate_no_mitten_hand_gate(
    hand_mask: Any,
    expected_digits: int | None = None,
    min_cleft_mm: float = MIN_CLEFT_SEPARATION_MM,
    px_per_mm: float = DEFAULT_PX_PER_MM,
) -> dict[str, Any]:
    """
    Automated "No-Mitten-Hand" ("Eldiven El Yok") quality gate.
    Evaluates the distal 45% finger zone using vectorized connected components,
    pairwise Euclidean cleft gap measurement, and single-blob mitten webbing checks.
    """
    fg = _to_bool_mask_2d(hand_mask)
    if not np.any(fg):
        return {
            "passed": False,
            "webbing_detected": True,
            "digit_count": 0,
            "cleft_separation_mm": 0.0,
            "min_gap_px": 0.0,
            "aspect_ratio": 0.0,
            "fill_ratio": 0.0,
            "reason": "empty_hand_mask",
            "u_cleft_topology": False,
        }

    ys, xs = np.nonzero(fg)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    crop = fg[y0 : y1 + 1, x0 : x1 + 1]
    direction = _detect_distal_direction(crop)
    canonical = _orient_to_distal_up(crop, direction)

    bh, _ = canonical.shape
    distal_h = max(2, int(round(0.45 * bh)))
    distal_zone = canonical[:distal_h, :]
    if not np.any(distal_zone):
        return {
            "passed": False,
            "webbing_detected": True,
            "digit_count": 0,
            "cleft_separation_mm": 0.0,
            "min_gap_px": 0.0,
            "aspect_ratio": 0.0,
            "fill_ratio": 0.0,
            "reason": "empty_distal_zone",
            "u_cleft_topology": False,
        }

    dys, dxs = np.nonzero(distal_zone)
    dy0, dy1 = int(dys.min()), int(dys.max())
    dx0, dx1 = int(dxs.min()), int(dxs.max())
    distal_width = float(dx1 - dx0 + 1)
    distal_length = float(dy1 - dy0 + 1)
    distal_area = float(dys.size)
    aspect_ratio = distal_width / max(1.0, distal_length)
    fill_ratio = distal_area / max(1.0, distal_width * distal_length)

    labels, raw_count = connected_components_8(distal_zone)
    min_comp_area = 2 if distal_area >= 12 else 1
    comp_ids: list[int] = []
    comp_widths: list[float] = []
    for cid in range(1, raw_count + 1):
        c_mask = labels == cid
        if int(np.count_nonzero(c_mask)) >= min_comp_area:
            _, cxs = np.nonzero(c_mask)
            comp_ids.append(cid)
            comp_widths.append(float(cxs.max() - cxs.min() + 1))

    digit_count = len(comp_ids)
    min_gap_px = _compute_pairwise_min_gap_px(labels, comp_ids) if digit_count >= 2 else 0.0
    cleft_mm = min_gap_px / max(1e-6, float(px_per_mm))

    webbing_detected = False
    reason = "passed"

    if expected_digits is not None and digit_count < int(expected_digits):
        webbing_detected = True
        reason = f"insufficient_digits:{digit_count}<{expected_digits}"
    elif digit_count >= 2:
        med_w = float(np.median(comp_widths))
        max_w = float(np.max(comp_widths))
        min_w = float(np.min(comp_widths))
        wide_blob_thresh = max(12.0, 4.0 * float(min_cleft_mm) * float(px_per_mm))
        if max_w > 1.9 * max(1.0, med_w) or (
            digit_count == 2 and max_w > wide_blob_thresh and max_w > 2.2 * max(1.0, min_w)
        ):
            webbing_detected = True
            reason = f"merged_multi_finger_blob:max_w={max_w:.1f}>1.9*med={med_w:.1f}"
        elif cleft_mm < float(min_cleft_mm):
            webbing_detected = True
            reason = f"cleft_below_minimum:{cleft_mm:.2f}mm<{min_cleft_mm:.2f}mm"
    elif digit_count == 1:
        wide_mitten_thresh = max(14.0, 4.5 * float(min_cleft_mm) * float(px_per_mm))
        if (aspect_ratio > 0.65 or distal_width > wide_mitten_thresh) and fill_ratio > 0.72:
            webbing_detected = True
            reason = (
                f"single_blob_mitten_webbing:ar={aspect_ratio:.2f},w={distal_width:.1f},fill={fill_ratio:.2f}"
            )
        elif aspect_ratio > 0.65:
            webbing_detected = True
            reason = f"single_blob_wide_aspect:ar={aspect_ratio:.2f}>0.65"
    else:
        webbing_detected = True
        reason = "no_valid_digits"

    passed = (not webbing_detected) and (
        (digit_count >= 2 and cleft_mm >= float(min_cleft_mm))
        or (digit_count == 1 and aspect_ratio <= 0.65)
    )

    return {
        "passed": bool(passed),
        "webbing_detected": bool(webbing_detected),
        "digit_count": int(digit_count),
        "cleft_separation_mm": float(round(cleft_mm, 4)),
        "min_gap_px": float(round(min_gap_px, 4)),
        "aspect_ratio": float(round(aspect_ratio, 4)),
        "fill_ratio": float(round(fill_ratio, 4)),
        "reason": reason,
        "u_cleft_topology": bool(passed and digit_count >= 2),
    }


def _carve_voronoi_valleys(
    canonical: np.ndarray,
    skel_digits: np.ndarray,
    cleft_px: int,
    carve_depth: int,
) -> np.ndarray:
    """
    Branch A: Carves U-bottomed interdigital valleys along Voronoi midlines between
    distinct digit skeletons while protecting the digit skeleton cores.
    """
    bh, bw = canonical.shape
    distal_h = max(2, int(round(0.45 * bh)))
    skel_zone = skel_digits[:distal_h, :]
    labels, num_trunks = connected_components_8(skel_zone)
    if num_trunks < 2:
        return canonical

    # Compute Euclidean distance field from each digit trunk over the carve zone
    trunk_dists: list[np.ndarray] = []
    for cid in range(1, num_trunks + 1):
        t_mask = labels == cid
        if int(np.count_nonzero(t_mask)) < 2:
            continue
        padded_t = np.zeros((carve_depth, bw), dtype=bool)
        padded_t[:distal_h, :] = t_mask
        trunk_dists.append(_compute_exact_edt(~padded_t))

    if len(trunk_dists) < 2:
        return canonical

    stacked = np.stack(trunk_dists, axis=0)
    sorted_d = np.sort(stacked, axis=0)
    d1 = sorted_d[0]
    d2 = sorted_d[1]

    # Rounded U-bottom taper anchored below the distal 45% measurement zone
    yy = np.arange(carve_depth, dtype=np.float32)[:, None]
    u_radius = float(max(2, carve_depth - distal_h))
    y_u_start = float(distal_h)
    t_u = np.clip((yy - y_u_start) / max(1.0, u_radius), 0.0, 1.0)
    u_scale = np.sqrt(np.maximum(0.0, 1.0 - t_u * t_u))
    effective_cleft = np.where(yy >= y_u_start, float(cleft_px) * u_scale, float(cleft_px))

    valley_mask = (d2 - d1) <= np.maximum(0.5, effective_cleft)

    # Protect 1-px digit skeleton cores unconditionally so thin (< 4 px) strokes remain
    # unbroken without dilating into narrow interdigital valleys on closely spaced fingers.
    full_skel_zone = np.zeros((carve_depth, bw), dtype=bool)
    full_skel_zone[:distal_h, :] = skel_zone
    protected_core = full_skel_zone

    carved = canonical.copy()
    carved[:carve_depth, :] &= ~(valley_mask & ~protected_core)
    return carved


def _carve_fused_mitten_lanes(
    canonical: np.ndarray,
    cleft_px: int,
    carve_depth: int,
    px_per_mm: float,
    expected_digits: int | None,
) -> np.ndarray:
    """
    Branch B: Fused solid-mitten fallback. Partitions the wide distal span into
    `k` finger lanes and carves U-bottomed interdigital slots through the distal zone.
    """
    bh, bw = canonical.shape
    distal_h = max(2, int(round(0.45 * bh)))
    distal_slice = canonical[:distal_h, :]
    if not np.any(distal_slice):
        return canonical

    # Measure span near mid-distal height so rounded mitten fingertips don't shrink span
    sample_row = min(distal_h - 1, max(0, int(round(0.75 * distal_h))))
    row_cols = np.nonzero(distal_slice[sample_row, :])[0]
    if row_cols.size < 4:
        _, row_cols = np.nonzero(distal_slice)
    x_left = int(row_cols.min())
    x_right = int(row_cols.max())
    span_w = x_right - x_left + 1

    if expected_digits is not None and int(expected_digits) >= 2:
        k = int(expected_digits)
    else:
        k = max(2, min(5, int(round(span_w / max(6.0, 8.0 * float(px_per_mm))))))

    # Ensure each lane has >= 2 px width while keeping cleft >= cleft_px
    slot_w = max(2, int(cleft_px))
    while k > 2 and (span_w - (k - 1) * slot_w) < (2 * k):
        if expected_digits is not None:
            break
        k -= 1
    if (span_w - (k - 1) * slot_w) < (2 * k) and k >= 2:
        slot_w = max(2, (span_w - 2 * k) // max(1, k - 1))

    carved = canonical.copy()
    yy_grid, xx_grid = np.mgrid[0:carve_depth, 0:bw].astype(np.float32)
    half_slot = 0.5 * float(slot_w)
    u_radius = max(2.0, float(carve_depth - distal_h))
    y_u_start = float(distal_h)

    for j in range(1, k):
        xc = float(x_left) + (float(j) * float(span_w)) / float(k)
        # Rectangular upper slot + semi-circular U-bottom
        t_u = np.clip((yy_grid - y_u_start) / max(1.0, u_radius), 0.0, 1.0)
        local_half_w = np.where(
            yy_grid >= y_u_start,
            half_slot * np.sqrt(np.maximum(0.0, 1.0 - t_u * t_u)),
            half_slot,
        )
        slot_mask = np.abs(xx_grid - xc) <= (local_half_w - 0.05)
        carved[:carve_depth, :] &= ~slot_mask

    return carved


def carve_interdigital_u_clefts(
    hand_mask: Any,
    cleft_mm: float = MIN_CLEFT_SEPARATION_MM,
    px_per_mm: float = DEFAULT_PX_PER_MM,
    expected_digits: int | None = None,
    seed_skeleton: np.ndarray | None = None,
    allow_mitten_lane_carve: bool = True,
) -> np.ndarray:
    """
    Carves U-shaped interdigital valleys of width >= `cleft_mm` through the distal 45% zone.
    Uses Branch A (Voronoi valley carving with thin-stroke skeleton protection) when >= 2
    digit trunks exist, and Branch B (U-bottomed lane carving) on fused mitten blobs.
    """
    fg = _to_bool_mask_2d(hand_mask)
    if not np.any(fg):
        return fg.copy()

    ys, xs = np.nonzero(fg)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    crop = fg[y0 : y1 + 1, x0 : x1 + 1]
    direction = _detect_distal_direction(crop)
    canonical = _orient_to_distal_up(crop, direction)

    bh, _ = canonical.shape
    distal_h = max(2, int(round(0.45 * bh)))
    carve_depth = min(bh - 1, max(distal_h + 2, int(round(0.50 * bh))))
    cleft_px = max(2, int(math.ceil(float(cleft_mm) * float(px_per_mm))))

    if seed_skeleton is not None:
        seed_crop = _to_bool_mask_2d(seed_skeleton)[y0 : y1 + 1, x0 : x1 + 1]
        skel = _orient_to_distal_up(seed_crop, direction)
    else:
        skel = zhang_suen_skeletonize(canonical)

    skel_labels, raw_trunks = connected_components_8(skel[:distal_h, :])
    min_trunk_len = max(3, distal_h // 4)
    num_trunks = sum(
        1
        for cid in range(1, raw_trunks + 1)
        if int(np.count_nonzero(skel_labels == cid)) >= min_trunk_len
    )

    if num_trunks >= 2 and (expected_digits is None or num_trunks >= int(expected_digits)):
        carved_canonical = _carve_voronoi_valleys(
            canonical=canonical,
            skel_digits=skel,
            cleft_px=cleft_px,
            carve_depth=carve_depth,
        )
    elif allow_mitten_lane_carve:
        carved_canonical = _carve_fused_mitten_lanes(
            canonical=canonical,
            cleft_px=cleft_px,
            carve_depth=carve_depth,
            px_per_mm=px_per_mm,
            expected_digits=expected_digits,
        )
    else:
        carved_canonical = canonical

    unoriented = _unorient_from_distal_up(carved_canonical, direction)
    out = fg.copy()
    out[y0 : y1 + 1, x0 : x1 + 1] = unoriented
    return out


def separate_hand_clefts_with_retry(
    hand_mask: Any,
    min_cleft_mm: float = MIN_CLEFT_SEPARATION_MM,
    delta_r_mm: float = RETRY_RADIUS_STEP_MM,
    max_retries: int = MAX_CLEFT_RETRY_ATTEMPTS,
    px_per_mm: float = DEFAULT_PX_PER_MM,
    expected_digits: int | None = None,
) -> dict[str, Any]:
    """
    Executes Zhang-Suen skeleton-guided thin-stroke protection + U-cleft separation
    guarded by the "No-Mitten-Hand" quality gate with automatic Δr = +1.5 mm retry loop.
    """
    if float(min_cleft_mm) < MIN_CLEFT_SEPARATION_MM:
        raise ValueError(
            f"min_cleft_mm ({min_cleft_mm}) violates minimum >= {MIN_CLEFT_SEPARATION_MM} mm."
        )

    orig_mask = _to_bool_mask_2d(hand_mask)
    if not np.any(orig_mask):
        return {
            "hand_mask": orig_mask,
            "passed": False,
            "cleft_separation_mm": 0.0,
            "retry_count": 0,
            "retry_radii_mm": [],
            "attempt_history": [],
            "detected_digits": 0,
            "u_cleft_topology": False,
            "thin_stroke_protected": False,
            "gate_report": evaluate_no_mitten_hand_gate(
                orig_mask,
                expected_digits=expected_digits,
                min_cleft_mm=min_cleft_mm,
                px_per_mm=px_per_mm,
            ),
        }

    # Preserve original medial skeleton BEFORE thin-stroke dilation so closely spaced
    # < 4 px fingers keep their distinct digit trunks during Voronoi valley carving.
    orig_skel = zhang_suen_skeletonize(orig_mask)
    protected_mask = skeleton_guided_dilate(
        orig_mask,
        radius_px=SKELETAL_DILATION_RADIUS_PX,
        thin_threshold_px=THIN_STROKE_THRESHOLD_PX,
    )
    thin_protected = bool(np.any(protected_mask & ~orig_mask))

    initial_gate = evaluate_no_mitten_hand_gate(
        orig_mask,
        expected_digits=expected_digits,
        min_cleft_mm=min_cleft_mm,
        px_per_mm=px_per_mm,
    )

    radius_mm = float(min_cleft_mm)
    retry_radii_mm: list[float] = []
    attempt_history: list[dict[str, Any]] = []
    current_mask = protected_mask
    best_gate = initial_gate
    retry_count = 0

    for attempt in range(max(1, int(max_retries) + 1)):
        retry_radii_mm.append(round(radius_mm, 4))

        # On attempt 0 when input already failed the gate (webbed/mitten blob),
        # try morphological opening + natural Voronoi carving first; if webbing persists,
        # auto-retry increments radius by +1.5 mm and engages full U-cleft lane carving.
        use_lane_carve = (attempt > 0) or bool(initial_gate["passed"])
        if attempt == 0 and not initial_gate["passed"]:
            open_r = max(1, int(round(0.5 * radius_mm * float(px_per_mm))))
            opened = morphological_open(protected_mask, open_r)
            candidate_in = opened if np.any(opened) else protected_mask
        else:
            candidate_in = protected_mask

        current_mask = carve_interdigital_u_clefts(
            candidate_in,
            cleft_mm=radius_mm,
            px_per_mm=px_per_mm,
            expected_digits=expected_digits,
            seed_skeleton=orig_skel,
            allow_mitten_lane_carve=use_lane_carve,
        )

        gate = evaluate_no_mitten_hand_gate(
            current_mask,
            expected_digits=expected_digits,
            min_cleft_mm=min_cleft_mm,
            px_per_mm=px_per_mm,
        )
        best_gate = gate
        attempt_history.append(
            {
                "attempt": attempt,
                "radius_mm": round(radius_mm, 4),
                "passed": gate["passed"],
                "digit_count": gate["digit_count"],
                "cleft_separation_mm": gate["cleft_separation_mm"],
                "reason": gate["reason"],
            }
        )

        if gate["passed"]:
            retry_count = attempt
            break

        retry_count = attempt + 1
        radius_mm += float(delta_r_mm)

    return {
        "hand_mask": current_mask,
        "passed": bool(best_gate["passed"]),
        "cleft_separation_mm": float(best_gate["cleft_separation_mm"]),
        "retry_count": int(min(retry_count, max_retries)),
        "retry_radii_mm": retry_radii_mm,
        "attempt_history": attempt_history,
        "detected_digits": int(best_gate["digit_count"]),
        "u_cleft_topology": bool(best_gate["u_cleft_topology"]),
        "thin_stroke_protected": thin_protected,
        "gate_report": best_gate,
    }


def _partition_semantic_limbs_numpy(fg_mask: np.ndarray) -> dict[str, np.ndarray]:
    """
    Deterministic pure-NumPy anatomical partitioning of a 2D foreground character silhouette
    into the 10 canonical semantic limb masks.
    """
    h, w = fg_mask.shape
    ys, xs = np.nonzero(fg_mask)
    if ys.size == 0:
        return {label: np.zeros((h, w), dtype=bool) for label in SEMANTIC_LIMB_LABELS}

    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    char_h = max(1.0, float(y_max - y_min + 1))
    char_w = max(1.0, float(x_max - x_min + 1))

    # Trunk center x estimated from torso band (0.28..0.52 of character height)
    yy_grid, xx_grid = np.mgrid[0:h, 0:w]
    torso_band_y = (yy_grid >= y_min + 0.28 * char_h) & (yy_grid <= y_min + 0.52 * char_h)
    torso_xs = xx_grid[fg_mask & torso_band_y]
    cx = float(np.median(torso_xs)) if torso_xs.size > 0 else float(xs.mean())

    trunk_half_w = max(2.0, 0.175 * char_w)
    head_y_end = y_min + 0.25 * char_h
    torso_y_end = y_min + 0.56 * char_h
    arm_y_end = y_min + 0.62 * char_h
    leg_y_end = y_min + 0.91 * char_h

    head = fg_mask & (yy_grid <= head_y_end)
    torso = (
        fg_mask
        & (yy_grid > head_y_end)
        & (yy_grid <= torso_y_end)
        & (np.abs(xx_grid - cx) <= trunk_half_w)
    )

    arm_band = (
        fg_mask
        & (yy_grid > head_y_end)
        & (yy_grid <= arm_y_end)
        & (np.abs(xx_grid - cx) > trunk_half_w)
    )
    arm_left_side = arm_band & (xx_grid > cx)
    arm_right_side = arm_band & (xx_grid <= cx)

    def _split_arm_and_hand(arm_side_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not np.any(arm_side_mask):
            return arm_side_mask, arm_side_mask
        ays, axs = np.nonzero(arm_side_mask)
        # Distal outer 30% along radial distance from shoulder anchor
        sx = cx + (trunk_half_w if float(axs.mean()) > cx else -trunk_half_w)
        sy = y_min + 0.28 * char_h
        dist = np.sqrt((axs - sx) ** 2 + (ays - sy) ** 2)
        thresh = float(np.percentile(dist, 68.0))
        hand_m = np.zeros((h, w), dtype=bool)
        arm_m = np.zeros((h, w), dtype=bool)
        is_hand = dist >= thresh
        hand_m[ays[is_hand], axs[is_hand]] = True
        arm_m[ays[~is_hand], axs[~is_hand]] = True
        return arm_m, hand_m

    arm_l, hand_l = _split_arm_and_hand(arm_left_side)
    arm_r, hand_r = _split_arm_and_hand(arm_right_side)

    leg_band = fg_mask & (yy_grid > torso_y_end) & (yy_grid <= leg_y_end)
    leg_l = leg_band & (xx_grid > cx)
    leg_r = leg_band & (xx_grid <= cx)

    foot_band = fg_mask & (yy_grid > leg_y_end)
    foot_l = foot_band & (xx_grid > cx)
    foot_r = foot_band & (xx_grid <= cx)

    return {
        "head": head,
        "torso": torso,
        "arm_l": arm_l,
        "arm_r": arm_r,
        "hand_l": hand_l,
        "hand_r": hand_r,
        "leg_l": leg_l,
        "leg_r": leg_r,
        "foot_l": foot_l,
        "foot_r": foot_r,
    }


def _summarize_mask(mask: np.ndarray) -> dict[str, Any]:
    area = int(np.count_nonzero(mask))
    if area == 0:
        return {"areaPx": 0, "bbox": [0, 0, 0, 0], "centroidPx": [0.0, 0.0], "present": False}
    ys, xs = np.nonzero(mask)
    return {
        "areaPx": area,
        "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        "centroidPx": [round(float(xs.mean()), 2), round(float(ys.mean()), 2)],
        "present": True,
    }


def segment_character_limbs(
    image: Any = None,
    zero_template: bool = True,
    min_cleft_mm: float = MIN_CLEFT_SEPARATION_MM,
    px_per_mm: float = DEFAULT_PX_PER_MM,
    expected_digits: int | None = None,
    tier: str = "hero_3d",
    use_sam2: bool = True,
    width: int = DEFAULT_CANVAS_SIZE[0],
    height: int = DEFAULT_CANVAS_SIZE[1],
    include_masks: bool = False,
) -> dict[str, Any]:
    """
    Segments a 2D character drawing into 10 semantic limb masks and runs the
    Zhang-Suen + U-cleft No-Mitten-Hand quality gate on `hand_l` and `hand_r`.
    """
    validate_zero_template_flag(zero_template)
    normalized_tier = _normalize_tier(tier)
    if float(min_cleft_mm) < MIN_CLEFT_SEPARATION_MM:
        raise ValueError(
            f"min_cleft_mm ({min_cleft_mm}) violates minimum >= {MIN_CLEFT_SEPARATION_MM} mm."
        )

    _, fg_mask = normalize_silhouette_input(image=image, width=width, height=height)
    # Pure-NumPy morphological partitioning (never report sam2-cuda unless real SAM-2 inference runs)
    _ = use_sam2
    backend = "numpy-morphological"

    # Partition foreground silhouette into 10 canonical semantic parts
    part_masks = _partition_semantic_limbs_numpy(fg_mask)

    hand_reports: dict[str, dict[str, Any]] = {}
    max_retry_count = 0
    achieved_clefts: list[float] = []
    all_hands_passed = True

    for hand_key in ("hand_l", "hand_r"):
        h_mask = part_masks[hand_key]
        if int(np.count_nonzero(h_mask)) < 4:
            hand_reports[hand_key] = {
                "present": False,
                "passed": True,
                "cleftSeparationMm": float(min_cleft_mm),
                "retryCount": 0,
                "retryRadiiMm": [],
                "detectedDigits": 0,
                "uCleftTopology": False,
            }
            continue

        res = separate_hand_clefts_with_retry(
            h_mask,
            min_cleft_mm=min_cleft_mm,
            delta_r_mm=RETRY_RADIUS_STEP_MM,
            max_retries=MAX_CLEFT_RETRY_ATTEMPTS,
            px_per_mm=px_per_mm,
            expected_digits=expected_digits,
        )
        part_masks[hand_key] = res["hand_mask"]
        max_retry_count = max(max_retry_count, res["retry_count"])
        achieved_clefts.append(res["cleft_separation_mm"])
        if not res["passed"]:
            all_hands_passed = False

        hand_reports[hand_key] = {
            "present": True,
            "passed": res["passed"],
            "cleftSeparationMm": res["cleft_separation_mm"],
            "retryCount": res["retry_count"],
            "retryRadiiMm": res["retry_radii_mm"],
            "detectedDigits": res["detected_digits"],
            "uCleftTopology": res["u_cleft_topology"],
            "thinStrokeProtected": res["thin_stroke_protected"],
            "reason": res["gate_report"]["reason"],
        }

    min_achieved_cleft = min(achieved_clefts) if achieved_clefts else float(min_cleft_mm)

    report: dict[str, Any] = {
        "zeroTemplate": True,
        "tier": normalized_tier,
        "backend": backend,
        "semanticLabels": list(SEMANTIC_LIMB_LABELS),
        "parts": {label: _summarize_mask(part_masks[label]) for label in SEMANTIC_LIMB_LABELS},
        "handReports": hand_reports,
        "minCleftSeparationMm": round(min_achieved_cleft, 4),
        "retryCount": max_retry_count,
        "noMittenGatePassed": all_hands_passed,
        "allHandsPassed": all_hands_passed,
        "uCleftTopology": all(
            hr.get("uCleftTopology", False)
            for hr in hand_reports.values()
            if hr.get("present", False)
        ),
    }

    if include_masks:
        report["masks"] = part_masks

    return report


class SAM2LimbSeparator:
    """
    Stage 2 Semantic Limb Separator & No-Mitten-Hand Cleft Gate Controller.
    """

    def __init__(self, use_gpu: bool = True) -> None:
        self.use_gpu = bool(use_gpu)
        # Pure-NumPy morphological partitioning (never report sam2-cuda unless real SAM-2 inference runs)
        self.has_sam2_cuda = False
        self.backend = "numpy-morphological"

    def segment_and_separate(
        self,
        image: Any = None,
        zero_template: bool = True,
        min_cleft_mm: float = MIN_CLEFT_SEPARATION_MM,
        px_per_mm: float = DEFAULT_PX_PER_MM,
        expected_digits: int | None = None,
        tier: str = "hero_3d",
        width: int = DEFAULT_CANVAS_SIZE[0],
        height: int = DEFAULT_CANVAS_SIZE[1],
        include_masks: bool = False,
    ) -> dict[str, Any]:
        return segment_character_limbs(
            image=image,
            zero_template=zero_template,
            min_cleft_mm=min_cleft_mm,
            px_per_mm=px_per_mm,
            expected_digits=expected_digits,
            tier=tier,
            use_sam2=self.use_gpu,
            width=width,
            height=height,
            include_masks=include_masks,
        )


def segment_and_separate_limbs(
    image: Any = None,
    zero_template: bool = True,
    min_cleft_mm: float = MIN_CLEFT_SEPARATION_MM,
    px_per_mm: float = DEFAULT_PX_PER_MM,
    expected_digits: int | None = None,
    tier: str = "hero_3d",
    width: int = DEFAULT_CANVAS_SIZE[0],
    height: int = DEFAULT_CANVAS_SIZE[1],
    include_masks: bool = False,
) -> dict[str, Any]:
    """Top-level procedural helper for semantic 10-part limb segmentation and hand cleft separation."""
    separator = SAM2LimbSeparator()
    return separator.segment_and_separate(
        image=image,
        zero_template=zero_template,
        min_cleft_mm=min_cleft_mm,
        px_per_mm=px_per_mm,
        expected_digits=expected_digits,
        tier=tier,
        width=width,
        height=height,
        include_masks=include_masks,
    )

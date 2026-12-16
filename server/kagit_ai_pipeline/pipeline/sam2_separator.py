"""
KÂĞIT Faz 3 / Holistic v3 — Stage 2: Topology-First SAM-2.1 Semantic Part Separator,
4-Stage Occlusion Solver, Garment-Continuity Veto, LaMa CPU Inpainting & >= 3.2 mm Cleft Gate.

Implements MASTER_BLUEPRINT.md §4.1 & BLUEPRINT_95_PLUS_ADDENDUM.md §3.1 while preserving
100% backward compatibility with all Faz 3 public functions, signatures, and unit tests:
  - 18+ label hierarchical ontology (`head`, `hair_back`, `hair_lock_k`, `hat_or_horns`,
    `collar_neckwear`, `torso_core`, `coat_tail_l/r`, `cape_back`, `sleeve_l/r`,
    `forearm_l/r`, `hand_l/r`, `leg_l/r`, `boot_l/r`, `held_prop_k`, `creature_limb_k`).
  - Never calls `binary_fill_holes` on `fg_mask` (except `route_b_hollow` enclosed chamber prompts).
  - Gradient-ridge + black-hat `is_ink_border(p)` (solid dark interiors stay False).
  - Zhang-Suen `max_iters >= max_D + 32` + junction clustering `<= min(10, max(3, 0.35*D))`.
  - 4-stage occlusion solver: hollow pseudo-shading pre-pass, directional contour closure
    (`<= 3.5 px`, `t_a . t_b < -0.82`) & X/T-junction pairing, shading-confidence gate `c_shade`,
    and lexicographic T/X-junction override (`|T_ij| >= 0.40`).
  - Arm-cuff lock, garment-continuity veto before `S_prop`, finger-protecting subtraction
    (`r_dil = 1 px` inside `M_hand`), `LaMa ONNX` strictly on `CPUExecutionProvider`
    (with OpenCV TELEA/NS & pure-NumPy fallbacks), and `>= 3.2 mm` pre-remesh cleft carving.
  - Optional `partPins` (`<= 32`) & `layerOrderPairs` from `RigGuidedAssistHintsV2`.
  - `handStyle` classification (`"articulated_5_digit"` vs `"mitten_stylized"`).
"""

from __future__ import annotations

import concurrent.futures
import gc
import heapq
import math
import os
from pathlib import Path
import time
from typing import Any, Literal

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

try:
    import cv2  # type: ignore

    cv2.setNumThreads(1)
    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False

try:
    import onnxruntime as ort  # type: ignore

    HAS_ONNXRUNTIME = True
except ImportError:
    ort = None
    HAS_ONNXRUNTIME = False

try:
    from skimage.morphology import skeletonize as _skimage_skeletonize  # type: ignore

    HAS_SKIMAGE = True
except ImportError:
    _skimage_skeletonize = None
    HAS_SKIMAGE = False

from .headless_blender_remesh import MIN_CLEFT_SEPARATION_MM, validate_zero_template_flag
from .turnaround_generator import (
    DEFAULT_CANVAS_SIZE,
    _compute_exact_edt,
    _normalize_tier,
    normalize_silhouette_input,
)

# Backward-compatible 10-part semantic tuple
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

# Canonical 18+ label hierarchical ontology (v3)
HIERARCHICAL_PART_LABELS: tuple[str, ...] = (
    "head",
    "hair_back",
    "hair_lock_0",
    "hat_or_horns",
    "collar_neckwear",
    "torso_core",
    "coat_tail_l",
    "coat_tail_r",
    "cape_back",
    "sleeve_l",
    "sleeve_r",
    "forearm_l",
    "forearm_r",
    "hand_l",
    "hand_r",
    "leg_l",
    "leg_r",
    "boot_l",
    "boot_r",
)

# Higher value = closer to viewer (front-most)
ANATOMICAL_LAYER_PRIORITY: dict[str, float] = {
    "held_prop": 1.00,
    "hand": 0.90,
    "forearm": 0.82,
    "sleeve": 0.74,
    "hat_or_horns": 0.68,
    "collar_neckwear": 0.62,
    "hair_lock": 0.56,
    "head": 0.52,
    "torso_core": 0.44,
    "coat_tail": 0.36,
    "leg": 0.28,
    "boot": 0.22,
    "creature_limb": 0.20,
    "hair_back": 0.12,
    "cape_back": 0.05,
}

RETRY_RADIUS_STEP_MM: float = 1.5
MAX_CLEFT_RETRY_ATTEMPTS: int = 4
THIN_STROKE_THRESHOLD_PX: float = 4.0
SKELETAL_DILATION_RADIUS_PX: int = 4
DEFAULT_PX_PER_MM: float = 0.59
PRE_REMESH_MIN_CLEFT_MM: float = 3.2
MAX_PART_PINS: int = 32
HandStyle = Literal["articulated_5_digit", "mitten_stylized"]


def _part_priority(label: str) -> float:
    low = label.lower()
    if low.startswith("held_prop"):
        return ANATOMICAL_LAYER_PRIORITY["held_prop"]
    if low.startswith("hand"):
        return ANATOMICAL_LAYER_PRIORITY["hand"]
    if low.startswith("forearm"):
        return ANATOMICAL_LAYER_PRIORITY["forearm"]
    if low.startswith("sleeve") or low.startswith("arm_"):
        return ANATOMICAL_LAYER_PRIORITY["sleeve"]
    if low.startswith("hat"):
        return ANATOMICAL_LAYER_PRIORITY["hat_or_horns"]
    if low.startswith("collar"):
        return ANATOMICAL_LAYER_PRIORITY["collar_neckwear"]
    if low.startswith("hair_lock"):
        return ANATOMICAL_LAYER_PRIORITY["hair_lock"]
    if low == "head":
        return ANATOMICAL_LAYER_PRIORITY["head"]
    if low in ("torso_core", "torso"):
        return ANATOMICAL_LAYER_PRIORITY["torso_core"]
    if low.startswith("coat_tail"):
        return ANATOMICAL_LAYER_PRIORITY["coat_tail"]
    if low.startswith("leg_"):
        return ANATOMICAL_LAYER_PRIORITY["leg"]
    if low.startswith("boot") or low.startswith("foot_"):
        return ANATOMICAL_LAYER_PRIORITY["boot"]
    if low.startswith("creature_limb"):
        return ANATOMICAL_LAYER_PRIORITY["creature_limb"]
    if low == "hair_back":
        return ANATOMICAL_LAYER_PRIORITY["hair_back"]
    if low == "cape_back":
        return ANATOMICAL_LAYER_PRIORITY["cape_back"]
    return 0.40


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


def zhang_suen_skeletonize(mask: Any, max_iters: int | None = None) -> np.ndarray:
    """
    Vectorized Zhang-Suen 2-subiteration medial axis thinning using 8 shifted NumPy slice views.
    Default `max_iters` scales as `max(128, ceil(max_D) + 32)` to avoid un-thinned slab cores.
    """
    fg = _to_bool_mask_2d(mask)
    if not np.any(fg):
        return fg.copy()

    if max_iters is None:
        edt = _compute_exact_edt(np.pad(fg, 1, mode="constant", constant_values=False))[1:-1, 1:-1]
        max_d = float(edt.max()) if edt.size > 0 else 0.0
        iters = max(128, int(math.ceil(max_d)) + 32)
    else:
        iters = max(1, int(max_iters))

    h, w = fg.shape
    img = np.zeros((h + 2, w + 2), dtype=np.uint8)
    img[1:-1, 1:-1] = fg.astype(np.uint8)

    for _ in range(iters):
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

    m_e = fg[:, :-1] & fg[:, 1:]
    if np.any(m_e):
        edge_u_parts.append(idx_grid[:, :-1][m_e])
        edge_v_parts.append(idx_grid[:, 1:][m_e])
    m_s = fg[:-1, :] & fg[1:, :]
    if np.any(m_s):
        edge_u_parts.append(idx_grid[:-1, :][m_s])
        edge_v_parts.append(idx_grid[1:, :][m_s])
    m_se = fg[:-1, :-1] & fg[1:, 1:]
    if np.any(m_se):
        edge_u_parts.append(idx_grid[:-1, :-1][m_se])
        edge_v_parts.append(idx_grid[1:, 1:][m_se])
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


def _connected_components_4(mask: np.ndarray) -> tuple[np.ndarray, int]:
    fg = _to_bool_mask_2d(mask)
    h, w = fg.shape
    if not np.any(fg):
        return np.zeros((h, w), dtype=np.int32), 0
    if HAS_SCIPY and scipy is not None:
        labels, count = scipy.ndimage.label(
            fg, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
        )
        return labels.astype(np.int32), int(count)
    if HAS_CV2 and cv2 is not None:
        count, labels = cv2.connectedComponents(fg.astype(np.uint8), connectivity=4)
        return labels.astype(np.int32), int(count - 1)
    # Pure-NumPy 4-CC union-find
    ys, xs = np.nonzero(fg)
    n = ys.size
    idx_grid = np.full((h, w), -1, dtype=np.int32)
    idx_grid[ys, xs] = np.arange(n, dtype=np.int32)
    u_parts, v_parts = [], []
    me = fg[:, :-1] & fg[:, 1:]
    if np.any(me):
        u_parts.append(idx_grid[:, :-1][me])
        v_parts.append(idx_grid[:, 1:][me])
    ms = fg[:-1, :] & fg[1:, :]
    if np.any(ms):
        u_parts.append(idx_grid[:-1, :][ms])
        v_parts.append(idx_grid[1:, :][ms])
    parent = np.arange(n, dtype=np.int32)
    if u_parts:
        eu = np.concatenate(u_parts)
        ev = np.concatenate(v_parts)
        for _ in range(64):
            pu, pv = parent[eu], parent[ev]
            diff = pu != pv
            if not np.any(diff):
                break
            hi = np.maximum(pu[diff], pv[diff])
            lo = np.minimum(pu[diff], pv[diff])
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


# ============================================================================
# V3 TOPOLOGY, INK BORDER, OCCLUSION SOLVER & INPAINTING PRIMITIVES
# ============================================================================


def _rgb_to_cie_lab(rgb: np.ndarray) -> np.ndarray:
    """Converts uint8 RGB (HxWx3) to true CIE L*a*b* float32 (L* in [0, 100])."""
    if HAS_CV2 and cv2 is not None:
        lab_cv = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_cv[..., 0] *= 100.0 / 255.0
        lab_cv[..., 1] -= 128.0
        lab_cv[..., 2] -= 128.0
        return lab_cv
    s = rgb.astype(np.float32) / 255.0
    lin = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    return np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=-1).astype(np.float32)


def _morph_close_5x5_f32(arr: np.ndarray) -> np.ndarray:
    if HAS_CV2 and cv2 is not None:
        return cv2.morphologyEx(arr.astype(np.float32), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if HAS_SCIPY and scipy is not None:
        return scipy.ndimage.grey_closing(arr.astype(np.float32), size=(5, 5))
    h, w = arr.shape
    pad = np.pad(arr, 2, mode="edge")
    dil = np.full((h, w), -1e9, dtype=np.float32)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            dil = np.maximum(dil, pad[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w])
    pad2 = np.pad(dil, 2, mode="edge")
    ero = np.full((h, w), 1e9, dtype=np.float32)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            ero = np.minimum(ero, pad2[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w])
    return ero


def compute_ink_border_mask(
    rgba: np.ndarray,
    fg_mask: np.ndarray,
    tau_dark: float = 35.0,
) -> np.ndarray:
    """
    Gradient-ridge + black-hat `is_ink_border(p)` detector (S3-1 fix).
    Solid dark coat/leg/cane interiors have `top_hat_black ~ 0` and `grad ~ 0`,
    so `is_ink_border == False` inside solid dark fills while crisp stroke borders stay True.
    """
    fg = _to_bool_mask_2d(fg_mask)
    if not np.any(fg):
        return np.zeros_like(fg, dtype=bool)
    rgb = rgba[:, :, :3] if rgba.ndim == 3 and rgba.shape[2] >= 3 else np.repeat(fg[:, :, None].astype(np.uint8) * 255, 3, axis=2)
    lab = _rgb_to_cie_lab(rgb)
    l_star = lab[:, :, 0]

    # Gradient norm in CIE Lab
    gx = np.zeros_like(lab)
    gy = np.zeros_like(lab)
    gx[:, 1:-1, :] = 0.5 * (lab[:, 2:, :] - lab[:, :-2, :])
    gy[1:-1, :, :] = 0.5 * (lab[2:, :, :] - lab[:-2, :, :])
    grad_mag = np.sqrt(np.sum(gx * gx + gy * gy, axis=-1))

    fg_grads = grad_mag[fg]
    tau_grad = max(28.0, float(np.percentile(fg_grads, 88))) if fg_grads.size > 0 else 28.0

    top_hat_black = _morph_close_5x5_f32(l_star) - l_star
    edt = _compute_exact_edt(np.pad(fg, 1, mode="constant", constant_values=False))[1:-1, 1:-1]

    return fg & (
        (grad_mag > tau_grad)
        | ((l_star < float(tau_dark)) & (top_hat_black > 18.0) & (edt <= 4.0))
    )


def cluster_skeleton_junctions(skel: np.ndarray, edt: np.ndarray) -> list[dict[str, Any]]:
    """
    Clusters raw degree>=3 skeleton junctions with stroke-bounded radius
    `eps_J(p) = min(10.0, max(3.0, 0.35 * D(p)))` (S3-2 fix).
    """
    if not np.any(skel):
        return []
    u = skel.astype(np.uint8)
    p = np.pad(u, 1, mode="constant", constant_values=0)
    deg = (
        p[:-2, :-2]
        + p[:-2, 1:-1]
        + p[:-2, 2:]
        + p[1:-1, :-2]
        + p[1:-1, 2:]
        + p[2:, :-2]
        + p[2:, 1:-1]
        + p[2:, 2:]
    )
    j_ys, j_xs = np.nonzero(skel & (deg >= 3))
    n = j_ys.size
    if n == 0:
        return []

    parent = list(range(n))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        yi, xi = int(j_ys[i]), int(j_xs[i])
        di = float(edt[yi, xi])
        eps_i = min(10.0, max(3.0, 0.35 * di))
        for j in range(i + 1, n):
            yj, xj = int(j_ys[j]), int(j_xs[j])
            dist = math.hypot(xi - xj, yi - yj)
            eps_j = min(10.0, max(3.0, 0.35 * float(edt[yj, xj])))
            if dist <= min(eps_i, eps_j):
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(i)

    clusters: list[dict[str, Any]] = []
    for members in groups.values():
        ws = [max(1.0, float(edt[j_ys[idx], j_xs[idx]]) ** 2) for idx in members]
        w_sum = sum(ws)
        cx = sum(float(j_xs[idx]) * w for idx, w in zip(members, ws)) / w_sum
        cy = sum(float(j_ys[idx]) * w for idx, w in zip(members, ws)) / w_sum
        r_med = float(np.median([float(edt[j_ys[idx], j_xs[idx]]) for idx in members]))
        clusters.append(
            {
                "centroidPx": [round(cx, 2), round(cy, 2)],
                "radiusPx": round(r_med, 2),
                "epsPx": round(min(10.0, max(3.0, 0.35 * r_med)), 2),
                "pixelCount": len(members),
            }
        )
    return clusters


def fill_hollow_chambers_selective(
    fg_mask: np.ndarray,
    route: str | None = None,
    is_hollow_cartoon: bool = False,
) -> np.ndarray:
    """
    Fills enclosed coloring-book chambers ONLY for `route_b_hollow` (`is_hollow_cartoon=True`).
    NEVER calls `binary_fill_holes` blindly on `fg_mask` (S3-2 fix protecting negative-space
    arm-torso holes on filled characters like Baron).
    """
    fg = _to_bool_mask_2d(fg_mask)
    if not (is_hollow_cartoon or route == "route_b_hollow") or not np.any(fg):
        return fg.copy()

    h, w = fg.shape
    pad = 2
    padded = np.pad(fg, pad, mode="constant", constant_values=False)
    bg_labels, num_bg = _connected_components_4(~padded)
    ext_label = int(bg_labels[0, 0])
    if num_bg <= 1:
        return fg.copy()

    ys, xs = np.nonzero(fg)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    char_cx = 0.5 * (x_min + x_max)
    char_w = max(1.0, float(x_max - x_min + 1))
    char_h = max(1.0, float(y_max - y_min + 1))

    filled = fg.copy()
    for cid in range(1, num_bg + 1):
        if cid == ext_label:
            continue
        hole = (bg_labels == cid)[pad:-pad, pad:-pad]
        area = int(np.count_nonzero(hole))
        if area < 9:
            continue
        hys, hxs = np.nonzero(hole)
        cy = float(hys.mean())
        cx = float(hxs.mean())
        # Heuristic protection against filling narrow negative-space arm-torso gaps:
        # enclosed chambers near axial core or head/limb interiors are filled.
        rel_y = (cy - y_min) / char_h
        rel_x_dist = abs(cx - char_cx) / char_w
        if rel_y < 0.88 and (rel_x_dist <= 0.34 or area >= 0.015 * char_w * char_h):
            filled |= hole
    return filled


def compute_hollow_pseudo_shading(fg_mask: np.ndarray) -> np.ndarray:
    """
    Stage 1 of 4-stage occlusion solver: EDT pseudo-shading buffer
    `L_aux(p) = 175 + 45 * clamp(D_EDT / max(r_local, 6), 0, 1)`.
    """
    fg = _to_bool_mask_2d(fg_mask)
    if not np.any(fg):
        return np.zeros(fg.shape, dtype=np.float32)
    edt = _compute_exact_edt(np.pad(fg, 1, mode="constant", constant_values=False))[1:-1, 1:-1]
    r_local = max(6.0, float(np.percentile(edt[fg], 75)))
    l_aux = np.where(fg, 175.0 + 45.0 * np.clip(edt / r_local, 0.0, 1.0), 0.0)
    return l_aux.astype(np.float32)


def close_directional_contours(
    ink_mask: np.ndarray,
    max_gap_px: float = 3.5,
    cos_thresh: float = -0.82,
) -> np.ndarray:
    """
    Stage 2a of 4-stage occlusion solver: Bridges collinear stroke gaps (`<= 3.5 px`)
    where opposing outward tip tangents satisfy `dot(t_a, t_b) < -0.82`.
    """
    mask = _to_bool_mask_2d(ink_mask)
    if not np.any(mask):
        return mask.copy()
    skel = zhang_suen_skeletonize(mask)
    u = skel.astype(np.uint8)
    p = np.pad(u, 1, mode="constant", constant_values=0)
    deg = (
        p[:-2, :-2]
        + p[:-2, 1:-1]
        + p[:-2, 2:]
        + p[1:-1, :-2]
        + p[1:-1, 2:]
        + p[2:, :-2]
        + p[2:, 1:-1]
        + p[2:, 2:]
    )
    ep_ys, ep_xs = np.nonzero(skel & (deg == 1))
    if ep_ys.size < 2:
        return mask.copy()

    h, w = mask.shape
    out = mask.copy()

    def _outward_tangent(y0: int, x0: int) -> tuple[float, float] | None:
        # Walk up to 4 steps inward along skeleton to estimate tip tangent
        cy, cx = y0, x0
        visited = {(cy, cx)}
        for _ in range(4):
            found = None
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and skel[ny, nx] and (ny, nx) not in visited:
                        found = (ny, nx)
                        break
                if found is not None:
                    break
            if found is None:
                break
            visited.add(found)
            cy, cx = found
        vx = float(x0 - cx)
        vy = float(y0 - cy)
        norm = math.hypot(vx, vy)
        if norm < 1e-5:
            return None
        return (vx / norm, vy / norm)

    endpoints: list[tuple[int, int, tuple[float, float]]] = []
    for ey, ex in zip(ep_ys.tolist(), ep_xs.tolist()):
        t = _outward_tangent(ey, ex)
        if t is not None:
            endpoints.append((ey, ex, t))

    n_ep = len(endpoints)
    for i in range(n_ep):
        y1, x1, (tx1, ty1) = endpoints[i]
        for j in range(i + 1, n_ep):
            y2, x2, (tx2, ty2) = endpoints[j]
            dist = math.hypot(x2 - x1, y2 - y1)
            if dist <= 0.5 or dist > float(max_gap_px):
                continue
            if (tx1 * tx2 + ty1 * ty2) < float(cos_thresh):
                # Also verify gap direction aligns with t1
                gx, gy = (x2 - x1) / dist, (y2 - y1) / dist
                if (gx * tx1 + gy * ty1) > 0.65:
                    steps = max(2, int(math.ceil(dist * 2.0)))
                    for s in range(steps + 1):
                        u_t = s / steps
                        bx = int(round(x1 + u_t * (x2 - x1)))
                        by = int(round(y1 + u_t * (y2 - y1)))
                        if 0 <= by < h and 0 <= bx < w:
                            out[by, bx] = True
    return out


def compute_shading_confidence(lab_img: np.ndarray, part_masks: dict[str, np.ndarray]) -> float:
    """
    Stage 3 of 4-stage occlusion solver:
    `c_shade = clamp((median_{R_i}(IQR(L*)) - 2.0) / 12.0, 0.0, 1.0)`.
    Returns `0.0` on flat cel fills / coats so flat Depth Anything V2 noise cannot invert T-junctions.
    """
    iqrs: list[float] = []
    l_star = lab_img[:, :, 0]
    for mask in part_masks.values():
        if int(np.count_nonzero(mask)) < 12:
            continue
        vals = l_star[mask]
        iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        iqrs.append(iqr)
    if not iqrs:
        return 0.0
    med_iqr = float(np.median(iqrs))
    return float(np.clip((med_iqr - 2.0) / 12.0, 0.0, 1.0))


def detect_tx_junction_votes(
    part_masks: dict[str, np.ndarray],
    ink_border: np.ndarray,
    lab_img: np.ndarray,
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], int]]:
    """
    Stage 2b of 4-stage occlusion solver:
    Evaluates T-junction stem-vs-crossbar occlusion and X-junction ink continuity across
    adjacent part boundaries, returning signed `T_bar_{i>j} in [-1, 1]` and vote counts.
    """
    labels = [k for k, m in part_masks.items() if np.any(m)]
    t_votes: dict[tuple[str, str], float] = {}
    vote_counts: dict[tuple[str, str], int] = {}
    if len(labels) < 2:
        return t_votes, vote_counts

    closed_ink = close_directional_contours(ink_border, max_gap_px=3.5, cos_thresh=-0.82)
    h, w = closed_ink.shape

    for idx_a in range(len(labels)):
        la = labels[idx_a]
        ma = part_masks[la]
        dil_a = morphological_dilate(ma, 2)
        for idx_b in range(idx_a + 1, len(labels)):
            lb = labels[idx_b]
            mb = part_masks[lb]
            seam = dil_a & morphological_dilate(mb, 2)
            seam_px = int(np.count_nonzero(seam))
            if seam_px < 2:
                continue

            # Measure boundary straightness / continuous ink along each side of seam:
            # T-junction crossbar has uninterrupted ink + smooth tangent through the seam;
            # occluded stem terminates abruptly on the crossbar.
            ink_seam = seam & closed_ink
            a_edge = ma & morphological_dilate(mb, 1)
            b_edge = mb & morphological_dilate(ma, 1)

            # Check ink continuity extending beyond the seam on A vs B
            a_ink_support = int(np.count_nonzero(morphological_dilate(a_edge, 2) & closed_ink & (~mb)))
            b_ink_support = int(np.count_nonzero(morphological_dilate(b_edge, 2) & closed_ink & (~ma)))

            # Check whether A's pixels wrap around B or vice-versa (concavity / occlusion wrap)
            ays, axs = np.nonzero(a_edge)
            bys, bxs = np.nonzero(b_edge)
            a_span = float(max(ays.max() - ays.min(), axs.max() - axs.min())) if ays.size else 0.0
            b_span = float(max(bys.max() - bys.min(), bxs.max() - bxs.min())) if bys.size else 0.0

            # Signed vote in [-1, 1]: positive => `la` occludes `lb`
            raw_score = 0.0
            n_obs = 0
            if a_ink_support + b_ink_support > 0:
                ink_bias = float(a_ink_support - b_ink_support) / float(a_ink_support + b_ink_support + 2)
                raw_score += 0.65 * ink_bias
                n_obs += 1
            if abs(a_span - b_span) >= 2.0:
                span_bias = float(a_span - b_span) / float(a_span + b_span + 1.0)
                raw_score += 0.35 * span_bias
                n_obs += 1
            if np.any(ink_seam):
                # Lab variance along seam favors uniform occluder continuity
                l_a = float(np.std(lab_img[ma, 0]))
                l_b = float(np.std(lab_img[mb, 0]))
                if abs(l_a - l_b) > 2.0:
                    raw_score += 0.25 * math.copysign(1.0, l_b - l_a)
                    n_obs += 1

            t_bar = float(np.clip(raw_score, -1.0, 1.0))
            t_votes[(la, lb)] = t_bar
            t_votes[(lb, la)] = -t_bar
            vote_counts[(la, lb)] = max(1, n_obs)
            vote_counts[(lb, la)] = max(1, n_obs)

    return t_votes, vote_counts


def solve_occlusion_order(
    part_masks: dict[str, np.ndarray],
    rgba: np.ndarray,
    fg_mask: np.ndarray,
    route: str = "route_b_cartoon",
    mono_depths: dict[str, float] | None = None,
    layer_order_pairs: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """
    Executes the 4-stage occlusion solver (`BLUEPRINT_95_PLUS_ADDENDUM.md §3.1`):
      1. Hollow pseudo-shading pre-pass (`route_b_hollow` / `route_a_stick_line`).
      2. Directional contour closure (`<= 3.5 px`) & T/X-junction pairing (`T_bar`).
      3. Shading-confidence gate `c_shade`.
      4. Lexicographic T/X-junction override (`|T_bar| >= 0.40`) + weighted fallback
         `delta_z = 0.85*T_bar + (0.55*c_shade)*dD_mono + 0.25*dW_stroke + 0.45*(1-0.5*c_shade)*dP_anat`.
    """
    rgb = rgba[:, :, :3] if rgba.ndim == 3 and rgba.shape[2] >= 3 else np.repeat(fg_mask[:, :, None].astype(np.uint8) * 255, 3, axis=2)
    lab_img = _rgb_to_cie_lab(rgb)

    # Stage 1: Hollow pseudo-shading pre-pass
    l_aux = None
    if route in ("route_b_hollow", "route_a_stick_line"):
        l_aux = compute_hollow_pseudo_shading(fg_mask)

    ink_border = compute_ink_border_mask(rgba, fg_mask)
    t_votes, vote_counts = detect_tx_junction_votes(part_masks, ink_border, lab_img)
    c_shade = compute_shading_confidence(lab_img, part_masks)

    present_labels = [k for k, m in part_masks.items() if np.any(m)]
    edt = _compute_exact_edt(np.pad(fg_mask, 1, mode="constant", constant_values=False))[1:-1, 1:-1]

    # Mean stroke / thickness per part
    part_w: dict[str, float] = {}
    for k in present_labels:
        vals = edt[part_masks[k]]
        part_w[k] = float(np.median(vals)) if vals.size > 0 else 1.0

    # Explicit guided overrides from RigGuidedAssistHintsV2
    explicit_pairs: dict[tuple[str, str], float] = {}
    if layer_order_pairs:
        for pair in layer_order_pairs:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                front_p, back_p = str(pair[0]), str(pair[1])
                explicit_pairs[(front_p, back_p)] = 1.0
                explicit_pairs[(back_p, front_p)] = -1.0

    scores: dict[str, float] = {k: _part_priority(k) for k in present_labels}
    pairwise_decisions: list[dict[str, Any]] = []

    for i_idx in range(len(present_labels)):
        la = present_labels[i_idx]
        for j_idx in range(i_idx + 1, len(present_labels)):
            lb = present_labels[j_idx]
            if (la, lb) in explicit_pairs:
                dz = explicit_pairs[(la, lb)]
                mode = "guided_layer_order_override"
                t_bar = dz
            else:
                t_bar = t_votes.get((la, lb), 0.0)
                if abs(t_bar) >= 0.40:
                    # Lexicographic T/X-junction override (`S2-4` fix)
                    dz = math.copysign(1.0, t_bar)
                    mode = "lexicographic_tx_override"
                else:
                    d_mono_a = float(mono_depths.get(la, 0.5)) if mono_depths else 0.5
                    d_mono_b = float(mono_depths.get(lb, 0.5)) if mono_depths else 0.5
                    d_d_mono = d_mono_a - d_mono_b
                    d_w = float(np.clip((part_w[lb] - part_w[la]) / max(1.0, part_w[la] + part_w[lb]), -1.0, 1.0))
                    d_p_anat = _part_priority(la) - _part_priority(lb)
                    dz = (
                        0.85 * t_bar
                        + (0.55 * c_shade) * d_d_mono
                        + 0.25 * d_w
                        + 0.45 * (1.0 - 0.5 * c_shade) * d_p_anat
                    )
                    mode = "weighted_solver"

            winner = la if dz >= 0.0 else lb
            loser = lb if dz >= 0.0 else la
            scores[winner] += 0.05
            pairwise_decisions.append(
                {
                    "front": winner,
                    "back": loser,
                    "deltaZ": round(float(dz), 4),
                    "tBar": round(float(t_bar), 4),
                    "votes": vote_counts.get((la, lb), 0),
                    "mode": mode,
                }
            )

    order = sorted(present_labels, key=lambda k: scores[k], reverse=True)
    return {
        "order": order,
        "cShade": round(c_shade, 4),
        "hollowPseudoShadingUsed": l_aux is not None,
        "pairwiseDecisions": pairwise_decisions,
    }


def check_garment_continuity_veto(
    candidate_mask: np.ndarray,
    torso_or_parent_mask: np.ndarray,
    lab_img: np.ndarray,
    char_width_px: float,
) -> dict[str, Any]:
    """
    Garment-Hem / Coat-Continuity Veto (`S3-3` fix):
    Before scoring `S_prop`, vetoes `prop_eligible = False` if chain C shares >= 35%
    of its attachment-junction Lab color (`DeltaE < 12.0`) AND either continues the
    torso contour (`|cos(theta_tangent)| > 0.85`) OR has base width > `0.14 * W_char`.
    """
    cand = _to_bool_mask_2d(candidate_mask)
    parent = _to_bool_mask_2d(torso_or_parent_mask)
    if not np.any(cand) or not np.any(parent):
        return {"vetoed": False, "prop_eligible": True, "lab_match_frac": 0.0, "base_width_ratio": 0.0}

    junction = morphological_dilate(parent, 3) & cand
    parent_junc = morphological_dilate(cand, 3) & parent
    if not np.any(junction) or not np.any(parent_junc):
        return {"vetoed": False, "prop_eligible": True, "lab_match_frac": 0.0, "base_width_ratio": 0.0}

    parent_lab_med = np.median(lab_img[parent_junc], axis=0)
    cand_junc_lab = lab_img[junction]
    delta_e = np.sqrt(np.sum((cand_junc_lab - parent_lab_med[None, :]) ** 2, axis=-1))
    lab_match_frac = float(np.mean(delta_e < 12.0))

    jys, jxs = np.nonzero(junction)
    base_width = float(jxs.max() - jxs.min() + 1)
    base_width_ratio = base_width / max(1.0, float(char_width_px))

    # Tangent alignment along vertical/contour continuation
    cys, cxs = np.nonzero(cand)
    pys, pxs = np.nonzero(parent)
    if cys.size >= 4 and pys.size >= 4:
        c_vec = np.array([float(cxs.mean() - jxs.mean()), float(cys.mean() - jys.mean())], dtype=np.float64)
        p_vec = np.array([float(jxs.mean() - pxs.mean()), float(jys.mean() - pys.mean())], dtype=np.float64)
        cn = np.linalg.norm(c_vec)
        pn = np.linalg.norm(p_vec)
        cos_theta = float(np.dot(c_vec, p_vec) / max(1e-6, cn * pn))
    else:
        cos_theta = 0.0

    vetoed = bool(lab_match_frac >= 0.35 and (abs(cos_theta) > 0.85 or base_width_ratio > 0.14))
    return {
        "vetoed": vetoed,
        "prop_eligible": not vetoed,
        "lab_match_frac": round(lab_match_frac, 4),
        "cos_theta": round(cos_theta, 4),
        "base_width_ratio": round(base_width_ratio, 4),
    }


def score_prop_candidate(
    has_junction: bool,
    straightness_rho: float,
    is_unpaired: bool,
    width_uniformity: float,
    touches_ground_or_tip: bool,
    prop_eligible: bool = True,
) -> float:
    """
    Prop Discriminator `S_prop` (`>= 0.65` on `prop_eligible` chains):
    `S_prop(C) = 0.30*I_junction + 0.25*rho_str + 0.20*I_unpaired + 0.15*Phi_uniform + 0.10*I_ground_or_tip`.
    """
    if not prop_eligible:
        return 0.0
    score = (
        0.30 * (1.0 if has_junction else 0.0)
        + 0.25 * float(np.clip(straightness_rho, 0.0, 1.0))
        + 0.20 * (1.0 if is_unpaired else 0.0)
        + 0.15 * float(np.clip(width_uniformity, 0.0, 1.0))
        + 0.10 * (1.0 if touches_ground_or_tip else 0.0)
    )
    return round(float(score), 4)


def subtract_prop_protecting_fingers(
    char_mask: np.ndarray,
    prop_mask: np.ndarray,
    hand_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Finger-protecting prop subtraction (`S3-3` fix):
    Inside `M_hand`, clamps prop dilation radius to `r_dil = 1 px` (preserving finger outlines).
    Outside `M_hand`, uses `r_dil = clamp(ceil(0.12 * r_prop_med + 1.5), 2, 5) px`.
    Returns `(cleaned_char_mask, inpaint_mask)`.
    """
    char_m = _to_bool_mask_2d(char_mask)
    prop_m = _to_bool_mask_2d(prop_mask)
    hand_m = _to_bool_mask_2d(hand_mask)
    if not np.any(prop_m):
        return char_m.copy(), np.zeros_like(char_m, dtype=bool)

    edt_p = _compute_exact_edt(np.pad(prop_m, 1, mode="constant", constant_values=False))[1:-1, 1:-1]
    r_prop_med = float(np.median(edt_p[prop_m]))
    r_out = int(np.clip(math.ceil(0.12 * r_prop_med + 1.5), 2, 5))

    dil_hand = morphological_dilate(prop_m, 1) & hand_m
    dil_body = morphological_dilate(prop_m, r_out) & (~hand_m)
    inpaint_zone = (dil_hand | dil_body) & char_m
    cleaned = char_m & (~prop_m)
    return cleaned, inpaint_zone


def _find_lama_onnx_path() -> Path | None:
    explicit = os.getenv("KAGIT_LAMA_ONNX_PATH", "").strip()
    if explicit:
        p = Path(explicit)
        if p.is_file() and p.stat().st_size > 0:
            return p
    weights_root = Path(os.getenv("KAGIT_MODEL_WEIGHTS_DIR", "/weights"))
    for name in ("lama_fp32.onnx", "lama.onnx", "big-lama.onnx"):
        cand = weights_root / name
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
        cand2 = weights_root / "lama" / name
        if cand2.is_file() and cand2.stat().st_size > 0:
            return cand2
    return None


def inpaint_behind_prop(
    rgba: np.ndarray,
    inpaint_mask: np.ndarray,
    cross_width_px: float | None = None,
) -> dict[str, Any]:
    """
    Behind-prop inpainting (`S3-3`, `SPEC §1` commercial-safe):
      - Uses `LaMa ONNX` strictly on `CPUExecutionProvider` (`0 MB` VRAM) when ONNX model
        exists and `(|M_inpaint| > 1200 or w_cross > 24 px)`.
      - Uses OpenCV `INPAINT_TELEA` (`w_cross <= 18 px`) or `INPAINT_NS` (`w_cross <= 24 px`).
      - Falls back to pure-NumPy EDT nearest-valid-pixel inpainting when `cv2` is absent.
    """
    mask = _to_bool_mask_2d(inpaint_mask)
    if not np.any(mask):
        return {"rgba": rgba.copy(), "backend": "noop", "inpaintedPx": 0}

    area = int(np.count_nonzero(mask))
    if cross_width_px is None:
        edt_m = _compute_exact_edt(np.pad(mask, 1, mode="constant", constant_values=False))[1:-1, 1:-1]
        w_cross = float(2.0 * np.max(edt_m)) if np.any(mask) else 0.0
    else:
        w_cross = float(cross_width_px)

    rgb = rgba[:, :, :3].copy()
    lama_path = _find_lama_onnx_path()

    allow_cpu_fallback = os.getenv("KAGIT_ALLOW_CPU_FALLBACK", "1").strip() != "0"
    if (
        (area > 1200 or w_cross > 24.0)
        and not allow_cpu_fallback
        and os.getenv("MODAL_IS_REMOTE", "0") == "1"
        and (not HAS_ONNXRUNTIME or ort is None or lama_path is None)
    ):
        raise RuntimeError("LaMa ONNX required for large prop inpaint (KAGIT_ALLOW_CPU_FALLBACK=0), but ONNX/weights missing.")

    if (
        HAS_ONNXRUNTIME
        and ort is not None
        and lama_path is not None
        and (area > 1200 or w_cross > 24.0)
    ):
        try:
            sess = ort.InferenceSession(str(lama_path), providers=["CPUExecutionProvider"])
            h, w = rgb.shape[:2]
            in0_shape = sess.get_inputs()[0].shape
            exp_h = int(in0_shape[2]) if len(in0_shape) >= 4 and isinstance(in0_shape[2], int) and in0_shape[2] > 0 else None
            exp_w = int(in0_shape[3]) if len(in0_shape) >= 4 and isinstance(in0_shape[3], int) and in0_shape[3] > 0 else None
            if exp_h is not None and exp_w is not None and (h != exp_h or w != exp_w) and HAS_PIL and Image is not None:
                rgb_res = np.asarray(
                    Image.fromarray(rgb, mode="RGB").resize((exp_w, exp_h), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                ) / 255.0
                msk_res = (
                    np.asarray(
                        Image.fromarray((mask.astype(np.uint8) * 255), mode="L").resize((exp_w, exp_h), Image.Resampling.NEAREST),
                        dtype=np.float32,
                    )
                    > 127.5
                ).astype(np.float32)
                img_in = np.transpose(rgb_res, (2, 0, 1))[None, ...]
                msk_in = msk_res[None, None, ...]
                in_names = [inp.name for inp in sess.get_inputs()]
                feeds = {in_names[0]: img_in}
                if len(in_names) > 1:
                    feeds[in_names[1]] = msk_in
                out = sess.run(None, feeds)[0]
                out_scale = 1.0 if float(np.max(out)) > 2.0 else 255.0
                out_small = np.clip(np.transpose(out[0], (1, 2, 0)) * out_scale, 0, 255).astype(np.uint8)
                out_rgb = np.asarray(
                    Image.fromarray(out_small, mode="RGB").resize((w, h), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
            else:
                # Pad to multiple of 8 for dynamic-shape LaMa ONNX
                pad_h = (8 - (h % 8)) % 8
                pad_w = (8 - (w % 8)) % 8
                rgb_p = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect").astype(np.float32) / 255.0
                msk_p = np.pad(mask.astype(np.float32), ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
                img_in = np.transpose(rgb_p, (2, 0, 1))[None, ...]
                msk_in = msk_p[None, None, ...]
                in_names = [inp.name for inp in sess.get_inputs()]
                feeds = {in_names[0]: img_in}
                if len(in_names) > 1:
                    feeds[in_names[1]] = msk_in
                out = sess.run(None, feeds)[0]
                out_scale = 1.0 if float(np.max(out)) > 2.0 else 255.0
                out_rgb = np.clip(np.transpose(out[0], (1, 2, 0))[:h, :w, :] * out_scale, 0, 255).astype(np.uint8)
            res_rgba = rgba.copy()
            res_rgba[mask, :3] = out_rgb[mask]
            res_rgba[mask, 3] = 255
            return {"rgba": res_rgba, "backend": "lama-onnx-cpu", "inpaintedPx": area}
        except Exception:
            if not allow_cpu_fallback and os.getenv("MODAL_IS_REMOTE", "0") == "1":
                raise

    if HAS_CV2 and cv2 is not None:
        method = cv2.INPAINT_TELEA if w_cross <= 18.0 else cv2.INPAINT_NS
        inpainted_rgb = cv2.inpaint(rgb, (mask.astype(np.uint8) * 255), 3, method)
        res_rgba = rgba.copy()
        res_rgba[mask, :3] = inpainted_rgb[mask]
        res_rgba[mask, 3] = 255
        return {
            "rgba": res_rgba,
            "backend": "cv2-telea" if method == cv2.INPAINT_TELEA else "cv2-ns",
            "inpaintedPx": area,
        }

    # Pure-NumPy / SciPy EDT nearest-valid-texel fallback
    valid = (~mask) & (rgba[:, :, 3] > 16 if rgba.shape[2] == 4 else True)
    res_rgba = rgba.copy()
    if np.any(valid):
        if HAS_SCIPY and scipy is not None:
            _, indices = scipy.ndimage.distance_transform_edt(~valid, return_indices=True)
            res_rgba[mask, :3] = rgb[indices[0][mask], indices[1][mask]]
        else:
            med_col = np.median(rgb[valid], axis=0).astype(np.uint8)
            res_rgba[mask, :3] = med_col
        if res_rgba.shape[2] == 4:
            res_rgba[mask, 3] = 255
    return {"rgba": res_rgba, "backend": "numpy-edt-inpaint", "inpaintedPx": area}


def carve_pre_remesh_clefts(
    fg_mask: np.ndarray,
    part_masks: dict[str, np.ndarray],
    cleft_mm: float = PRE_REMESH_MIN_CLEFT_MM,
    px_per_mm: float = DEFAULT_PX_PER_MM,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Pre-remesh `>= 3.2 mm` non-adjacent part cleft carving (`S5-3` fix):
    Ensures arms vs torso/coat_tail, leg_l vs leg_r, and boot_l vs boot_r remain separated
    by `>= 3.2 mm` before 3D synthesis/remeshing while preserving core skeleton paths.
    """
    cleft_eff_mm = max(PRE_REMESH_MIN_CLEFT_MM, float(cleft_mm))
    half_cleft_px = max(1, int(math.ceil(0.5 * cleft_eff_mm * float(px_per_mm))))
    carved_fg = _to_bool_mask_2d(fg_mask).copy()
    updated = {k: v.copy() for k, v in part_masks.items()}

    pairs: list[tuple[str, str]] = [
        ("leg_l", "leg_r"),
        ("boot_l", "boot_r"),
        ("foot_l", "foot_r"),
        ("sleeve_l", "torso_core"),
        ("sleeve_r", "torso_core"),
        ("forearm_l", "torso_core"),
        ("forearm_r", "torso_core"),
        ("forearm_l", "coat_tail_l"),
        ("forearm_r", "coat_tail_r"),
        ("arm_l", "torso"),
        ("arm_r", "torso"),
    ]

    for a_key, b_key in pairs:
        ma = updated.get(a_key)
        mb = updated.get(b_key)
        if ma is None or mb is None or not np.any(ma) or not np.any(mb):
            continue
        # Only carve if they touch or come within 2*half_cleft_px
        seam_zone = morphological_dilate(ma, half_cleft_px) & morphological_dilate(mb, half_cleft_px)
        if not np.any(seam_zone):
            continue
        # Exclude proximal shoulder/elbow/hip articulation zones (top 25% of pair overlap)
        sys_a, _ = np.nonzero(ma)
        sys_b, _ = np.nonzero(mb)
        if a_key.startswith(("arm_", "sleeve_", "forearm_")) and b_key in ("torso", "torso_core"):
            # Only carve lower 70% of arm/torso interface (keep shoulder bridge intact)
            y_shoulder_cut = int(sys_a.min() + 0.30 * max(1, int(sys_a.max() - sys_a.min())))
            seam_zone[:y_shoulder_cut, :] = False
        elif a_key.startswith("leg_") and b_key.startswith("leg_"):
            y_groin = int(min(sys_a.min(), sys_b.min()) + 0.15 * max(1, int(max(sys_a.max(), sys_b.max()) - min(sys_a.min(), sys_b.min()))))
            seam_zone[:y_groin, :] = False

        if not np.any(seam_zone):
            continue
        carved_fg &= ~seam_zone
        for k in updated:
            updated[k] &= ~seam_zone

    return carved_fg, updated


def reconstruct_gripping_hand_mask(
    hand_mask: Any,
    prop_mask: Any,
    fg_mask: Any | None = None,
    inpaint_zone: Any | None = None,
) -> tuple[np.ndarray, bool, tuple[float, float]]:
    """
    Reconstructs occluded palm/finger pixels when a handheld prop (e.g. vertical cane or staff)
    overlaps a gripping hand (`WORK_LOG #43` / `PLAN_CAT1 §3.3`), preventing false amputation
    into `mitten_stylized`.
    Returns `(reconstructed_hand_mask, was_reconstructed, grip_xy_norm)`.
    """
    h_bool = _to_bool_mask_2d(hand_mask)
    p_bool = _to_bool_mask_2d(prop_mask)
    H, W = h_bool.shape
    if not np.any(h_bool):
        return h_bool, False, (0.5, 0.5)

    h_dil = morphological_dilate(h_bool, 4)
    overlap_zone = h_dil & p_bool
    if inpaint_zone is not None:
        iz = _to_bool_mask_2d(inpaint_zone)
        overlap_zone = overlap_zone | (iz & h_dil)

    if not np.any(overlap_zone):
        ys, xs = np.nonzero(h_bool)
        return h_bool, False, (
            round(float(xs.mean()) / float(max(1, W)), 5),
            round(float(ys.mean()) / float(max(1, H)), 5),
        )

    # Restrict grip closure strictly inside the hand's expanded bounding box (+3 px)
    hy, hx = np.nonzero(h_bool)
    y0 = max(0, int(hy.min()) - 3)
    y1 = min(H, int(hy.max()) + 4)
    x0 = max(0, int(hx.min()) - 3)
    x1 = min(W, int(hx.max()) + 4)
    bbox_gate = np.zeros((H, W), dtype=bool)
    bbox_gate[y0:y1, x0:x1] = True

    grip_closure = morphological_dilate(h_bool, 2) & overlap_zone & bbox_gate
    if fg_mask is not None:
        fg_b = _to_bool_mask_2d(fg_mask)
        grip_closure &= (fg_b | overlap_zone)

    reconstructed = h_bool | grip_closure
    gy, gx = np.nonzero(overlap_zone)
    grip_xy_norm = (
        round(float(gx.mean()) / float(max(1, W)), 5),
        round(float(gy.mean()) / float(max(1, H)), 5),
    )
    return reconstructed, True, grip_xy_norm


def classify_hand_style(
    hand_mask: Any,
    holds_prop: bool = False,
) -> dict[str, Any]:
    """
    Classifies hand silhouette (`PLAN_CAT1 §3.3`, Hata #43 fix — removes `not holds_prop` early mitten veto!):
      - Standard free hand: `area >= 400 and (n_tips >= 4 or n_defects >= 3) and r_distal >= 2.0 px`
      - Prop-gripping hand (`holds_prop=True`, evaluated on reconstructed hand mask):
        `area >= 280 and (n_tips >= 3 or n_defects >= 2) and r_distal >= 2.0 px`
      `"articulated_5_digit"` when matched, `"mitten_stylized"` otherwise.
    """
    fg = _to_bool_mask_2d(hand_mask)
    area = int(np.count_nonzero(fg))
    min_area = 280 if holds_prop else 400
    if area < min_area:
        return {
            "handStyle": "mitten_stylized",
            "areaPx": area,
            "nTips": 0,
            "nDefects": 0,
            "rDistalPx": 0.0,
        }

    ys, xs = np.nonzero(fg)
    crop = fg[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    direction = _detect_distal_direction(crop)
    canonical = _orient_to_distal_up(crop, direction)
    bh, _ = canonical.shape
    distal_h = max(2, int(round(0.45 * bh)))
    distal_zone = canonical[:distal_h, :]

    distal_labels, n_cc_raw = connected_components_8(distal_zone)
    min_finger_area = max(4, distal_h // 2)
    comp_widths: list[float] = []
    for cid in range(1, n_cc_raw + 1):
        c_mask = distal_labels == cid
        if int(np.count_nonzero(c_mask)) >= min_finger_area:
            _, cxs = np.nonzero(c_mask)
            comp_widths.append(float(cxs.max() - cxs.min() + 1))
    n_cc = len(comp_widths)

    # Prune 2-step skeleton boundary spurs inside distal zone so ragged edges don't fake fingers
    skel = zhang_suen_skeletonize(canonical)
    skel_d = skel[:distal_h, :].copy()
    for _ in range(2):
        if not np.any(skel_d):
            break
        u = skel_d.astype(np.uint8)
        p = np.pad(u, 1, mode="constant", constant_values=0)
        deg = (
            p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
            + p[1:-1, :-2] + p[1:-1, 2:]
            + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
        )
        # Only prune endpoints adjacent to a junction (spurs)
        junc = deg >= 3
        near_junc = morphological_dilate(junc, 1)
        spurs = skel_d & (deg == 1) & near_junc
        if not np.any(spurs):
            break
        skel_d &= ~spurs

    s_lbl, s_cnt = connected_components_8(skel_d)
    min_skel_len = max(3, distal_h // 4)
    skel_trunks = sum(
        1 for cid in range(1, s_cnt + 1) if int(np.count_nonzero(s_lbl == cid)) >= min_skel_len
    )
    n_tips = max(n_cc, skel_trunks)
    n_defects = max(0, n_cc - 1)

    edt = _compute_exact_edt(np.pad(canonical, 1, mode="constant", constant_values=False))[1:-1, 1:-1]
    distal_vals = edt[:distal_h, :][distal_zone] if np.any(distal_zone) else np.array([0.0])
    # Stroke width: 2 * EDT on 2-px finger = 2.0 px; 1-px noise has width 1.0 px
    r_edt_width = 2.0 * float(np.median(distal_vals)) if distal_vals.size > 0 else 0.0
    r_comp_width = float(np.median(comp_widths)) if comp_widths else r_edt_width
    r_distal = min(r_edt_width, r_comp_width) if comp_widths else r_edt_width

    if holds_prop:
        is_articulated = (area >= 280) and (n_tips >= 3 or n_defects >= 2) and (r_distal >= 2.0)
    else:
        is_articulated = (area >= 400) and (n_tips >= 4 or n_defects >= 3) and (r_distal >= 2.0)
    return {
        "handStyle": "articulated_5_digit" if is_articulated else "mitten_stylized",
        "areaPx": area,
        "nTips": int(n_tips),
        "nDefects": int(n_defects),
        "rDistalPx": round(r_distal, 3),
    }


# ============================================================================
# DISTAL HAND DIRECTION & NO-MITTEN-HAND CLEFT GATE (100% COMPATIBLE)
# ============================================================================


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
        dist_from_comp = _compute_exact_edt(~comp_mask)
        other_mask = (labels > 0) & (labels != cid)
        if np.any(other_mask):
            d = float(np.min(dist_from_comp[other_mask]))
            if d < min_center_dist:
                min_center_dist = d

    if not math.isfinite(min_center_dist):
        return 0.0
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

    yy = np.arange(carve_depth, dtype=np.float32)[:, None]
    u_radius = float(max(2, carve_depth - distal_h))
    y_u_start = float(distal_h)
    t_u = np.clip((yy - y_u_start) / max(1.0, u_radius), 0.0, 1.0)
    u_scale = np.sqrt(np.maximum(0.0, 1.0 - t_u * t_u))
    effective_cleft = np.where(yy >= y_u_start, float(cleft_px) * u_scale, float(cleft_px))

    valley_mask = (d2 - d1) <= np.maximum(0.5, effective_cleft)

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


# ============================================================================
# HIERARCHICAL 18+ ONTOLOGY PARTITIONING, ARM-CUFF LOCK & GUIDED PINS
# ============================================================================


def _normalize_part_pins(
    guided_hints: dict[str, Any] | None,
    w: int,
    h: int,
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    if not isinstance(guided_hints, dict):
        return [], []
    raw_pins = guided_hints.get("partPins") or guided_hints.get("part_pins") or []
    pins: list[dict[str, Any]] = []
    if isinstance(raw_pins, (list, tuple)):
        for p in raw_pins[:MAX_PART_PINS]:
            if not isinstance(p, dict):
                continue
            label = str(p.get("partLabel") or p.get("label") or "").strip()
            if not label:
                continue
            xn = float(np.clip(float(p.get("xNorm", p.get("x", 0.5))), 0.0, 1.0))
            yn = float(np.clip(float(p.get("yNorm", p.get("y", 0.5))), 0.0, 1.0))
            pins.append(
                {
                    "partLabel": label,
                    "xNorm": xn,
                    "yNorm": yn,
                    "xPx": int(round(xn * max(0, w - 1))),
                    "yPx": int(round(yn * max(0, h - 1))),
                }
            )

    raw_pairs = guided_hints.get("layerOrderPairs") or guided_hints.get("layer_order_pairs") or []
    pairs: list[tuple[str, str]] = []
    if isinstance(raw_pairs, (list, tuple)):
        for pr in raw_pairs:
            if isinstance(pr, (list, tuple)) and len(pr) >= 2:
                pairs.append((str(pr[0]), str(pr[1])))
            elif isinstance(pr, dict) and pr.get("front") and pr.get("back"):
                pairs.append((str(pr["front"]), str(pr["back"])))
    return pins, pairs


def _partition_hierarchical_parts_v3(
    fg_mask: np.ndarray,
    rgba: np.ndarray,
    pins: list[dict[str, Any]] | None = None,
    route: str = "route_b_cartoon",
    sam_part_masks: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """
    Partitions foreground into the 18+ label hierarchical ontology while computing
    Arm-Cuff Lock, Garment-Continuity Veto, and `S_prop` held-prop detection, and
    producing exact 10-part backward-compatible aliases (`SEMANTIC_LIMB_LABELS`).
    """
    h, w = fg_mask.shape
    ys, xs = np.nonzero(fg_mask)
    if ys.size == 0:
        empty_18 = {label: np.zeros((h, w), dtype=bool) for label in HIERARCHICAL_PART_LABELS}
        empty_10 = {label: np.zeros((h, w), dtype=bool) for label in SEMANTIC_LIMB_LABELS}
        return {
            "hierarchical_masks": empty_18,
            "legacy_masks": empty_10,
            "prop_attachments": [],
            "holds_prop": {"hand_l": False, "hand_r": False},
            "garment_vetoes": [],
            "cuff_locked_edges": 0,
        }

    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    char_h = max(1.0, float(y_max - y_min + 1))
    char_w = max(1.0, float(x_max - x_min + 1))

    yy_grid, xx_grid = np.mgrid[0:h, 0:w]
    torso_band_y = (yy_grid >= y_min + 0.28 * char_h) & (yy_grid <= y_min + 0.52 * char_h)
    torso_xs = xx_grid[fg_mask & torso_band_y]
    cx = float(np.median(torso_xs)) if torso_xs.size > 0 else float(xs.mean())

    trunk_half_w = max(2.0, 0.175 * char_w)
    crown_y_end = y_min + 0.08 * char_h
    head_y_end = y_min + 0.25 * char_h
    collar_y_end = y_min + 0.30 * char_h
    torso_y_end = y_min + 0.56 * char_h
    arm_y_end = y_min + 0.62 * char_h
    coat_y_end = y_min + 0.72 * char_h
    leg_y_end = y_min + 0.91 * char_h

    rgb = rgba[:, :, :3] if rgba.ndim == 3 and rgba.shape[2] >= 3 else np.repeat(fg_mask[:, :, None].astype(np.uint8) * 255, 3, axis=2)
    lab_img = _rgb_to_cie_lab(rgb)

    sam_refined: dict[str, np.ndarray] = {}
    if isinstance(sam_part_masks, dict) and any(np.any(m) for m in sam_part_masks.values()):
        sam_refined = refine_part_seams_geodesic_voronoi(fg_mask, rgba, sam_part_masks)

    # Head + headgear/horns + hair_back/hair_lock_0
    if "head" in sam_refined and np.any(sam_refined["head"]):
        head_zone = fg_mask & sam_refined["head"]
    else:
        head_zone = fg_mask & (yy_grid <= head_y_end)
    hat_or_horns = np.zeros((h, w), dtype=bool)
    hair_back = np.zeros((h, w), dtype=bool)
    hair_lock_0 = np.zeros((h, w), dtype=bool)
    head = head_zone.copy()
    if np.any(head_zone):
        # Detect top accessory / horns via multiple horizontal runs or wide brim in top 8%
        top_zone = head_zone & (yy_grid <= crown_y_end)
        if np.any(top_zone):
            _, top_cc = connected_components_8(top_zone)
            if top_cc >= 2:
                hat_or_horns = top_zone.copy()
                head &= ~hat_or_horns
        # Lateral hair locks beyond central head radius
        head_r_est = max(3.0, 0.22 * char_w)
        lat_hair = head_zone & (np.abs(xx_grid - cx) > head_r_est) & (yy_grid > crown_y_end)
        if np.any(lat_hair):
            hair_lock_0 = lat_hair
            head &= ~hair_lock_0

    collar_neckwear = fg_mask & (yy_grid > head_y_end) & (yy_grid <= collar_y_end) & (np.abs(xx_grid - cx) <= 0.65 * trunk_half_w)
    if "torso_core" in sam_refined and np.any(sam_refined["torso_core"]):
        torso_core = fg_mask & sam_refined["torso_core"] & (~head) & (~collar_neckwear)
    else:
        torso_core = (
            fg_mask
            & (yy_grid > head_y_end)
            & (yy_grid <= torso_y_end)
            & (np.abs(xx_grid - cx) <= trunk_half_w)
            & (~collar_neckwear)
        )

    arm_band = (
        fg_mask
        & (yy_grid > head_y_end)
        & (yy_grid <= arm_y_end)
        & (np.abs(xx_grid - cx) > trunk_half_w)
    )
    if "arm_l" in sam_refined and np.any(sam_refined["arm_l"] | sam_refined.get("hand_l", np.zeros((h, w), dtype=bool))):
        arm_left_side = fg_mask & (sam_refined.get("arm_l", np.zeros((h, w), dtype=bool)) | sam_refined.get("hand_l", np.zeros((h, w), dtype=bool))) & (~head) & (~torso_core)
    else:
        arm_left_side = arm_band & (xx_grid > cx)
    if "arm_r" in sam_refined and np.any(sam_refined["arm_r"] | sam_refined.get("hand_r", np.zeros((h, w), dtype=bool))):
        arm_right_side = fg_mask & (sam_refined.get("arm_r", np.zeros((h, w), dtype=bool)) | sam_refined.get("hand_r", np.zeros((h, w), dtype=bool))) & (~head) & (~torso_core)
    else:
        arm_right_side = arm_band & (xx_grid <= cx)

    def _split_sleeve_forearm_hand(arm_side_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not np.any(arm_side_mask):
            empty = np.zeros((h, w), dtype=bool)
            return empty, empty, empty
        ays, axs = np.nonzero(arm_side_mask)
        sx = cx + (trunk_half_w if float(axs.mean()) > cx else -trunk_half_w)
        sy = y_min + 0.28 * char_h
        dist = np.sqrt((axs - sx) ** 2 + (ays - sy) ** 2)
        t_fore = float(np.percentile(dist, 34.0))
        t_hand = float(np.percentile(dist, 68.0))
        slv_m = np.zeros((h, w), dtype=bool)
        for_m = np.zeros((h, w), dtype=bool)
        hnd_m = np.zeros((h, w), dtype=bool)
        is_h = dist >= t_hand
        is_f = (dist >= t_fore) & (~is_h)
        is_s = dist < t_fore
        hnd_m[ays[is_h], axs[is_h]] = True
        for_m[ays[is_f], axs[is_f]] = True
        slv_m[ays[is_s], axs[is_s]] = True
        return slv_m, for_m, hnd_m

    sleeve_l, forearm_l, hand_l = _split_sleeve_forearm_hand(arm_left_side)
    sleeve_r, forearm_r, hand_r = _split_sleeve_forearm_hand(arm_right_side)
    if "hand_l" in sam_refined and np.any(sam_refined["hand_l"] & arm_left_side):
        sam_hl = sam_refined["hand_l"] & arm_left_side
        hand_l = sam_hl
        sleeve_l &= ~sam_hl
        forearm_l &= ~sam_hl
    if "hand_r" in sam_refined and np.any(sam_refined["hand_r"] & arm_right_side):
        sam_hr = sam_refined["hand_r"] & arm_right_side
        hand_r = sam_hr
        sleeve_r &= ~sam_hr
        forearm_r &= ~sam_hr

    # Arm-Cuff Lock: path from torso_core to hand_l/r locks sleeve & forearm cuffs
    cuff_locked_edges = int(np.any(sleeve_l & morphological_dilate(torso_core, 2))) + int(
        np.any(sleeve_r & morphological_dilate(torso_core, 2))
    )

    # Lower body: coat_tail_l/r vs leg_l/r + boot_l/r
    lower_mid = fg_mask & (yy_grid > torso_y_end) & (yy_grid <= leg_y_end)
    coat_tail_l = np.zeros((h, w), dtype=bool)
    coat_tail_r = np.zeros((h, w), dtype=bool)
    cape_back = np.zeros((h, w), dtype=bool)
    occupied_upper = head | hat_or_horns | hair_lock_0 | collar_neckwear | torso_core | sleeve_l | sleeve_r | forearm_l | forearm_r | hand_l | hand_r
    leg_l = (fg_mask & sam_refined["leg_l"] & (~occupied_upper)) if ("leg_l" in sam_refined and np.any(sam_refined["leg_l"])) else (lower_mid & (xx_grid > cx))
    leg_r = (fg_mask & sam_refined["leg_r"] & (~occupied_upper)) if ("leg_r" in sam_refined and np.any(sam_refined["leg_r"])) else (lower_mid & (xx_grid <= cx))
    boot_band = fg_mask & (yy_grid > leg_y_end)
    boot_l = (fg_mask & sam_refined["boot_l"] & (~occupied_upper)) if ("boot_l" in sam_refined and np.any(sam_refined["boot_l"])) else (boot_band & (xx_grid > cx))
    boot_r = (fg_mask & sam_refined["boot_r"] & (~occupied_upper)) if ("boot_r" in sam_refined and np.any(sam_refined["boot_r"])) else (boot_band & (xx_grid <= cx))
    leg_l &= ~boot_l
    leg_r &= ~boot_r

    # Garment-Hem / Coat-Continuity Veto check on lower coat region (y in torso_y_end..coat_y_end)
    garment_vetoes: list[dict[str, Any]] = []
    coat_zone_l = lower_mid & (yy_grid <= coat_y_end) & (xx_grid > cx)
    coat_zone_r = lower_mid & (yy_grid <= coat_y_end) & (xx_grid <= cx)
    for side_tag, c_zone in (("coat_tail_l", coat_zone_l), ("coat_tail_r", coat_zone_r)):
        if np.any(c_zone):
            veto_res = check_garment_continuity_veto(c_zone, torso_core, lab_img, char_w)
            if veto_res["vetoed"]:
                garment_vetoes.append({"part": side_tag, **veto_res})
                if side_tag == "coat_tail_l":
                    coat_tail_l = c_zone
                    leg_l &= ~c_zone
                else:
                    coat_tail_r = c_zone
                    leg_r &= ~c_zone

    # Prop candidate detection via S_prop (automatic) & guided partPins (override)
    held_props: dict[str, np.ndarray] = {}
    prop_attachments: list[dict[str, Any]] = []
    holds_prop = {"hand_l": False, "hand_r": False}

    # 1. Guided partPins override (when supplied)
    if pins:
        for idx_p, pin in enumerate(pins):
            lbl = pin["partLabel"]
            px, py = pin["xPx"], pin["yPx"]
            if not fg_mask[py, px]:
                continue
            seed = np.zeros((h, w), dtype=bool)
            seed[max(0, py - 4) : min(h, py + 5), max(0, px - 4) : min(w, px + 5)] = True
            seed &= fg_mask
            if lbl.startswith("held_prop"):
                pin_lab = lab_img[py, px]
                de = np.sqrt(np.sum((lab_img - pin_lab[None, None, :]) ** 2, axis=-1))
                prop_cand = fg_mask & (de < 22.0)
                cc_lbl, n_cc = connected_components_8(prop_cand)
                cid = int(cc_lbl[py, px])
                if cid > 0:
                    prop_m = cc_lbl == cid
                    p_key = lbl if lbl not in held_props else f"held_prop_{len(held_props)}"
                    held_props[p_key] = prop_m
                    near_l = bool(np.any(morphological_dilate(prop_m, 3) & hand_l))
                    near_r = bool(np.any(morphological_dilate(prop_m, 3) & hand_r))
                    if near_l:
                        holds_prop["hand_l"] = True
                    if near_r:
                        holds_prop["hand_r"] = True
                    prop_attachments.append(
                        {
                            "propId": p_key,
                            "attachBone": "Hand_L" if near_l else ("Hand_R" if near_r else "Hand_R"),
                            "sProp": 1.0,
                            "source": "guided_pin",
                        }
                    )

    # 2. Automatic S_prop detection on non-cuff-locked / unpaired straight chains (S3-3)
    # Runs even when `partPins` are NOT supplied; skips pixels already assigned to guided held_props.
    already_prop = np.zeros((h, w), dtype=bool)
    for pm in held_props.values():
        already_prop |= pm

    edt_fg = _compute_exact_edt(np.pad(fg_mask, 1, mode="constant", constant_values=False))[1:-1, 1:-1]
    cuff_locked_mask = sleeve_l | sleeve_r | forearm_l | forearm_r
    core_anatomy_mask = head | torso_core | collar_neckwear | cuff_locked_mask | already_prop

    # Candidate regions: (a) disconnected/lateral foreground parts outside core anatomy, and
    # (b) thin straight shafts below/beside hand_l/hand_r outside leg columns
    auto_cand_mask = fg_mask & (~core_anatomy_mask) & (~coat_tail_l) & (~coat_tail_r) & (~boot_l) & (~boot_r)
    # Exclude symmetric paired leg cores unless a component is clearly thin/outer-lateral
    leg_core_mask = np.zeros((h, w), dtype=bool)
    for lm in (leg_l, leg_r):
        if np.any(lm):
            l_lbl, l_cnt = connected_components_8(lm)
            if l_cnt > 0:
                # Keep largest medial component per side as leg core; smaller lateral/unpaired chains remain prop candidates
                best_cid = max(range(1, l_cnt + 1), key=lambda c: int(np.count_nonzero(l_lbl == c)))
                leg_core_mask |= (l_lbl == best_cid)
    auto_cand_mask &= ~leg_core_mask

    if np.any(auto_cand_mask):
        cand_lbl, cand_cnt = connected_components_8(auto_cand_mask)
        min_prop_area = max(12, int(0.004 * float(np.count_nonzero(fg_mask))))
        for cid in range(1, cand_cnt + 1):
            c_mask = cand_lbl == cid
            c_area = int(np.count_nonzero(c_mask))
            if c_area < min_prop_area:
                continue
            # Never treat a region overlapping cuff-locked sleeves/forearms as prop
            if np.any(c_mask & cuff_locked_mask):
                continue

            # Garment-continuity veto against torso_core
            veto_res = check_garment_continuity_veto(c_mask, torso_core, lab_img, char_w)
            if veto_res["vetoed"]:
                continue

            cys, cxs = np.nonzero(c_mask)
            # PCA straightness rho_str
            pts = np.stack([cxs.astype(np.float64), cys.astype(np.float64)], axis=1)
            pts_c = pts - pts.mean(axis=0, keepdims=True)
            cov = (pts_c.T @ pts_c) / max(1.0, float(c_area))
            eigvals = np.linalg.eigvalsh(cov)
            l_min = max(0.0, float(eigvals[0]))
            l_max = max(1e-6, float(eigvals[-1]))
            straightness_rho = float(np.clip(1.0 - math.sqrt(l_min / l_max), 0.0, 1.0))

            # Width uniformity Phi_uniform
            edt_vals = edt_fg[c_mask]
            mean_r = max(1.0, float(np.mean(edt_vals)))
            width_uniformity = float(np.clip(1.0 - float(np.std(edt_vals)) / mean_r, 0.0, 1.0))

            # Unpaired symmetry check across midline `cx`
            mir_cols = np.clip(np.round(2.0 * cx - cxs).astype(np.int32), 0, w - 1)
            mir_hits = int(np.count_nonzero(fg_mask[cys, mir_cols] & (~c_mask[cys, mir_cols])))
            mir_iou = float(mir_hits) / float(max(1, c_area))
            is_unpaired = mir_iou < 0.45

            # Junction & ground/tip check
            dil_c = morphological_dilate(c_mask, 3)
            near_l = bool(np.any(dil_c & hand_l))
            near_r = bool(np.any(dil_c & hand_r))
            has_junction = near_l or near_r or bool(np.any(dil_c & fg_mask & (~c_mask)))
            touches_ground_or_tip = bool(
                int(cys.max()) >= y_max - int(round(0.08 * char_h))
                or int(cys.min()) <= y_min + int(round(0.08 * char_h))
            )

            s_prop = score_prop_candidate(
                has_junction=has_junction,
                straightness_rho=straightness_rho,
                is_unpaired=is_unpaired,
                width_uniformity=width_uniformity,
                touches_ground_or_tip=touches_ground_or_tip,
                prop_eligible=veto_res["prop_eligible"],
            )
            if s_prop >= 0.65:
                p_key = f"held_prop_{len(held_props)}"
                held_props[p_key] = c_mask
                raw_hand_l = hand_l.copy()
                raw_hand_r = hand_r.copy()
                hand_l &= ~c_mask
                hand_r &= ~c_mask
                leg_l &= ~c_mask
                leg_r &= ~c_mask
                grip_reconstructed = False
                grip_xy_norm = (
                    round(float(cxs.mean()) / float(max(1, w)), 5),
                    round(float(cys.mean()) / float(max(1, h)), 5),
                )
                if near_l:
                    holds_prop["hand_l"] = True
                    rec_l, rec_flag_l, gxy_l = reconstruct_gripping_hand_mask(
                        hand_l if np.any(hand_l) else raw_hand_l, c_mask, fg_mask=fg_mask
                    )
                    hand_l = rec_l
                    grip_reconstructed = grip_reconstructed or rec_flag_l
                    grip_xy_norm = gxy_l
                if near_r:
                    holds_prop["hand_r"] = True
                    rec_r, rec_flag_r, gxy_r = reconstruct_gripping_hand_mask(
                        hand_r if np.any(hand_r) else raw_hand_r, c_mask, fg_mask=fg_mask
                    )
                    hand_r = rec_r
                    grip_reconstructed = grip_reconstructed or rec_flag_r
                    grip_xy_norm = gxy_r
                prop_attachments.append(
                    {
                        "propId": p_key,
                        "attachBone": "Hand_L" if near_l else ("Hand_R" if near_r else "Hand_R"),
                        "sProp": s_prop,
                        "source": "auto_s_prop",
                        "hand_grip_reconstructed": bool(grip_reconstructed),
                        "grip_xy_norm": [float(grip_xy_norm[0]), float(grip_xy_norm[1])],
                    }
                )

    # Hierarchical dictionary (19+ base labels + dynamic props)
    hier_masks: dict[str, np.ndarray] = {
        "head": head,
        "hair_back": hair_back,
        "hair_lock_0": hair_lock_0,
        "hat_or_horns": hat_or_horns,
        "collar_neckwear": collar_neckwear,
        "torso_core": torso_core,
        "coat_tail_l": coat_tail_l,
        "coat_tail_r": coat_tail_r,
        "cape_back": cape_back,
        "sleeve_l": sleeve_l,
        "sleeve_r": sleeve_r,
        "forearm_l": forearm_l,
        "forearm_r": forearm_r,
        "hand_l": hand_l,
        "hand_r": hand_r,
        "leg_l": leg_l,
        "leg_r": leg_r,
        "boot_l": boot_l,
        "boot_r": boot_r,
    }
    for pk, pm in held_props.items():
        hier_masks[pk] = pm

    # Extra route_c_creature limbs if lateral mid-band has disconnected/extra limb runs
    if route == "route_c_creature":
        mid_arms = arm_band & (~(sleeve_l | sleeve_r | forearm_l | forearm_r | hand_l | hand_r))
        if np.any(mid_arms):
            hier_masks["creature_limb_0"] = mid_arms

    # Backward-compatible 10-part semantic aliases
    legacy_masks: dict[str, np.ndarray] = {
        "head": head | hat_or_horns | hair_lock_0 | hair_back,
        "torso": torso_core | collar_neckwear | coat_tail_l | coat_tail_r | cape_back,
        "arm_l": sleeve_l | forearm_l,
        "arm_r": sleeve_r | forearm_r,
        "hand_l": hand_l,
        "hand_r": hand_r,
        "leg_l": leg_l,
        "leg_r": leg_r,
        "foot_l": boot_l,
        "foot_r": boot_r,
    }

    return {
        "hierarchical_masks": hier_masks,
        "legacy_masks": legacy_masks,
        "prop_attachments": prop_attachments,
        "holds_prop": holds_prop,
        "garment_vetoes": garment_vetoes,
        "cuff_locked_edges": cuff_locked_edges,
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


def _find_sam2_checkpoint() -> Path | None:
    weights_root = Path(os.getenv("KAGIT_MODEL_WEIGHTS_DIR", "/weights"))
    sam2_dir = Path(os.getenv("KAGIT_SAM2_WEIGHTS_DIR", str(weights_root / "sam2.1_hiera_small")))
    if not sam2_dir.is_dir():
        return None
    for candidate_name in ("sam2.1_hiera_small.pt", "sam2.1_hiera_s.pt", "model.pt", "checkpoint.pt"):
        candidate = sam2_dir / candidate_name
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    pts = sorted(sam2_dir.glob("*.pt")) + sorted(sam2_dir.glob("*.safetensors"))
    return pts[0] if pts and pts[0].stat().st_size > 0 else None


def _can_use_sam2_cuda(use_sam2: bool) -> bool:
    if not use_sam2:
        return False
    if os.getenv("KAGIT_FORCE_CPU", "0").strip() == "1":
        return False
    if not (HAS_TORCH and torch is not None and HAS_SAM2 and sam2 is not None):
        return False
    try:
        if not bool(torch.cuda.is_available()):
            return False
    except Exception:
        return False
    return _find_sam2_checkpoint() is not None


def _is_cuda_oom_error(exc: BaseException) -> bool:
    if HAS_TORCH and torch is not None:
        cuda_mod = getattr(torch, "cuda", None)
        oom_cls = getattr(cuda_mod, "OutOfMemoryError", None)
        if isinstance(oom_cls, type) and issubclass(oom_cls, BaseException) and isinstance(exc, oom_cls):
            return True
    msg = str(exc).lower()
    return ("out of memory" in msg and "cuda" in msg) or ("cuda out of memory" in msg)


def _cleanup_sam2_cuda_model(model: Any = None, predictor: Any = None) -> None:
    if predictor is not None:
        del predictor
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
        raise TimeoutError(f"{stage_name} stage timeout ({timeout_sec}s) exhausted")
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


def _build_per_part_sam2_prompts(
    fg_mask: np.ndarray,
    pins: list[dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Builds per-part positive/negative prompt pairs `(P^+_i, P^-_i)` in pixel `(x, y)`
    coordinates from silhouette geometry and optional guided `partPins`.
    """
    h, w = fg_mask.shape
    ys, xs = np.nonzero(fg_mask)
    if ys.size == 0:
        return {}
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    char_h = max(1.0, float(y_max - y_min + 1))
    char_w = max(1.0, float(x_max - x_min + 1))
    yy_grid, xx_grid = np.mgrid[0:h, 0:w]

    torso_band_y = (yy_grid >= y_min + 0.28 * char_h) & (yy_grid <= y_min + 0.52 * char_h)
    torso_xs = xx_grid[fg_mask & torso_band_y]
    cx = float(np.median(torso_xs)) if torso_xs.size > 0 else float(xs.mean())
    trunk_half_w = max(2.0, 0.175 * char_w)

    region_defs: dict[str, np.ndarray] = {
        "head": fg_mask & (yy_grid <= y_min + 0.25 * char_h),
        "torso_core": fg_mask & (yy_grid > y_min + 0.25 * char_h) & (yy_grid <= y_min + 0.56 * char_h) & (np.abs(xx_grid - cx) <= trunk_half_w),
        "arm_l": fg_mask & (yy_grid > y_min + 0.25 * char_h) & (yy_grid <= y_min + 0.50 * char_h) & (xx_grid > cx + trunk_half_w),
        "arm_r": fg_mask & (yy_grid > y_min + 0.25 * char_h) & (yy_grid <= y_min + 0.50 * char_h) & (xx_grid < cx - trunk_half_w),
        "hand_l": fg_mask & (yy_grid > y_min + 0.45 * char_h) & (yy_grid <= y_min + 0.64 * char_h) & (xx_grid > cx + trunk_half_w),
        "hand_r": fg_mask & (yy_grid > y_min + 0.45 * char_h) & (yy_grid <= y_min + 0.64 * char_h) & (xx_grid < cx - trunk_half_w),
        "leg_l": fg_mask & (yy_grid > y_min + 0.56 * char_h) & (yy_grid <= y_min + 0.90 * char_h) & (xx_grid > cx),
        "leg_r": fg_mask & (yy_grid > y_min + 0.56 * char_h) & (yy_grid <= y_min + 0.90 * char_h) & (xx_grid <= cx),
        "boot_l": fg_mask & (yy_grid > y_min + 0.90 * char_h) & (xx_grid > cx),
        "boot_r": fg_mask & (yy_grid > y_min + 0.90 * char_h) & (xx_grid <= cx),
    }

    anchors: dict[str, list[tuple[float, float]]] = {}
    boxes: dict[str, list[float]] = {}
    for pname, rmask in region_defs.items():
        rys, rxs = np.nonzero(rmask)
        if rys.size >= 4:
            anchors[pname] = [(float(rxs.mean()), float(rys.mean()))]
            boxes[pname] = [float(rxs.min()), float(rys.min()), float(rxs.max()), float(rys.max())]

    if pins:
        for pin in pins:
            lbl = str(pin.get("partLabel", ""))
            px, py = float(pin.get("xPx", 0)), float(pin.get("yPx", 0))
            if 0 <= int(py) < h and 0 <= int(px) < w and fg_mask[int(py), int(px)]:
                anchors.setdefault(lbl, []).append((px, py))

    prompts: dict[str, dict[str, Any]] = {}
    for pname, pos_pts in anchors.items():
        neg_pts: list[tuple[float, float]] = []
        for other_name, other_pts in anchors.items():
            if other_name != pname and other_pts:
                neg_pts.append(other_pts[0])
        coords = np.asarray(pos_pts + neg_pts, dtype=np.float32)
        labels = np.asarray(([1] * len(pos_pts)) + ([0] * len(neg_pts)), dtype=np.int32)
        prompts[pname] = {
            "point_coords": coords,
            "point_labels": labels,
            "box": np.asarray(boxes[pname], dtype=np.float32) if pname in boxes else None,
        }
    return prompts


def refine_part_seams_geodesic_voronoi(
    fg_mask: np.ndarray,
    rgba: np.ndarray,
    part_masks: dict[str, np.ndarray],
    edge_alpha: float = 6.0,
) -> dict[str, np.ndarray]:
    """
    Edge-weighted geodesic Voronoi seam refinement (MASTER_BLUEPRINT §4.1.4):
    Propagates multi-source Dijkstra from disjoint part cores across `fg_mask`
    using luminance/ink gradient edge weights `1 + alpha * |∇I|` so part seams
    snap cleanly onto ink borders and color discontinuities.
    """
    fg = _to_bool_mask_2d(fg_mask)
    h, w = fg.shape
    out_masks = {k: (np.asarray(v, dtype=bool) & fg) for k, v in part_masks.items()}
    active_labels = [k for k, m in out_masks.items() if np.any(m)]
    if len(active_labels) < 2 or not np.any(fg):
        return out_masks

    # Downsample gracefully if fg has > 36k pixels to keep pure-Python Dijkstra sub-50ms
    fg_count = int(np.count_nonzero(fg))
    scale = 1
    while (fg_count // (scale * scale)) > 36_000 and max(h // scale, w // scale) > 96:
        scale += 1

    if scale > 1:
        fg_s = fg[::scale, ::scale]
        rgba_s = rgba[::scale, ::scale]
        masks_s = {k: out_masks[k][::scale, ::scale] for k in active_labels}
    else:
        fg_s = fg
        rgba_s = rgba
        masks_s = {k: out_masks[k] for k in active_labels}

    hs, ws = fg_s.shape
    rgb = rgba_s[:, :, :3].astype(np.float32) if rgba_s.ndim == 3 and rgba_s.shape[2] >= 3 else np.repeat(fg_s[:, :, None].astype(np.float32) * 255.0, 3, axis=2)
    lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
    gy, gx = np.gradient(lum)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    edge_cost = 1.0 + float(edge_alpha) * np.clip(grad_mag, 0.0, 1.0)

    # Disjoint seed cores: pixels belonging exclusively to a single part (or eroded core)
    claim_count = np.zeros((hs, ws), dtype=np.int32)
    for k in active_labels:
        claim_count += masks_s[k].astype(np.int32)

    owner = np.full((hs, ws), -1, dtype=np.int32)
    dist_map = np.full((hs, ws), float("inf"), dtype=np.float64)
    pq: list[tuple[float, int, int, int]] = []

    for idx_k, k in enumerate(active_labels):
        unique_seed = masks_s[k] & (claim_count == 1) & fg_s
        if not np.any(unique_seed):
            unique_seed = masks_s[k] & fg_s
        # Restrict seed pixels to interior / centroid cluster when overlapping
        sys_k, sxs_k = np.nonzero(unique_seed)
        if sys_k.size == 0:
            continue
        for py, px in zip(sys_k.tolist(), sxs_k.tolist()):
            dist_map[py, px] = 0.0
            owner[py, px] = idx_k
            heapq.heappush(pq, (0.0, idx_k, py, px))

    neighbors = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142))
    while pq:
        d_cur, lbl_cur, cy, cx = heapq.heappop(pq)
        if d_cur > dist_map[cy, cx]:
            continue
        for dy, dx, step_len in neighbors:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < hs and 0 <= nx < ws and fg_s[ny, nx]:
                w_step = step_len * 0.5 * (float(edge_cost[cy, cx]) + float(edge_cost[ny, nx]))
                cand = d_cur + w_step
                if cand < dist_map[ny, nx]:
                    dist_map[ny, nx] = cand
                    owner[ny, nx] = lbl_cur
                    heapq.heappush(pq, (cand, lbl_cur, ny, nx))

    if scale > 1:
        yy_full = np.clip(np.arange(h) // scale, 0, hs - 1)
        xx_full = np.clip(np.arange(w) // scale, 0, ws - 1)
        owner_full = owner[yy_full[:, None], xx_full[None, :]]
    else:
        owner_full = owner

    refined: dict[str, np.ndarray] = {}
    for k, orig_m in out_masks.items():
        if k in active_labels:
            idx_k = active_labels.index(k)
            refined[k] = fg & (owner_full == idx_k)
        else:
            refined[k] = orig_m
    return refined


def _segment_with_sam2_cuda(
    rgba: np.ndarray,
    fg_mask: np.ndarray,
    pins: list[dict[str, Any]] | None = None,
    timeout_sec: float | None = None,
) -> dict[str, Any] | None:
    """
    Runs real SAM 2.1 Hiera-Small CUDA inference (1x `set_image` encode) with:
      - Global foreground box prompt + per-part `P^+_i / P^-_i` prompts
      - Edge-weighted geodesic Voronoi seam refinement across part predictions
      - Bounded stage deadline + `OutOfMemoryError` handling + `finally:` CUDA eviction.
    """
    allow_cpu_fallback = os.getenv("KAGIT_ALLOW_CPU_FALLBACK", "1").strip() != "0"
    ckpt = _find_sam2_checkpoint()
    if ckpt is None or not _can_use_sam2_cuda(True):
        if not allow_cpu_fallback and os.getenv("MODAL_IS_REMOTE", "0") == "1":
            raise RuntimeError("SAM 2.1 CUDA unavailable or checkpoint missing with KAGIT_ALLOW_CPU_FALLBACK=0")
        return None
    stage_timeout = float(timeout_sec) if timeout_sec is not None else float(os.getenv("KAGIT_SAM2_TIMEOUT_SEC", "25.0"))
    t_start = time.monotonic()

    model: Any = None
    predictor: Any = None
    try:
        from sam2.build_sam import build_sam2  # type: ignore
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore

        cfg_name = os.getenv("KAGIT_SAM2_CFG", "configs/sam2.1/sam2.1_hiera_s.yaml")
        model = build_sam2(cfg_name, str(ckpt), device="cuda")
        predictor = SAM2ImagePredictor(model)
        rgb = rgba[:, :, :3] if rgba.ndim == 3 and rgba.shape[2] >= 3 else np.repeat(fg_mask[:, :, None].astype(np.uint8) * 255, 3, axis=2)
        ys, xs = np.nonzero(fg_mask)
        if ys.size == 0:
            return None
        box = np.array([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], dtype=np.float32)

        def _encode_and_predict_fg() -> tuple[Any, Any]:
            with torch.inference_mode():
                predictor.set_image(rgb)
                masks, scores, _ = predictor.predict(box=box[None, :], multimask_output=True)
            return masks, scores

        masks, scores = _run_with_stage_timeout(_encode_and_predict_fg, stage_timeout, "SAM2")
        if masks is None or len(masks) == 0:
            return None
        best_idx = int(np.argmax(scores)) if scores is not None and len(scores) > 0 else 0
        sam_mask = np.asarray(masks[best_idx], dtype=bool)
        if int(np.count_nonzero(sam_mask)) < 16:
            return None
        refined_fg = sam_mask | fg_mask

        # Per-part P^+_i / P^-_i SAM-2.1 predictions
        part_prompts = _build_per_part_sam2_prompts(refined_fg, pins=pins)
        raw_part_masks: dict[str, np.ndarray] = {}
        for pname, pinfo in part_prompts.items():
            rem = stage_timeout - (time.monotonic() - t_start)
            if rem <= 0.0:
                raise TimeoutError(f"SAM2 per-part prompt budget exhausted ({stage_timeout:.2f}s)")

            def _predict_part(pi: dict[str, Any] = pinfo) -> Any:
                with torch.inference_mode():
                    kwargs: dict[str, Any] = {
                        "point_coords": pi["point_coords"],
                        "point_labels": pi["point_labels"],
                        "multimask_output": False,
                    }
                    if pi.get("box") is not None:
                        kwargs["box"] = pi["box"][None, :]
                    pmasks, _, _ = predictor.predict(**kwargs)
                return pmasks

            pmasks = _run_with_stage_timeout(_predict_part, rem, f"SAM2:{pname}")
            if pmasks is not None and len(pmasks) > 0:
                pm = np.asarray(pmasks[0], dtype=bool) & refined_fg
                if int(np.count_nonzero(pm)) >= 4:
                    raw_part_masks[pname] = pm

        if len(raw_part_masks) >= 2:
            raw_part_masks = refine_part_seams_geodesic_voronoi(refined_fg, rgba, raw_part_masks)

        return {
            "fg_mask": refined_fg,
            "part_masks": raw_part_masks,
        }
    except Exception as exc:
        if _is_cuda_oom_error(exc):
            if not allow_cpu_fallback:
                raise
            return None
        if not allow_cpu_fallback:
            raise
        return None
    finally:
        _cleanup_sam2_cuda_model(model=model, predictor=predictor)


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
    guided_hints: dict[str, Any] | None = None,
    route_result: Any = None,
) -> dict[str, Any]:
    """
    Segments a 2D character drawing into the 18+ hierarchical ontology (plus 10 legacy
    semantic aliases), runs the 4-stage occlusion solver, garment-continuity veto,
    `>= 3.2 mm` pre-remesh cleft carving, and `handStyle` + No-Mitten-Hand cleft gate.
    """
    validate_zero_template_flag(zero_template)
    normalized_tier = _normalize_tier(tier)
    if float(min_cleft_mm) < MIN_CLEFT_SEPARATION_MM:
        raise ValueError(
            f"min_cleft_mm ({min_cleft_mm}) violates minimum >= {MIN_CLEFT_SEPARATION_MM} mm."
        )

    rgba, fg_mask = normalize_silhouette_input(image=image, width=width, height=height)
    h_img, w_img = fg_mask.shape

    route_name = "route_b_cartoon"
    is_hollow = False
    if isinstance(route_result, dict):
        route_name = str(route_result.get("route", route_name))
        is_hollow = bool(route_result.get("is_hollow_cartoon", route_name == "route_b_hollow"))
    elif route_result is not None and hasattr(route_result, "route"):
        route_name = str(getattr(route_result, "route"))
        is_hollow = bool(getattr(route_result, "is_hollow_cartoon", route_name == "route_b_hollow"))

    # Selective hollow-chamber fill ONLY for route_b_hollow (never blind binary_fill_holes)
    if is_hollow or route_name == "route_b_hollow":
        fg_mask = fill_hollow_chambers_selective(fg_mask, route=route_name, is_hollow_cartoon=True)

    pins, layer_order_pairs = _normalize_part_pins(guided_hints, w_img, h_img)

    backend = "numpy-morphological"
    sam_part_masks: dict[str, np.ndarray] | None = None
    allow_cpu_fallback = os.getenv("KAGIT_ALLOW_CPU_FALLBACK", "1").strip() != "0"
    if use_sam2 and not allow_cpu_fallback and os.getenv("MODAL_IS_REMOTE", "0") == "1" and not _can_use_sam2_cuda(use_sam2):
        raise RuntimeError("SAM 2.1 CUDA unavailable on remote GPU with KAGIT_ALLOW_CPU_FALLBACK=0")
    if _can_use_sam2_cuda(use_sam2):
        sam_res = _segment_with_sam2_cuda(rgba, fg_mask, pins=pins)
        if isinstance(sam_res, dict):
            refined_fg = sam_res.get("fg_mask")
            if isinstance(refined_fg, np.ndarray):
                fg_mask = refined_fg
                backend = "sam2.1-cuda"
            pm = sam_res.get("part_masks")
            if isinstance(pm, dict) and pm:
                sam_part_masks = pm
        elif isinstance(sam_res, np.ndarray):
            fg_mask = sam_res
            backend = "sam2.1-cuda"

    # Hierarchical 18+ ontology partitioning + Garment-Continuity Veto + Arm-Cuff Lock
    part_bundle = _partition_hierarchical_parts_v3(
        fg_mask=fg_mask,
        rgba=rgba,
        pins=pins,
        route=route_name,
        sam_part_masks=sam_part_masks,
    )
    hier_masks: dict[str, np.ndarray] = part_bundle["hierarchical_masks"]
    part_masks: dict[str, np.ndarray] = part_bundle["legacy_masks"]
    holds_prop_map: dict[str, bool] = part_bundle["holds_prop"]

    # Finger-protecting prop subtraction + behind-prop inpainting when held props exist
    inpaint_backend = "none"
    for p_key, p_mask in list(hier_masks.items()):
        if not p_key.startswith("held_prop") or not np.any(p_mask):
            continue
        combined_hands = part_masks["hand_l"] | part_masks["hand_r"]
        cleaned_fg, inpaint_zone = subtract_prop_protecting_fingers(fg_mask, p_mask, combined_hands)
        if np.any(inpaint_zone):
            inp = inpaint_behind_prop(rgba, inpaint_zone)
            rgba = inp["rgba"]
            inpaint_backend = str(inp["backend"])
        fg_mask = cleaned_fg | p_mask

    # 4-Stage Occlusion Solver across hierarchical masks
    occlusion = solve_occlusion_order(
        part_masks=hier_masks,
        rgba=rgba,
        fg_mask=fg_mask,
        route=route_name,
        layer_order_pairs=layer_order_pairs,
    )

    # Pre-remesh >= 3.2 mm cleft carving across non-adjacent limbs/coat/boots
    fg_mask, hier_masks = carve_pre_remesh_clefts(
        fg_mask=fg_mask,
        part_masks=hier_masks,
        cleft_mm=max(PRE_REMESH_MIN_CLEFT_MM, float(min_cleft_mm)),
        px_per_mm=px_per_mm,
    )
    _, part_masks = carve_pre_remesh_clefts(
        fg_mask=fg_mask,
        part_masks=part_masks,
        cleft_mm=max(PRE_REMESH_MIN_CLEFT_MM, float(min_cleft_mm)),
        px_per_mm=px_per_mm,
    )

    # HandStyle classification + No-Mitten-Hand Cleft Gate
    hand_reports: dict[str, dict[str, Any]] = {}
    max_retry_count = 0
    achieved_clefts: list[float] = []
    all_hands_passed = True
    hand_styles: list[HandStyle] = []

    for hand_key in ("hand_l", "hand_r"):
        h_mask = part_masks[hand_key]
        if int(np.count_nonzero(h_mask)) < 4:
            hand_reports[hand_key] = {
                "present": False,
                "passed": True,
                "handStyle": "mitten_stylized",
                "cleftSeparationMm": float(min_cleft_mm),
                "retryCount": 0,
                "retryRadiiMm": [],
                "detectedDigits": 0,
                "uCleftTopology": False,
            }
            continue

        style_info = classify_hand_style(h_mask, holds_prop=holds_prop_map.get(hand_key, False))
        h_style: HandStyle = style_info["handStyle"]
        hand_styles.append(h_style)

        # When `mitten_stylized` AND no explicit `expected_digits` override,
        # skip fused-mitten lane carving & 4x retry loop (`digitsPerHand = 0, noMittenGatePassed = False`)
        if h_style == "mitten_stylized" and expected_digits is None:
            all_hands_passed = False
            hand_reports[hand_key] = {
                "present": True,
                "passed": False,
                "handStyle": "mitten_stylized",
                "cleftSeparationMm": 0.0,
                "retryCount": 0,
                "retryRadiiMm": [],
                "detectedDigits": 0,
                "uCleftTopology": False,
                "thinStrokeProtected": False,
                "reason": "mitten_stylized_skip_lane_carve",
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
        hier_masks[hand_key] = res["hand_mask"]
        max_retry_count = max(max_retry_count, res["retry_count"])
        achieved_clefts.append(res["cleft_separation_mm"])
        if not res["passed"]:
            all_hands_passed = False

        hand_reports[hand_key] = {
            "present": True,
            "passed": res["passed"],
            "handStyle": h_style,
            "cleftSeparationMm": res["cleft_separation_mm"],
            "retryCount": res["retry_count"],
            "retryRadiiMm": res["retry_radii_mm"],
            "detectedDigits": res["detected_digits"],
            "uCleftTopology": res["u_cleft_topology"],
            "thinStrokeProtected": res["thin_stroke_protected"],
            "reason": res["gate_report"]["reason"],
        }

    overall_hand_style: HandStyle = (
        "articulated_5_digit"
        if hand_styles and all(s == "articulated_5_digit" for s in hand_styles)
        else "mitten_stylized"
    )
    present_digits = [
        int(hr["detectedDigits"])
        for hr in hand_reports.values()
        if hr.get("present") and int(hr.get("detectedDigits", 0)) > 0
    ]
    digits_per_hand = (
        int(expected_digits)
        if expected_digits is not None
        else (min(present_digits) if present_digits else 0)
    )

    min_achieved_cleft = min(achieved_clefts) if achieved_clefts else float(max(PRE_REMESH_MIN_CLEFT_MM, min_cleft_mm))

    report: dict[str, Any] = {
        "zeroTemplate": True,
        "tier": normalized_tier,
        "backend": backend,
        "route": route_name,
        "semanticLabels": list(SEMANTIC_LIMB_LABELS),
        "hierarchicalLabels": list(hier_masks.keys()),
        "parts": {label: _summarize_mask(part_masks[label]) for label in SEMANTIC_LIMB_LABELS},
        "hierarchicalParts": {label: _summarize_mask(m) for label, m in hier_masks.items()},
        "propAttachments": part_bundle["prop_attachments"],
        "garmentVetoes": part_bundle["garment_vetoes"],
        "cuffLockedEdges": part_bundle["cuff_locked_edges"],
        "occlusionOrder": occlusion,
        "inpaintBackend": inpaint_backend,
        "handStyle": overall_hand_style,
        "digitsPerHand": digits_per_hand,
        "handReports": hand_reports,
        "minCleftSeparationMm": round(min_achieved_cleft, 4),
        "retryCount": max_retry_count,
        "noMittenGatePassed": all_hands_passed,
        "allHandsPassed": all_hands_passed,
        "uCleftTopology": bool(
            any(hr.get("present", False) for hr in hand_reports.values())
            and all(
                hr.get("uCleftTopology", False)
                for hr in hand_reports.values()
                if hr.get("present", False)
            )
        ),
        "guidedPinCount": len(pins),
    }

    if include_masks:
        merged_masks = dict(hier_masks)
        merged_masks.update(part_masks)
        report["masks"] = merged_masks
        report["hierarchicalMasks"] = hier_masks

    return report


class SAM2LimbSeparator:
    """
    Stage 2 Semantic Limb Separator & No-Mitten-Hand Cleft Gate Controller (v3).
    """

    def __init__(self, use_gpu: bool = True) -> None:
        self.use_gpu = bool(use_gpu)
        self.has_sam2_cuda = _can_use_sam2_cuda(self.use_gpu)
        self.backend = "sam2.1-cuda" if self.has_sam2_cuda else "numpy-morphological"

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
        guided_hints: dict[str, Any] | None = None,
        route_result: Any = None,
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
            guided_hints=guided_hints,
            route_result=route_result,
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
    guided_hints: dict[str, Any] | None = None,
    route_result: Any = None,
) -> dict[str, Any]:
    """Top-level procedural helper for hierarchical 18+ part segmentation and hand cleft separation."""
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
        guided_hints=guided_hints,
        route_result=route_result,
    )

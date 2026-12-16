"""
KÂĞIT Studio — Stage 0: Deterministic CPU-Only Archetype Router (`archetype_router.py`).

Implements MASTER_BLUEPRINT.md §2 (reconciled with Skeptics S1-F1..S1-F10 & GAP-3):
  - CPU-only (`cv2.setNumThreads(1)`), `seed=0`, `< 50 ms` warm latency.
  - Pre-imports `skimage.morphology.skeletonize` at module load (pure-NumPy fallback).
  - Canonical scale normalization (`S_cls = 384`, `S_tiny = 128`), native pre-resize `x11`
    soft-alpha ratio, thin-stroke preserving downscale (`255` alpha boost, `L_min` pooling),
    and `INTER_NEAREST` tiny-sprite upscaling when `x11 < 0.10`.
  - Dual-mode foreground segmentation (`had_alpha`, dark-canvas/chalkboard `L_bg < 100 and f_sheet < 0.26`,
    wood-desk peel `f_sheet >= 0.26`, `tau_c`, `B_stroke` 5x5 high-pass >= 16.0, `MorphClose_{5x5}`,
    `area <= 2 px` speckle removal — NO `MorphOpen_{2x2}`).
  - `is_cropped_drawing` (`B_touch_bottom >= 0.30 or B_touch >= 0.14`) and `is_hollow_cartoon`
    (`(beta_1 >= 2 and f_hole >= 0.14) or (f_hole_body >= 0.10)`), filling `Omega_fill` before
    evaluating `x14_shift`, `x15`, and `rho_neck`.
  - Full 16-D feature vector (`x1..x16`) + widened `rho_neck` (`[0.16H, 0.48H]`).
  - `ArchetypeRouteResult` v2 + `classify_drawing_archetype(...)` with Levels 0..4,
    logistic sigmoid calibration, and hysteresis (`P_A < 0.65`, `P_prop < 0.70`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io
import math
import time
from typing import Any, Literal

import numpy as np

ROUTER_SEED: int = 0
S_CLS: int = 384
S_TINY: int = 128

try:
    import cv2  # type: ignore

    cv2.setNumThreads(1)
    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False

try:
    import scipy.ndimage  # type: ignore

    HAS_SCIPY = True
except ImportError:
    scipy = None  # type: ignore
    HAS_SCIPY = False

try:
    from skimage.morphology import skeletonize as _skimage_skeletonize  # type: ignore

    HAS_SKIMAGE = True
except ImportError:
    _skimage_skeletonize = None
    HAS_SKIMAGE = False

try:
    from PIL import Image  # type: ignore

    HAS_PIL = True
except ImportError:
    Image = None
    HAS_PIL = False

CanonicalRoute = Literal[
    "route_a_stick_line",
    "route_b_cartoon",
    "route_b_hollow",
    "route_b_prop",
    "route_c_creature",
]

RouteCode = Literal["A", "B", "B-Hollow", "B-Prop", "C"]

ROUTE_TO_CODE: dict[str, RouteCode] = {
    "route_a_stick_line": "A",
    "route_b_cartoon": "B",
    "route_b_hollow": "B-Hollow",
    "route_b_prop": "B-Prop",
    "route_c_creature": "C",
}


@dataclass(frozen=True)
class ArchetypeRouteResult:
    route: CanonicalRoute
    route_code: RouteCode
    confidence: float
    override_applied: bool
    hysteresis_fallback: str | None
    is_hollow_cartoon: bool
    is_cropped_drawing: bool
    has_head_accessory: bool
    prop_bridge_detected: bool
    needs_2d_face_swap: bool
    estimated_limb_runs: float
    had_transparent_alpha: bool
    canonical_size_wh: tuple[int, int]
    latency_ms: float
    features_16d: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["canonical_size_wh"] = list(self.canonical_size_wh)
        return raw


def _sigmoid(z: float) -> float:
    if z >= 40.0:
        return 1.0
    if z <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _decode_input_array(image: Any) -> np.ndarray:
    """Decodes ndarray / PIL.Image / bytes / None into uint8 HxWxC (C in {3, 4})."""
    if image is None:
        from .turnaround_generator import _generate_procedural_character_rgba

        return _generate_procedural_character_rgba(256, 320)

    if isinstance(image, (bytes, bytearray)):
        if not HAS_PIL or Image is None:
            raise ValueError("PIL is required to decode raw image bytes.")
        with Image.open(io.BytesIO(bytes(image))) as im:
            mode = im.mode
            if mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in im.info):
                return np.asarray(im.convert("RGBA"), dtype=np.uint8)
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    if HAS_PIL and Image is not None and isinstance(image, Image.Image):
        mode = image.mode
        if mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in image.info):
            return np.asarray(image.convert("RGBA"), dtype=np.uint8)
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            if arr.dtype == np.bool_ or float(np.max(arr)) <= 1.0:
                fg = (arr > 0).astype(np.uint8) * 255
            else:
                fg = np.clip(arr, 0, 255).astype(np.uint8)
            rgba = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
            rgba[..., 0] = fg
            rgba[..., 1] = fg
            rgba[..., 2] = fg
            rgba[..., 3] = fg
            return rgba
        if arr.ndim == 3:
            if arr.shape[2] == 1:
                return _decode_input_array(arr[:, :, 0])
            if arr.shape[2] in (3, 4):
                return np.clip(arr, 0, 255).astype(np.uint8)
        raise ValueError(f"Unsupported image array shape: {arr.shape}")

    raise ValueError(f"Unsupported image input type: {type(image).__name__}")


def _resize_array(arr: np.ndarray, size_wh: tuple[int, int], mode: str) -> np.ndarray:
    w_dst, h_dst = size_wh
    if arr.shape[1] == w_dst and arr.shape[0] == h_dst:
        return arr.copy()
    if HAS_CV2 and cv2 is not None:
        interp_map = {
            "nearest": cv2.INTER_NEAREST,
            "area": cv2.INTER_AREA,
            "linear": cv2.INTER_LINEAR,
        }
        return cv2.resize(arr, (w_dst, h_dst), interpolation=interp_map.get(mode, cv2.INTER_LINEAR))
    if HAS_PIL and Image is not None:
        resample_map = {
            "nearest": Image.Resampling.NEAREST,
            "area": Image.Resampling.BOX,
            "linear": Image.Resampling.BILINEAR,
        }
        return np.asarray(
            Image.fromarray(arr).resize((w_dst, h_dst), resample=resample_map.get(mode, Image.Resampling.BILINEAR)),
            dtype=arr.dtype,
        )
    ys = np.clip(np.round(np.linspace(0, arr.shape[0] - 1, h_dst)).astype(np.int32), 0, arr.shape[0] - 1)
    xs = np.clip(np.round(np.linspace(0, arr.shape[1] - 1, w_dst)).astype(np.int32), 0, arr.shape[1] - 1)
    return arr[ys[:, None], xs[None, :]].copy()


def _dilate_2x2_u8(arr: np.ndarray) -> np.ndarray:
    if HAS_CV2 and cv2 is not None:
        return cv2.dilate(arr, np.ones((2, 2), np.uint8), iterations=1)
    h, w = arr.shape[:2]
    padded = np.pad(arr, ((0, 1), (0, 1)), mode="edge")
    return np.maximum(
        np.maximum(padded[:h, :w], padded[:h, 1 : w + 1]),
        np.maximum(padded[1 : h + 1, :w], padded[1 : h + 1, 1 : w + 1]),
    )


def _erode_2x2_u8(arr: np.ndarray) -> np.ndarray:
    if HAS_CV2 and cv2 is not None:
        return cv2.erode(arr, np.ones((2, 2), np.uint8), iterations=1)
    h, w = arr.shape[:2]
    padded = np.pad(arr, ((0, 1), (0, 1)), mode="edge")
    return np.minimum(
        np.minimum(padded[:h, :w], padded[:h, 1 : w + 1]),
        np.minimum(padded[1 : h + 1, :w], padded[1 : h + 1, 1 : w + 1]),
    )


def _dilate_5x5_u8(arr: np.ndarray) -> np.ndarray:
    if HAS_CV2 and cv2 is not None:
        return cv2.dilate(arr, np.ones((5, 5), np.uint8), iterations=1)
    h, w = arr.shape[:2]
    padded = np.pad(arr, 2, mode="edge")
    out = padded[2 : 2 + h, 2 : 2 + w].copy()
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            out = np.maximum(out, padded[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w])
    return out


def _morph_close_5x5_bool(mask: np.ndarray) -> np.ndarray:
    u8 = mask.astype(np.uint8)
    if HAS_CV2 and cv2 is not None:
        return cv2.morphologyEx(u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    if HAS_SCIPY:
        return scipy.ndimage.binary_closing(mask, structure=np.ones((5, 5), dtype=bool)).astype(bool)
    h, w = mask.shape
    pad = np.pad(mask, 2, mode="constant", constant_values=False)
    dil = np.zeros((h, w), dtype=bool)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            dil |= pad[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]
    pad2 = np.pad(dil, 2, mode="constant", constant_values=True)
    ero = np.ones((h, w), dtype=bool)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            ero &= pad2[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]
    return ero


def _rgb_to_lab_cv_scale(rgb: np.ndarray) -> np.ndarray:
    """Converts uint8 RGB (HxWx3) to OpenCV LAB scale [0..255] float32 (a*, b* centered at 128)."""
    if HAS_CV2 and cv2 is not None:
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    s = rgb.astype(np.float32) / 255.0
    lin = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return np.stack(
        [
            np.clip(l_star * (255.0 / 100.0), 0.0, 255.0),
            np.clip(a_star + 128.0, 0.0, 255.0),
            np.clip(b_star + 128.0, 0.0, 255.0),
        ],
        axis=-1,
    ).astype(np.float32)


def _remove_small_speckles_8cc(mask: np.ndarray, max_area: int = 2) -> np.ndarray:
    """Removes tiny 8-connected speckles of area <= max_area without eroding 1-px lines."""
    if not np.any(mask):
        return mask
    if HAS_CV2 and cv2 is not None:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if num_labels <= 1:
            return mask
        areas = stats[:, cv2.CC_STAT_AREA]
        keep = np.zeros(num_labels, dtype=bool)
        keep[1:] = areas[1:] > max_area
        return keep[labels]
    if HAS_SCIPY:
        labels, num = scipy.ndimage.label(mask, structure=np.ones((3, 3), dtype=np.int32))
        if num <= 0:
            return mask
        counts = np.bincount(labels.ravel())
        keep = counts > max_area
        keep[0] = False
        return keep[labels]
    from .sam2_separator import connected_components_8

    labels, num = connected_components_8(mask)
    if num <= 0:
        return mask
    counts = np.bincount(labels.ravel())
    keep = counts > max_area
    keep[0] = False
    return keep[labels]


def _border_connected_4cc(mask: np.ndarray) -> np.ndarray:
    """Returns boolean mask of 4-connected pixels in `mask` reachable from image border."""
    h, w = mask.shape
    if not np.any(mask):
        return np.zeros((h, w), dtype=bool)
    if HAS_CV2 and cv2 is not None:
        num, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    elif HAS_SCIPY:
        labels, num = scipy.ndimage.label(mask, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32))
    else:
        padded = np.pad(mask, 1, mode="constant", constant_values=True)
        # Fallback simple flood queue from border
        vis = np.zeros((h, w), dtype=bool)
        from collections import deque

        dq: deque[tuple[int, int]] = deque()
        for x in range(w):
            if mask[0, x]:
                vis[0, x] = True
                dq.append((0, x))
            if mask[h - 1, x] and not vis[h - 1, x]:
                vis[h - 1, x] = True
                dq.append((h - 1, x))
        for y in range(1, h - 1):
            if mask[y, 0] and not vis[y, 0]:
                vis[y, 0] = True
                dq.append((y, 0))
            if mask[y, w - 1] and not vis[y, w - 1]:
                vis[y, w - 1] = True
                dq.append((y, w - 1))
        while dq:
            cy, cx = dq.popleft()
            if cy > 0 and mask[cy - 1, cx] and not vis[cy - 1, cx]:
                vis[cy - 1, cx] = True
                dq.append((cy - 1, cx))
            if cy + 1 < h and mask[cy + 1, cx] and not vis[cy + 1, cx]:
                vis[cy + 1, cx] = True
                dq.append((cy + 1, cx))
            if cx > 0 and mask[cy, cx - 1] and not vis[cy, cx - 1]:
                vis[cy, cx - 1] = True
                dq.append((cy, cx - 1))
            if cx + 1 < w and mask[cy, cx + 1] and not vis[cy, cx + 1]:
                vis[cy, cx + 1] = True
                dq.append((cy, cx + 1))
        return vis

    border_labels = np.unique(
        np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
    )
    border_labels = border_labels[border_labels > 0]
    if border_labels.size == 0:
        return np.zeros((h, w), dtype=bool)
    return np.isin(labels, border_labels)


def _detect_periodic_rules(
    l255: np.ndarray,
    c_dev: np.ndarray,
    tau_c: float,
    l_bg: float,
) -> np.ndarray:
    """Detects periodic notebook ruling lines outside 5x5 dilation of dark ink (L < 95)."""
    h, w = l255.shape
    rule_mask = np.zeros((h, w), dtype=bool)
    dark_dil = _dilate_5x5_u8((l255 < 95.0).astype(np.uint8) * 255) > 0

    # Candidate thin horizontal or vertical rule rows/cols: moderately darker than paper, low contrast
    cand = (~dark_dil) & (l255 >= 115.0) & (l255 <= l_bg - 8.0) & (c_dev <= max(tau_c, 28.0))
    if not np.any(cand):
        return rule_mask

    row_frac = np.mean(cand, axis=1)
    cand_rows = np.nonzero(row_frac > 0.45)[0]
    if cand_rows.size >= 3:
        diffs = np.diff(cand_rows)
        diffs = diffs[diffs >= 5]
        if diffs.size >= 2:
            med_gap = float(np.median(diffs))
            if med_gap >= 6.0:
                periodic = np.sum(np.abs(diffs - med_gap) <= max(2.5, 0.25 * med_gap)) >= max(2, int(0.6 * diffs.size))
                if periodic:
                    for r in cand_rows:
                        # Exclude adjacent dark strokes
                        rule_mask[r, :] |= cand[r, :]

    col_frac = np.mean(cand, axis=0)
    cand_cols = np.nonzero(col_frac > 0.45)[0]
    if cand_cols.size >= 3:
        diffs = np.diff(cand_cols)
        diffs = diffs[diffs >= 5]
        if diffs.size >= 2:
            med_gap = float(np.median(diffs))
            if med_gap >= 6.0:
                periodic = np.sum(np.abs(diffs - med_gap) <= max(2.5, 0.25 * med_gap)) >= max(2, int(0.6 * diffs.size))
                if periodic:
                    for c in cand_cols:
                        rule_mask[:, c] |= cand[:, c]

    return rule_mask & (~dark_dil)


def _compute_edt(mask: np.ndarray) -> np.ndarray:
    if HAS_CV2 and cv2 is not None:
        return cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    if HAS_SCIPY:
        return scipy.ndimage.distance_transform_edt(mask).astype(np.float32)
    from .turnaround_generator import _compute_exact_edt

    return _compute_exact_edt(mask)


def _skeletonize_fast(mask: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    if HAS_SKIMAGE and _skimage_skeletonize is not None:
        return _skimage_skeletonize(mask.astype(bool)).astype(bool)
    from .sam2_separator import zhang_suen_skeletonize

    return zhang_suen_skeletonize(mask)


def _count_8_neighbors(skel: np.ndarray) -> np.ndarray:
    u = skel.astype(np.uint8)
    p = np.pad(u, 1, mode="constant", constant_values=0)
    return (
        p[:-2, :-2]
        + p[:-2, 1:-1]
        + p[:-2, 2:]
        + p[1:-1, :-2]
        + p[1:-1, 2:]
        + p[2:, :-2]
        + p[2:, 1:-1]
        + p[2:, 2:]
    )


def _prune_thick_core_spurs(skel: np.ndarray, edt: np.ndarray, steps: int = 5) -> np.ndarray:
    """5-step thick-core (D > 4) spur peel preserving thin-stroke endpoints."""
    cur = skel.copy()
    thick_core = edt > 4.0
    for _ in range(steps):
        if not np.any(cur):
            break
        deg = _count_8_neighbors(cur)
        ep = cur & (deg == 1) & thick_core
        if not np.any(ep):
            break
        cur &= ~ep
    return cur


def _cc8_count(mask: np.ndarray, min_area: int = 1) -> int:
    if not np.any(mask):
        return 0
    if HAS_CV2 and cv2 is not None:
        num, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if num <= 1:
            return 0
        if min_area <= 1:
            return int(num - 1)
        return int(np.sum(stats[1:, cv2.CC_STAT_AREA] >= min_area))
    if HAS_SCIPY:
        labels, num = scipy.ndimage.label(mask, structure=np.ones((3, 3), dtype=np.int32))
        if min_area <= 1 or num <= 0:
            return int(num)
        counts = np.bincount(labels.ravel())[1:]
        return int(np.sum(counts >= min_area))
    from .sam2_separator import connected_components_8

    labels, num = connected_components_8(mask)
    if min_area <= 1 or num <= 0:
        return int(num)
    counts = np.bincount(labels.ravel())[1:]
    return int(np.sum(counts >= min_area))


def _row_run_counts(mask: np.ndarray) -> np.ndarray:
    """Vectorized horizontal foreground run count per row."""
    h, w = mask.shape
    if w == 0:
        return np.zeros((h,), dtype=np.float32)
    padded = np.zeros((h, w + 1), dtype=np.uint8)
    padded[:, 1:] = mask.astype(np.uint8)
    starts = (padded[:, 1:] == 1) & (padded[:, :-1] == 0)
    return np.sum(starts, axis=1).astype(np.float32)


def _row_widths(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    widths = np.zeros((h,), dtype=np.float32)
    any_row = np.any(mask, axis=1)
    if not np.any(any_row):
        return widths
    first = np.argmax(mask, axis=1)
    last = w - 1 - np.argmax(mask[:, ::-1], axis=1)
    widths[any_row] = (last[any_row] - first[any_row] + 1).astype(np.float32)
    return widths


def _normalize_and_segment(
    arr0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, float, tuple[int, int]]:
    """
    Runs §2.1 Canonical Scale Normalization and §2.2 Dual-Mode Foreground Segmentation.
    Returns: (rgb_cls, lab_cls, fg_mask, had_alpha, x11_native, (W_cls, H_cls))
    """
    h0, w0, c0 = arr0.shape
    m0 = max(w0, h0)
    if m0 > S_CLS:
        s = float(S_CLS) / float(m0)
    elif m0 < S_TINY:
        s = float(S_TINY) / float(m0)
    else:
        s = 1.0
    w_cls = max(16, int(round(w0 * s)))
    h_cls = max(16, int(round(h0 * s)))

    had_alpha = False
    x11 = 0.0
    if c0 == 4:
        alpha0 = arr0[:, :, 3]
        border_alpha = np.concatenate([alpha0[0, :], alpha0[-1, :], alpha0[:, 0], alpha0[:, -1]])
        if float(np.mean(border_alpha < 128)) > 0.25:
            had_alpha = True
            fg0 = alpha0 > 16
            if np.any(fg0):
                fg_a = alpha0[fg0]
                x11 = float(np.mean((fg_a > 16) & (fg_a < 245)))

    rgb0 = arr0[:, :, :3]
    l_pool_u8: np.ndarray | None = None

    if s < 0.65:
        if had_alpha:
            alpha0 = arr0[:, :, 3]
            alpha_area = _resize_array(alpha0, (w_cls, h_cls), "area")
            dil_a0 = _dilate_2x2_u8(alpha0)
            alpha_boost = (_resize_array(dil_a0, (w_cls, h_cls), "nearest") > 16).astype(np.uint8) * 255
            alpha_cls = np.maximum(alpha_area, alpha_boost)
            rgb_area = _resize_array(rgb0, (w_cls, h_cls), "area")
            rgb_near = _resize_array(rgb0, (w_cls, h_cls), "nearest")
            boosted_only = (alpha_boost > 0) & (alpha_area <= 16)
            rgb_cls = np.where(boosted_only[:, :, None], rgb_near, rgb_area)
        else:
            rgb_cls = _resize_array(rgb0, (w_cls, h_cls), "area")
            l0_u8 = np.clip(
                np.round(0.299 * rgb0[..., 0] + 0.587 * rgb0[..., 1] + 0.114 * rgb0[..., 2]), 0, 255
            ).astype(np.uint8)
            l_area = _resize_array(l0_u8, (w_cls, h_cls), "area")
            l_erode = _resize_array(_erode_2x2_u8(l0_u8), (w_cls, h_cls), "nearest")
            l_pool_u8 = np.minimum(l_area, l_erode)
            # Propagate thin dark strokes back into rgb_cls when min-pool captures a thin stroke
            thin_hit = (l_pool_u8 + 8) < l_area
            if np.any(thin_hit):
                rgb_er = _resize_array(_erode_2x2_u8(rgb0), (w_cls, h_cls), "nearest")
                rgb_cls = np.where(thin_hit[:, :, None], rgb_er, rgb_cls)
            alpha_cls = None
    elif s > 1.0:
        interp = "nearest" if x11 < 0.10 else "linear"
        rgb_cls = _resize_array(rgb0, (w_cls, h_cls), interp)
        alpha_cls = _resize_array(arr0[:, :, 3], (w_cls, h_cls), interp) if had_alpha else None
    else:
        if s < 1.0:
            rgb_cls = _resize_array(rgb0, (w_cls, h_cls), "area")
            alpha_cls = _resize_array(arr0[:, :, 3], (w_cls, h_cls), "area") if had_alpha else None
        else:
            rgb_cls = rgb0.copy()
            alpha_cls = arr0[:, :, 3].copy() if had_alpha else None

    lab_cls = _rgb_to_lab_cv_scale(rgb_cls)

    if had_alpha and alpha_cls is not None:
        fg_mask = alpha_cls > 16
        return rgb_cls, lab_cls, fg_mask, True, x11, (w_cls, h_cls)

    # Opaque paper / dark-canvas / wood-desk segmentation
    r_f = rgb_cls[:, :, 0].astype(np.float32)
    g_f = rgb_cls[:, :, 1].astype(np.float32)
    b_f = rgb_cls[:, :, 2].astype(np.float32)
    l255 = (
        l_pool_u8.astype(np.float32)
        if l_pool_u8 is not None
        else (0.299 * r_f + 0.587 * g_f + 0.114 * b_f)
    )
    sat = np.maximum(np.maximum(r_f, g_f), b_f) - np.minimum(np.minimum(r_f, g_f), b_f)

    # Border background median
    top_bot_rgb = np.concatenate([rgb_cls[:2, :, :].reshape(-1, 3), rgb_cls[-2:, :, :].reshape(-1, 3)], axis=0)
    lr_rgb = np.concatenate([rgb_cls[2:-2, :2, :].reshape(-1, 3), rgb_cls[2:-2, -2:, :].reshape(-1, 3)], axis=0)
    border_rgb = np.concatenate([top_bot_rgb, lr_rgb], axis=0).astype(np.float32)
    border_lab = np.concatenate(
        [
            lab_cls[:2, :, :].reshape(-1, 3),
            lab_cls[-2:, :, :].reshape(-1, 3),
            lab_cls[2:-2, :2, :].reshape(-1, 3),
            lab_cls[2:-2, -2:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    border_l255 = np.concatenate(
        [l255[:2, :].ravel(), l255[-2:, :].ravel(), l255[2:-2, :2].ravel(), l255[2:-2, -2:].ravel()]
    )
    border_sat = np.concatenate(
        [sat[:2, :].ravel(), sat[-2:, :].ravel(), sat[2:-2, :2].ravel(), sat[2:-2, -2:].ravel()]
    )

    b_bg_rgb = np.median(border_rgb, axis=0)
    b_bg_lab = np.median(border_lab, axis=0)
    l_bg = float(np.median(border_l255))
    s_bg = float(np.median(border_sat))

    # Inner 76% box white paper fraction
    iy0 = max(0, int(round(0.12 * h_cls)))
    iy1 = min(h_cls, max(iy0 + 1, int(round(0.88 * h_cls))))
    ix0 = max(0, int(round(0.12 * w_cls)))
    ix1 = min(w_cls, max(ix0 + 1, int(round(0.88 * w_cls))))
    f_sheet = float(np.mean((l255[iy0:iy1, ix0:ix1] >= 165.0) & (sat[iy0:iy1, ix0:ix1] <= 46.0)))

    dL = (lab_cls[:, :, 0] - b_bg_lab[0]) * (100.0 / 255.0)
    da = lab_cls[:, :, 1] - b_bg_lab[1]
    db = lab_cls[:, :, 2] - b_bg_lab[2]
    delta_e_bg = np.sqrt(dL * dL + da * da + db * db)

    # Case A: Dark-canvas / chalkboard mode
    if l_bg < 100.0 and f_sheet < 0.26:
        fg_mask = (delta_e_bg > 28.0) | (np.abs(l255 - l_bg) > 24.0)
        fg_mask = _remove_small_speckles_8cc(fg_mask, max_area=2)
        return rgb_cls, lab_cls, fg_mask, False, x11, (w_cls, h_cls)

    # Case B: Wood-desk frame peel
    m_desk = np.zeros((h_cls, w_cls), dtype=bool)
    if (l_bg < 122.0 or s_bg > 60.0) and f_sheet >= 0.26:
        desk_cand = (delta_e_bg <= 30.0) & ~((l255 >= 156.0) & (sat <= 48.0))
        m_desk = _border_connected_4cc(desk_cand)
        inner_paper = (~m_desk) & (l255 >= 160.0)
        if np.count_nonzero(inner_paper) >= 16:
            b_bg_rgb = np.median(rgb_cls[inner_paper].astype(np.float32), axis=0)
            b_bg_lab = np.median(lab_cls[inner_paper], axis=0)
            l_bg = float(np.median(l255[inner_paper]))
            s_bg = float(np.median(sat[inner_paper]))

    # Paper illumination ceiling L_ceil
    l_small = _resize_array(np.clip(l255, 0, 255).astype(np.uint8), (24, 24), "area")
    l_small_dil = _dilate_5x5_u8(l_small)
    if HAS_CV2 and cv2 is not None:
        l_small_blur = cv2.GaussianBlur(l_small_dil.astype(np.float32), (5, 5), 1.2)
    else:
        l_small_blur = l_small_dil.astype(np.float32)
    l_ceil = _resize_array(l_small_blur, (w_cls, h_cls), "linear").astype(np.float32)
    l_ceil = np.maximum(l_ceil, max(110.0, 0.65 * l_bg))

    c_dev = np.sqrt((lab_cls[:, :, 1] - b_bg_lab[1]) ** 2 + (lab_cls[:, :, 2] - b_bg_lab[2]) ** 2)
    tau_c = min(20.0, max(14.0, 0.45 * s_bg + 10.0))

    l255_dil5 = _dilate_5x5_u8(np.clip(l255, 0, 255).astype(np.uint8)).astype(np.float32)
    b_stroke = (l255_dil5 - l255) >= 16.0
    raw_barrier = (l255 < 95.0) | b_stroke | (c_dev > tau_c)
    ink_barrier = _morph_close_5x5_bool(raw_barrier)

    r_rule = _detect_periodic_rules(l255, c_dev, tau_c, l_bg)
    p_paper = (((l255 / np.maximum(1.0, l_ceil)) >= 0.86) & (c_dev <= tau_c) & (~ink_barrier)) | r_rule | m_desk
    l_border = _border_connected_4cc(p_paper)
    fg_filled = _remove_small_speckles_8cc(~l_border, max_area=2)
    fg_strokes = _remove_small_speckles_8cc((~p_paper) & (~l_border), max_area=2)

    # Decide between unfilled stroke mask (stick / hollow coloring book) and filled interior mask
    # (cartoon with white shirt/eyes) using enclosed paper pockets `fg_filled & ~fg_strokes`.
    if np.any(fg_strokes):
        ys_s, xs_s = np.nonzero(fg_strokes)
        sy0, sy1 = int(ys_s.min()), int(ys_s.max())
        sx0, sx1 = int(xs_s.min()), int(xs_s.max())
        sw_t = max(1, sx1 - sx0 + 1)
        sh_t = max(1, sy1 - sy0 + 1)
        s_crop = fg_strokes[sy0 : sy1 + 1, sx0 : sx1 + 1]
        x1_s = float(np.count_nonzero(s_crop)) / float(sw_t * sh_t)
        edt_s = _compute_edt(np.pad(s_crop, 1, mode="constant", constant_values=False))[1:-1, 1:-1]
        skel_s = _skeletonize_fast(s_crop)
        x6_s = float(np.mean((edt_s[skel_s] / float(sh_t)) < 0.025)) if np.any(skel_s) else 0.0

        # Check enclosed paper pockets inside fg_filled
        pockets = fg_filled[sy0 : sy1 + 1, sx0 : sx1 + 1] & (~s_crop)
        pocket_areas: list[int] = []
        pocket_ys: list[float] = []
        if np.any(pockets):
            if HAS_CV2 and cv2 is not None:
                n_p, p_lbl, p_st, p_cnt = cv2.connectedComponentsWithStats(pockets.astype(np.uint8), connectivity=4)
                for cid in range(1, n_p):
                    ar = int(p_st[cid, cv2.CC_STAT_AREA])
                    if ar >= 9:
                        pocket_areas.append(ar)
                        pocket_ys.append(float(p_cnt[cid, 1]))
            elif HAS_SCIPY:
                p_lbl, n_p = scipy.ndimage.label(pockets, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32))
                for cid in range(1, n_p + 1):
                    pys, _ = np.nonzero(p_lbl == cid)
                    if pys.size >= 9:
                        pocket_areas.append(int(pys.size))
                        pocket_ys.append(float(pys.mean()))
        f_h = float(sum(pocket_areas)) / float(max(1, sw_t * sh_t))
        f_hb = float(sum(a for a, cy in zip(pocket_areas, pocket_ys) if cy > 0.35 * float(sh_t))) / float(
            max(1, sw_t * sh_t)
        )
        is_hol_preview = (len(pocket_areas) >= 2 and f_h >= 0.14) or (f_hb >= 0.10)
        is_stick_preview = (not is_hol_preview) and (x1_s < 0.24 and x6_s >= 0.68)
        fg_mask = fg_strokes if (is_hol_preview or is_stick_preview) else fg_filled
    else:
        fg_mask = fg_filled

    return rgb_cls, lab_cls, fg_mask, False, x11, (w_cls, h_cls)


def _compute_16d_features_and_gates(
    rgb_cls: np.ndarray,
    lab_cls: np.ndarray,
    fg_mask: np.ndarray,
    x11_native: float,
) -> dict[str, Any]:
    h_cls, w_cls = fg_mask.shape
    ys, xs = np.nonzero(fg_mask)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    w_tight = max(1, x_max - x_min + 1)
    h_tight = max(1, y_max - y_min + 1)

    # Border-touch metrics
    b2_mask = fg_mask.copy()
    if h_cls > 4 and w_cls > 4:
        b2_mask[2:-2, 2:-2] = False
    b_touch = float(np.count_nonzero(b2_mask)) / float(max(1, 2 * (w_tight + h_tight)))
    if y_max >= h_cls - 2:
        b_touch_bottom = float(np.count_nonzero(fg_mask[h_cls - 1, x_min : x_max + 1])) / float(w_tight)
    else:
        b_touch_bottom = 0.0
    is_cropped_drawing = (b_touch_bottom >= 0.30) or (b_touch >= 0.14)

    fg_crop = fg_mask[y_min : y_max + 1, x_min : x_max + 1]
    pad = 4
    fg_pad = np.pad(fg_crop, pad, mode="constant", constant_values=False)

    # Enclosed 4-CC holes {H_j} inside padded tight crop
    bg_pad = ~fg_pad
    if HAS_CV2 and cv2 is not None:
        num_h, h_labels, h_stats, h_cents = cv2.connectedComponentsWithStats(
            bg_pad.astype(np.uint8), connectivity=4
        )
        ext_label = int(h_labels[0, 0])
        b_ext = h_labels == ext_label
        hole_areas: list[int] = []
        hole_cents_y: list[float] = []
        for cid in range(1, num_h):
            if cid == ext_label:
                continue
            area = int(h_stats[cid, cv2.CC_STAT_AREA])
            if area < 9:
                continue
            # Exclude if touching padded border (already exterior, but double-check)
            left = int(h_stats[cid, cv2.CC_STAT_LEFT])
            top = int(h_stats[cid, cv2.CC_STAT_TOP])
            right = left + int(h_stats[cid, cv2.CC_STAT_WIDTH])
            bot = top + int(h_stats[cid, cv2.CC_STAT_HEIGHT])
            if left <= pad and x_min <= 1:
                continue
            if right >= pad + w_tight and x_max >= w_cls - 2:
                continue
            if top <= pad and y_min <= 1:
                continue
            if bot >= pad + h_tight and y_max >= h_cls - 2:
                continue
            hole_areas.append(area)
            hole_cents_y.append(float(h_cents[cid, 1]) - pad)
    else:
        b_ext = _border_connected_4cc(bg_pad)
        enclosed = bg_pad & (~b_ext)
        hole_areas = []
        hole_cents_y = []
        if np.any(enclosed):
            if HAS_SCIPY:
                h_labels, num_h = scipy.ndimage.label(
                    enclosed, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
                )
            else:
                from .sam2_separator import connected_components_8

                h_labels, num_h = connected_components_8(enclosed)
            for cid in range(1, num_h + 1):
                hys, hxs = np.nonzero(h_labels == cid)
                if hys.size < 9:
                    continue
                if hxs.min() <= pad and x_min <= 1:
                    continue
                if hxs.max() >= pad + w_tight - 1 and x_max >= w_cls - 2:
                    continue
                if hys.min() <= pad and y_min <= 1:
                    continue
                if hys.max() >= pad + h_tight - 1 and y_max >= h_cls - 2:
                    continue
                hole_areas.append(int(hys.size))
                hole_cents_y.append(float(hys.mean()) - pad)

    beta_1 = len(hole_areas)
    tight_area = float(w_tight * h_tight)
    f_hole = float(sum(hole_areas)) / max(1.0, tight_area)
    f_hole_body = float(
        sum(a for a, cy in zip(hole_areas, hole_cents_y) if cy > 0.35 * float(h_tight))
    ) / max(1.0, tight_area)
    is_hollow_cartoon = (beta_1 >= 2 and f_hole >= 0.14) or (f_hole_body >= 0.10)

    # Fill Omega_fill before x14_shift / x15 / rho_neck when is_hollow_cartoon
    if is_hollow_cartoon:
        omega_eval = (~b_ext[pad:-pad, pad:-pad]).copy()
    else:
        omega_eval = fg_crop.copy()

    # Virtual border cap for cropped drawings when computing rho_neck and R_bot
    omega_closed = omega_eval.copy()
    if is_cropped_drawing:
        if y_max >= h_cls - 2:
            bot_cols = np.nonzero(omega_closed[-1, :])[0]
            if bot_cols.size >= 2:
                omega_closed[-1, int(bot_cols.min()) : int(bot_cols.max()) + 1] = True
        if y_min <= 1:
            top_cols = np.nonzero(omega_closed[0, :])[0]
            if top_cols.size >= 2:
                omega_closed[0, int(top_cols.min()) : int(top_cols.max()) + 1] = True
        if x_min <= 1:
            left_rows = np.nonzero(omega_closed[:, 0])[0]
            if left_rows.size >= 2:
                omega_closed[int(left_rows.min()) : int(left_rows.max()) + 1, 0] = True
        if x_max >= w_cls - 2:
            right_rows = np.nonzero(omega_closed[:, -1])[0]
            if right_rows.size >= 2:
                omega_closed[int(right_rows.min()) : int(right_rows.max()) + 1, -1] = True
        if is_hollow_cartoon:
            omega_closed = ~_border_connected_4cc(~np.pad(omega_closed, 1, mode="constant", constant_values=False))[1:-1, 1:-1]

    # EDT & Skeleton on fg_crop (1px False border so canvas edges don't fake infinite thickness)
    edt = _compute_edt(np.pad(fg_crop, 1, mode="constant", constant_values=False))[1:-1, 1:-1]
    skel = _skeletonize_fast(fg_crop)
    skel_pruned = _prune_thick_core_spurs(skel, edt, steps=5)
    if not np.any(skel_pruned):
        skel_pruned = skel

    fg_area = float(np.count_nonzero(fg_crop))
    x1 = fg_area / max(1.0, tight_area)
    x2 = float(np.count_nonzero(fg_mask)) / float(max(1, w_cls * h_cls))
    x3 = float(w_tight) / float(h_tight)

    if np.any(skel_pruned):
        x4_skel = float(np.median(edt[skel_pruned])) / float(h_tight)
    elif np.any(skel):
        x4_skel = float(np.median(edt[skel])) / float(h_tight)
    else:
        x4_skel = float(np.median(edt[fg_crop])) / float(h_tight)

    edt_fg = edt[fg_crop]
    q90 = float(np.percentile(edt_fg, 90))
    q10 = float(np.percentile(edt_fg, 10))
    x5 = q90 / max(1.0, q10)

    if np.any(skel):
        x6 = float(np.mean((edt[skel] / float(h_tight)) < 0.025))
    else:
        x6 = 0.0

    deg8 = _count_8_neighbors(skel_pruned)
    x7 = float(np.count_nonzero(skel_pruned & (deg8 == 1)))
    x8 = float(_cc8_count(skel_pruned & (deg8 >= 3)))

    # x9: 16^3 quantized CIE Lab Shannon entropy over Omega_fg
    fg_lab = lab_cls[fg_mask]
    q_l = np.clip((fg_lab[:, 0] * (16.0 / 256.0)).astype(np.int32), 0, 15)
    q_a = np.clip((fg_lab[:, 1] * (16.0 / 256.0)).astype(np.int32), 0, 15)
    q_b = np.clip((fg_lab[:, 2] * (16.0 / 256.0)).astype(np.int32), 0, 15)
    bins = (q_l << 8) | (q_a << 4) | q_b
    counts = np.bincount(bins)
    counts = counts[counts > 0].astype(np.float64)
    probs = counts / max(1.0, float(counts.sum()))
    x9 = float(-np.sum(probs * np.log2(probs + 1e-12)))

    # x10: Normalized Sobel(L* in [0,100]) / 8.0 inside Omega_int
    l_true = lab_cls[y_min : y_max + 1, x_min : x_max + 1, 0] * (100.0 / 255.0)
    if HAS_CV2 and cv2 is not None:
        gx = cv2.Sobel(l_true, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(l_true, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    else:
        lp = np.pad(l_true, 1, mode="edge")
        gx = ((lp[:-2, 2:] + 2.0 * lp[1:-1, 2:] + lp[2:, 2:]) - (lp[:-2, :-2] + 2.0 * lp[1:-1, :-2] + lp[2:, :-2])) / 8.0
        gy = ((lp[2:, :-2] + 2.0 * lp[2:, 1:-1] + lp[2:, 2:]) - (lp[:-2, :-2] + 2.0 * lp[:-2, 1:-1] + lp[:-2, 2:])) / 8.0
    grad_mag = np.hypot(gx, gy)
    omega_int = fg_crop & (edt >= 1.5)
    if int(np.count_nonzero(omega_int)) < 8:
        omega_int = fg_crop
    gm_int = grad_mag[omega_int]
    x10 = float(np.mean((gm_int >= 0.4) & (gm_int <= 6.0))) if gm_int.size > 0 else 0.0

    x11 = float(x11_native)
    min_comp_area = max(4, int(0.001 * float(np.count_nonzero(fg_mask))))
    x12 = float(_cc8_count(fg_mask, min_area=min_comp_area))
    x13 = float(beta_1)

    # x14_shift: shift-tolerant median mirror IoU on Omega_eval
    _, eval_xs = np.nonzero(omega_eval)
    x_med = int(round(float(np.median(eval_xs)))) if eval_xs.size > 0 else (w_tight // 2)
    max_shift = int(round(0.12 * w_tight))
    best_iou = 0.0
    step_d = 1 if max_shift <= 16 else max(1, max_shift // 12)
    eval_area = int(np.count_nonzero(omega_eval))
    for delta in range(-max_shift, max_shift + 1, step_d):
        axis_x = x_med + delta
        x_lo = max(0, 2 * axis_x - (w_tight - 1))
        x_hi = min(w_tight - 1, 2 * axis_x)
        if x_hi < x_lo:
            continue
        s_lo = 2 * axis_x - x_hi
        s_hi = 2 * axis_x - x_lo
        inter = int(np.count_nonzero(omega_eval[:, x_lo : x_hi + 1] & omega_eval[:, s_lo : s_hi + 1][:, ::-1]))
        # Mirror has identical area to source slice omega_eval[:, s_lo : s_hi + 1]
        mir_area = int(np.count_nonzero(omega_eval[:, s_lo : s_hi + 1]))
        union = eval_area + mir_area - inter
        if union > 0:
            iou = float(inter) / float(union)
            if iou > best_iou:
                best_iou = iou
    x14_shift = best_iou

    # x15: Reeb limb run multiplicity across [0.62H, 0.90H] and [0.30H, 0.55H]
    runs = _row_run_counts(omega_closed)
    bot_y0 = max(0, int(math.floor(0.62 * h_tight)))
    bot_y1 = min(h_tight, max(bot_y0 + 1, int(math.ceil(0.90 * h_tight))))
    mid_y0 = max(0, int(math.floor(0.30 * h_tight)))
    mid_y1 = min(h_tight, max(mid_y0 + 1, int(math.ceil(0.55 * h_tight))))
    r_bot = float(np.mean(runs[bot_y0:bot_y1])) if bot_y1 > bot_y0 else 0.0
    r_mid = float(np.mean(runs[mid_y0:mid_y1])) if mid_y1 > mid_y0 else 0.0
    x15 = max(r_bot, r_mid)

    # x16: Prop bridge score
    has_low_hole = any(cy > 0.40 * float(h_tight) for cy in hole_cents_y)
    low_y0 = int(math.floor(0.40 * h_tight))
    s_thin_low = 0
    if low_y0 < h_tight and np.any(skel[low_y0:, :]):
        s_thin_low = int(np.count_nonzero(skel[low_y0:, :] & ((edt[low_y0:, :] / float(h_tight)) < 0.025)))
    x16 = min(1.0, 0.5 * (1.0 if has_low_hole else 0.0) + 0.5 * min(1.0, float(s_thin_low) / max(1.0, 0.5 * float(h_tight))))

    # Widened neck-pinch ratio rho_neck in [0.16H, 0.48H] vs [0.50H, 0.85H]
    widths = _row_widths(omega_closed)
    ny0 = max(0, int(math.floor(0.16 * h_tight)))
    ny1 = min(h_tight, max(ny0 + 1, int(math.ceil(0.48 * h_tight))))
    by0 = max(0, int(math.floor(0.50 * h_tight)))
    by1 = min(h_tight, max(by0 + 1, int(math.ceil(0.85 * h_tight))))
    neck_w_vals = widths[ny0:ny1]
    neck_pos = neck_w_vals[neck_w_vals > 0]
    min_neck = float(np.min(neck_pos)) if neck_pos.size > 0 else 0.0
    body_w_vals = widths[by0:by1]
    max_body = float(np.max(body_w_vals)) if body_w_vals.size > 0 else 1.0
    rho_neck = min_neck / max(1.0, max_body)

    features = {
        "x1": round(x1, 6),
        "x2": round(x2, 6),
        "x3": round(x3, 6),
        "x4_skel": round(x4_skel, 6),
        "x5": round(x5, 6),
        "x6": round(x6, 6),
        "x7": round(x7, 6),
        "x8": round(x8, 6),
        "x9": round(x9, 6),
        "x10": round(x10, 6),
        "x11": round(x11, 6),
        "x12": round(x12, 6),
        "x13": round(x13, 6),
        "x14_shift": round(x14_shift, 6),
        "x15": round(x15, 6),
        "x16": round(x16, 6),
        "rho_neck": round(rho_neck, 6),
        "B_touch": round(b_touch, 6),
        "B_touch_bottom": round(b_touch_bottom, 6),
        "f_hole": round(f_hole, 6),
        "f_hole_body": round(f_hole_body, 6),
        "R_bot": round(r_bot, 6),
        "R_mid": round(r_mid, 6),
    }

    return {
        "features": features,
        "x1": x1,
        "x2": x2,
        "x3": x3,
        "x4_skel": x4_skel,
        "x5": x5,
        "x6": x6,
        "x7": x7,
        "x8": x8,
        "x9": x9,
        "x10": x10,
        "x11": x11,
        "x12": x12,
        "x13": x13,
        "x14_shift": x14_shift,
        "x15": x15,
        "x16": x16,
        "rho_neck": rho_neck,
        "r_bot": r_bot,
        "r_mid": r_mid,
        "b_touch": b_touch,
        "b_touch_bottom": b_touch_bottom,
        "is_cropped_drawing": is_cropped_drawing,
        "is_hollow_cartoon": is_hollow_cartoon,
        "has_head_accessory": bool(x5 >= 6.0 and x12 >= 2.0),
    }


def classify_drawing_archetype(
    image: Any,
    asset_type: str | None = None,
    style_hint: str | None = None,
    face_present: bool | None = None,
) -> ArchetypeRouteResult:
    """
    Deterministic CPU-only drawing archetype classifier (`< 50 ms` warm).
    Executes Levels 0..4 with logistic sigmoid calibration and safe hysteresis fallbacks.
    """
    t0 = time.perf_counter()
    arr0 = _decode_input_array(image)
    h0, w0 = arr0.shape[:2]
    rgb_cls, lab_cls, fg_mask, had_alpha, x11_native, canonical_wh = _normalize_and_segment(arr0)

    if int(np.count_nonzero(fg_mask)) < 4:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return ArchetypeRouteResult(
            route="route_b_cartoon",
            route_code="B",
            confidence=0.5,
            override_applied=False,
            hysteresis_fallback="empty_fg_fallback_to_B",
            is_hollow_cartoon=False,
            is_cropped_drawing=False,
            has_head_accessory=False,
            prop_bridge_detected=False,
            needs_2d_face_swap=False,
            estimated_limb_runs=1.0,
            had_transparent_alpha=had_alpha,
            canonical_size_wh=canonical_wh,
            latency_ms=latency_ms,
            features_16d={f"x{i}": 0.0 for i in range(1, 17)},
        )

    m = _compute_16d_features_and_gates(rgb_cls, lab_cls, fg_mask, x11_native)
    x1 = m["x1"]
    x3 = m["x3"]
    x4_skel = m["x4_skel"]
    x6 = m["x6"]
    x7 = m["x7"]
    x8 = m["x8"]
    x9 = m["x9"]
    x10 = m["x10"]
    x11 = m["x11"]
    x14_shift = m["x14_shift"]
    x15 = m["x15"]
    x16 = m["x16"]
    rho_neck = m["rho_neck"]
    r_bot = m["r_bot"]
    r_mid = m["r_mid"]
    b_touch = m["b_touch"]
    b_touch_bottom = m["b_touch_bottom"]
    is_cropped = m["is_cropped_drawing"]
    is_hollow = m["is_hollow_cartoon"]
    has_head_acc = m["has_head_accessory"]

    prop_bridge_detected = bool(x16 >= 0.25)
    norm_asset = asset_type.strip().lower() if isinstance(asset_type, str) and asset_type.strip() else None
    is_faceless = (face_present is False) or (
        isinstance(style_hint, str) and "faceless" in style_hint.strip().lower()
    )

    override_applied = False
    hysteresis_fallback: str | None = None
    route: CanonicalRoute
    confidence: float

    # Level 0: Explicit assetType override
    if norm_asset in ("prop", "stick_figure", "creature"):
        override_applied = True
        if norm_asset == "prop":
            route = "route_b_prop"
        elif norm_asset == "stick_figure":
            route = "route_a_stick_line"
        else:
            route = "route_c_creature"
        confidence = 1.0
    else:
        # Level 1: route_a_stick_line
        level1_cropped_ok = (not is_cropped) or (x6 >= 0.80 and x1 < 0.24)
        level1_cond = (
            (not is_hollow)
            and level1_cropped_ok
            and (
                (x1 < 0.24 and x4_skel < 0.020 and x9 < 2.20)
                or (x6 >= 0.68 and x1 < 0.24 and x9 < 2.20)
                or (x6 >= 0.80 and x1 < 0.26)
            )
        )
        if level1_cond:
            m_a = max((0.24 - x1) / 0.08, (0.020 - x4_skel) / 0.008, (x6 - 0.68) / 0.15)
            p_a = _sigmoid(3.0 * m_a)
            if p_a < 0.65:
                route = "route_b_cartoon"
                confidence = round(1.0 - p_a, 6)
                hysteresis_fallback = "borderline_stick_escalated_to_B"
            else:
                route = "route_a_stick_line"
                confidence = round(p_a, 6)
        else:
            # Level 2: route_b_prop (suppressed when asset_type == "character")
            level2_cond = (
                (norm_asset != "character")
                and (not is_hollow)
                and (not is_cropped)
                and (r_bot <= 1.15 and r_mid <= 1.15)
                and (x7 <= 4.0 and x8 <= 4.0 and x11 < 0.50)
                and (b_touch < 0.14 and b_touch_bottom < 0.30)
                and (not (rho_neck < 0.45 and x1 > 0.50))
                and (x1 > 0.24 or x3 < 0.38 or max(w0, h0) <= 64)
            )
            if level2_cond:
                m_prop = min((1.15 - x15) / 0.20, (0.30 - b_touch) / 0.15)
                p_prop = _sigmoid(3.0 * m_prop)
                if p_prop < 0.70 or int(round(x8)) in (3, 4):
                    route = "route_b_cartoon"
                    confidence = round(max(0.5, 1.0 - p_prop), 6)
                    hysteresis_fallback = "borderline_prop_escalated_to_B"
                else:
                    route = "route_b_prop"
                    confidence = round(p_prop, 6)
            else:
                # Level 3: route_c_creature
                level3_cond = (
                    (x15 >= 3.25)
                    or (3.05 <= x15 < 3.25 and x16 < 0.25)
                    or (x14_shift < 0.52 and (x15 >= 2.50 or x3 >= 0.85))
                    or (x10 >= 0.40 and x14_shift < 0.60)
                )
                if level3_cond:
                    m_c = max(
                        (x15 - 3.05) / 0.35,
                        (0.52 - x14_shift) / 0.15 if (x15 >= 2.50 or x3 >= 0.85) else -2.0,
                        (x10 - 0.40) / 0.15 if x14_shift < 0.60 else -2.0,
                    )
                    route = "route_c_creature"
                    confidence = round(max(0.55, _sigmoid(3.0 * m_c)), 6)
                else:
                    # Level 4: route_b_hollow vs route_b_cartoon
                    if is_hollow:
                        route = "route_b_hollow"
                        m_h = max((float(m["x13"]) - 1.5) / 1.5, (m["features"]["f_hole_body"] - 0.10) / 0.08)
                        confidence = round(max(0.60, _sigmoid(2.5 * m_h)), 6)
                    else:
                        route = "route_b_cartoon"
                        m_b = min((3.25 - x15) / 0.60, (x14_shift - 0.35) / 0.20)
                        confidence = round(max(0.55, _sigmoid(2.0 * m_b)), 6)

    needs_2d_face_swap = (route == "route_a_stick_line") and (not is_faceless)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return ArchetypeRouteResult(
        route=route,
        route_code=ROUTE_TO_CODE[route],
        confidence=confidence,
        override_applied=override_applied,
        hysteresis_fallback=hysteresis_fallback,
        is_hollow_cartoon=is_hollow,
        is_cropped_drawing=is_cropped,
        has_head_accessory=has_head_acc,
        prop_bridge_detected=prop_bridge_detected,
        needs_2d_face_swap=needs_2d_face_swap,
        estimated_limb_runs=round(float(x15), 4),
        had_transparent_alpha=had_alpha,
        canonical_size_wh=canonical_wh,
        latency_ms=latency_ms,
        features_16d=m["features"],
    )

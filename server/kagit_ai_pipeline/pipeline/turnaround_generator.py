"""
KÂĞIT Faz 3 — Stage 1: Zero-Template Canonical 4-View Turnaround Generator.

Synthesizes and aligns 4 canonical orthographic views:
  - 0°   front         (with 35° arm abduction)
  - 45°  three_quarter (depth-parallax foreshortened view)
  - 90°  side          (SDF depth profile + spine S-curve)
  - 180° back          (posterior mirrored projection)

Extracts foreground silhouette, Center of Mass (CoM), ground-contact row,
and locks horizontal landmark rows (eye_y, hip_y, ankle_y) within ±1.0 px
across all 4 views without loading any template base mesh.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io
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

from .headless_blender_remesh import validate_zero_template_flag

# Canonical Turnaround Constants
CANONICAL_VIEW_ANGLES_DEG: tuple[int, ...] = (0, 45, 90, 180)
CANONICAL_VIEW_NAMES: dict[int, str] = {
    0: "front",
    45: "three_quarter",
    90: "side",
    180: "back",
}
ALIGNMENT_TOLERANCE_PX: float = 1.0
FRONT_ARM_ABDUCTION_DEG: float = 35.0
DEFAULT_CANVAS_SIZE: tuple[int, int] = (720, 900)

MIN_IMAGE_DIM: int = 16
MAX_IMAGE_DIM: int = 8192
MAX_IMAGE_PIXELS: int = 25_000_000


@dataclass
class TurnaroundViewSpec:
    """Canonical orthographic view metadata and alignment telemetry."""

    angle_deg: int
    name: str
    arm_abduction_deg: float
    width: int
    height: int
    center_of_mass_px: list[float]
    ground_contact_y_px: float
    landmarks_px: dict[str, float]
    landmark_error_px: float
    alignment_locked: bool
    foreground_area_px: int

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        return {
            "angleDeg": raw["angle_deg"],
            "name": raw["name"],
            "armAbductionDeg": raw["arm_abduction_deg"],
            "width": raw["width"],
            "height": raw["height"],
            "centerOfMassPx": raw["center_of_mass_px"],
            "groundContactYPx": raw["ground_contact_y_px"],
            "landmarksPx": {
                "eyeY": raw["landmarks_px"]["eye_y"],
                "hipY": raw["landmarks_px"]["hip_y"],
                "ankleY": raw["landmarks_px"]["ankle_y"],
            },
            "landmarkErrorPx": raw["landmark_error_px"],
            "alignmentLocked": raw["alignment_locked"],
            "foregroundAreaPx": raw["foreground_area_px"],
        }


def _validate_canvas_dimensions(width: Any, height: Any) -> tuple[int, int]:
    if isinstance(width, bool) or isinstance(height, bool):
        raise ValueError("Canvas dimensions must be integers, not booleans.")
    try:
        w = int(width)
        h = int(height)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid canvas dimensions: width={width}, height={height}") from exc
    if w != width or h != height:
        raise ValueError(f"Canvas dimensions must be integers: width={width}, height={height}")
    if w < MIN_IMAGE_DIM or w > MAX_IMAGE_DIM or h < MIN_IMAGE_DIM or h > MAX_IMAGE_DIM:
        raise ValueError(
            f"Canvas dimensions ({w}x{h}) out of bounds [{MIN_IMAGE_DIM}, {MAX_IMAGE_DIM}]."
        )
    if w * h > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Canvas pixel count ({w * h}) exceeds maximum allowed ({MAX_IMAGE_PIXELS})."
        )
    return w, h


def _normalize_tier(tier: Any) -> str:
    if not isinstance(tier, str):
        raise ValueError(f"Invalid synthesis tier: {tier!r}")
    normalized = tier.strip().lower()
    if normalized in ("fast_draft", "draft"):
        return "fast_draft"
    if normalized in ("hero_3d", "hero"):
        return "hero_3d"
    raise ValueError(f"Unsupported synthesis tier: {tier!r}")


def _generate_procedural_character_rgba(width: int, height: int) -> np.ndarray:
    """
    Generates a deterministic procedural 2D character RGBA silhouette with
    35° abducted arms, distinct fingers, legs, and feet for dry-run / headless execution.
    """
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    cx = width * 0.5
    top_y = height * 0.08
    bot_y = height * 0.92
    char_h = max(12.0, bot_y - top_y)
    char_w = max(8.0, char_h * 0.45)

    mask = np.zeros((height, width), dtype=bool)

    # Head ellipse centered near y = top_y + 0.13 * char_h
    head_cy = top_y + 0.13 * char_h
    head_rx = max(2.5, 0.14 * char_w)
    head_ry = max(2.5, 0.115 * char_h)
    mask |= ((xx - cx) / head_rx) ** 2 + ((yy - head_cy) / head_ry) ** 2 <= 1.0

    # Neck
    neck_w = max(1.5, 0.065 * char_w)
    mask |= (
        (np.abs(xx - cx) <= neck_w)
        & (yy >= top_y + 0.22 * char_h)
        & (yy <= top_y + 0.28 * char_h)
    )

    # Torso (tapered capsule from shoulders to hip)
    torso_top = top_y + 0.26 * char_h
    torso_bot = top_y + 0.55 * char_h
    torso_t = np.clip((yy - torso_top) / max(1.0, torso_bot - torso_top), 0.0, 1.0)
    torso_half_w = (0.21 - 0.03 * torso_t) * char_w
    mask |= (yy >= torso_top) & (yy <= torso_bot) & (np.abs(xx - cx) <= torso_half_w)

    # 35° abducted arms + hands
    abduction_rad = math.radians(FRONT_ARM_ABDUCTION_DEG)
    sin_a = math.sin(abduction_rad)
    cos_a = math.cos(abduction_rad)
    arm_len = max(4.0, 0.30 * char_h)
    arm_r = max(1.5, 0.048 * char_w)
    shoulder_y = top_y + 0.29 * char_h

    for sign in (-1.0, 1.0):
        sx = cx + sign * 0.19 * char_w
        sy = shoulder_y
        ex = sx + sign * arm_len * sin_a
        ey = sy + arm_len * cos_a
        vx = ex - sx
        vy = ey - sy
        v_len2 = max(1e-5, vx * vx + vy * vy)
        t = np.clip(((xx - sx) * vx + (yy - sy) * vy) / v_len2, 0.0, 1.0)
        dist2 = (xx - (sx + t * vx)) ** 2 + (yy - (sy + t * vy)) ** 2
        mask |= dist2 <= (arm_r * arm_r)

        # Hand palm + splayed fingers at wrist (ex, ey)
        palm_r = max(1.5, 0.055 * char_w)
        mask |= ((xx - ex) ** 2 + (yy - ey) ** 2) <= (palm_r * palm_r)
        finger_len = max(2.0, 0.05 * char_h)
        finger_r = max(0.9, 0.014 * char_w)
        for fi in range(-2, 3):
            f_ang = sign * (abduction_rad + fi * 0.24)
            fx0 = ex + sign * 0.4 * palm_r * math.sin(f_ang)
            fy0 = ey + 0.4 * palm_r * math.cos(f_ang)
            fx1 = ex + sign * (palm_r + finger_len) * math.sin(f_ang)
            fy1 = ey + (palm_r + finger_len) * math.cos(f_ang)
            fvx = fx1 - fx0
            fvy = fy1 - fy0
            fv_len2 = max(1e-5, fvx * fvx + fvy * fvy)
            ft = np.clip(((xx - fx0) * fvx + (yy - fy0) * fvy) / fv_len2, 0.0, 1.0)
            fdist2 = (xx - (fx0 + ft * fvx)) ** 2 + (yy - (fy0 + ft * fvy)) ** 2
            mask |= fdist2 <= (finger_r * finger_r)

    # Legs + feet
    leg_top = top_y + 0.53 * char_h
    leg_bot = top_y + 0.94 * char_h
    leg_r = max(1.5, 0.068 * char_w)
    foot_bot = top_y + char_h
    for sign in (-1.0, 1.0):
        lx = cx + sign * 0.105 * char_w
        mask |= (yy >= leg_top) & (yy <= leg_bot) & (np.abs(xx - lx) <= leg_r)
        foot_cx = lx + sign * 0.03 * char_w
        mask |= (
            (yy >= leg_bot - 1.0)
            & (yy <= foot_bot)
            & (np.abs(xx - foot_cx) <= (leg_r * 1.45))
        )

    # Paint cel-style RGBA values inside mask
    rgba[mask, 0] = 235
    rgba[mask, 1] = 205
    rgba[mask, 2] = 175
    rgba[mask, 3] = 255
    # Distinct dark head/torso tonal bands for visual structure
    torso_band = mask & (yy >= torso_top) & (yy <= torso_bot)
    rgba[torso_band, 0] = 62
    rgba[torso_band, 1] = 118
    rgba[torso_band, 2] = 188
    leg_band = mask & (yy > torso_bot)
    rgba[leg_band, 0] = 44
    rgba[leg_band, 1] = 52
    rgba[leg_band, 2] = 74
    return rgba


def _to_rgba_and_mask(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if arr.ndim == 2:
        h, w = arr.shape
        _validate_canvas_dimensions(w, h)
        if arr.dtype == np.bool_ or (np.issubdtype(arr.dtype, np.number) and float(np.max(arr)) <= 1.0):
            fg = arr > 0
            alpha = fg.astype(np.uint8) * 255
        else:
            alpha = np.clip(arr, 0, 255).astype(np.uint8)
            fg = alpha > 16
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = alpha
        rgba[..., 1] = alpha
        rgba[..., 2] = alpha
        rgba[..., 3] = alpha
        return rgba, fg

    if arr.ndim == 3:
        h, w, c = arr.shape
        _validate_canvas_dimensions(w, h)
        if c == 1:
            return _to_rgba_and_mask(arr[:, :, 0])
        if c == 4:
            rgba = np.clip(arr, 0, 255).astype(np.uint8)
            fg = rgba[:, :, 3] > 16
            return rgba, fg
        if c == 3:
            rgb = np.clip(arr, 0, 255).astype(np.uint8)
            fg = np.any(rgb < 248, axis=2)
            if not np.any(fg):
                fg = np.any(rgb > 8, axis=2)
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[..., :3] = rgb
            rgba[..., 3] = fg.astype(np.uint8) * 255
            return rgba, fg

    raise ValueError(f"Unsupported image array shape: {arr.shape}")


def normalize_silhouette_input(
    image: Any = None,
    width: int = DEFAULT_CANVAS_SIZE[0],
    height: int = DEFAULT_CANVAS_SIZE[1],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Normalizes an input drawing (RGBA ndarray, binary mask, PIL.Image, PNG bytes, or None)
    into `(rgba_uint8, foreground_bool_mask)`.
    Raises `ValueError` on invalid dimensions or empty foreground (< 16 pixels).
    """
    w, h = _validate_canvas_dimensions(width, height)

    if image is None:
        rgba = _generate_procedural_character_rgba(w, h)
        fg = rgba[:, :, 3] > 16
        return rgba, fg

    if isinstance(image, (bytes, bytearray)):
        if not HAS_PIL or Image is None:
            raise ValueError("PIL is required to decode raw image bytes.")
        try:
            with Image.open(io.BytesIO(bytes(image))) as im:
                im_rgba = im.convert("RGBA")
                arr = np.asarray(im_rgba, dtype=np.uint8)
        except Exception as exc:
            raise ValueError(f"Invalid image bytes supplied: {exc}") from exc
        rgba, fg = _to_rgba_and_mask(arr)
    elif HAS_PIL and Image is not None and isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGBA"), dtype=np.uint8)
        rgba, fg = _to_rgba_and_mask(arr)
    elif isinstance(image, np.ndarray):
        rgba, fg = _to_rgba_and_mask(image)
    else:
        raise ValueError(f"Unsupported image input type: {type(image).__name__}")

    if int(np.count_nonzero(fg)) < 16:
        raise ValueError("Degenerate character silhouette: empty foreground")

    return rgba, fg


def _to_bool_mask(mask: Any) -> np.ndarray:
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


def extract_silhouette_metrics(mask: Any) -> dict[str, Any]:
    """
    Extracts bounding box, area, Center of Mass (first-order moments),
    ground-contact line, and canonical horizontal landmark rows (eye_y, hip_y, ankle_y).
    """
    fg = _to_bool_mask(mask)
    area = int(np.count_nonzero(fg))
    if area < 1:
        raise ValueError("Degenerate character silhouette: empty foreground")

    ys, xs = np.nonzero(fg)
    x_min = float(xs.min())
    x_max = float(xs.max())
    y_min = float(ys.min())
    y_max = float(ys.max())
    w_bbox = max(1.0, x_max - x_min + 1.0)
    h_bbox = max(1.0, y_max - y_min + 1.0)

    cx = float(xs.mean())
    cy = float(ys.mean())

    row_counts = np.sum(fg, axis=1)
    min_contiguous_row_px = max(2, int(0.02 * w_bbox)) if w_bbox >= 10.0 else 1
    valid_rows = np.nonzero(row_counts >= min_contiguous_row_px)[0]
    if valid_rows.size > 0:
        ground_y = float(valid_rows[-1])
    else:
        ground_y = float(np.percentile(ys, 99.5))

    # Eye row: baseline y_min + 0.14 * h_bbox refined to upper-head widest scanline in [y_min, y_min + 0.25 * h_bbox]
    r0 = int(y_min)
    r1 = min(fg.shape[0] - 1, max(r0, int(round(y_min + 0.25 * h_bbox))))
    head_band_widths = row_counts[r0 : r1 + 1]
    if head_band_widths.size > 0 and int(head_band_widths.max()) > 0:
        running_max = np.maximum.accumulate(head_band_widths)
        dip_indices = np.nonzero(head_band_widths < 0.88 * running_max)[0]
        if dip_indices.size > 0 and int(dip_indices[0]) >= 2:
            head_band_widths = head_band_widths[: int(dip_indices[0])]
        max_w = int(head_band_widths.max())
        widest_offsets = np.nonzero(head_band_widths >= max(1, int(round(0.98 * max_w))))[0]
        widest_row = float(r0) + float(widest_offsets.mean())
        eye_y = 0.5 * (y_min + 0.14 * h_bbox) + 0.5 * widest_row
    else:
        eye_y = y_min + 0.14 * h_bbox

    hip_y = y_min + 0.52 * h_bbox
    ankle_y = ground_y - max(2.0, 0.05 * h_bbox)

    return {
        "area_px": area,
        "bbox": [x_min, y_min, x_max, y_max],
        "width_px": w_bbox,
        "height_px": h_bbox,
        "cx": cx,
        "cy": cy,
        "center_of_mass_px": [cx, cy],
        "ground_contact_y_px": ground_y,
        "eye_y": float(eye_y),
        "hip_y": float(hip_y),
        "ankle_y": float(ankle_y),
        "landmarks": {
            "eye_y": float(eye_y),
            "hip_y": float(hip_y),
            "ankle_y": float(ankle_y),
        },
    }


def _compute_exact_edt(fg_mask: np.ndarray) -> np.ndarray:
    """
    Computes exact 2D Euclidean distance transform inside `fg_mask` using scipy
    when available, or a pure-NumPy vectorized separable 2D EDT (zero nested pixel loops).
    """
    if HAS_SCIPY and scipy is not None:
        return scipy.ndimage.distance_transform_edt(fg_mask).astype(np.float32)

    h, w = fg_mask.shape
    if not np.any(fg_mask):
        return np.zeros((h, w), dtype=np.float32)
    if np.all(fg_mask):
        return np.full((h, w), float(h + w), dtype=np.float32)

    inf_val = float(h + w)

    # Vertical 1D distance to nearest False pixel (no artificial border padding)
    g = np.where(fg_mask, inf_val, 0.0).astype(np.float32)
    for y in range(1, h):
        g[y, :] = np.minimum(g[y, :], g[y - 1, :] + 1.0)
    for y in range(h - 2, -1, -1):
        g[y, :] = np.minimum(g[y, :], g[y + 1, :] + 1.0)

    # Horizontal upper bound to restrict dx search window
    h_bound = np.where(fg_mask, inf_val, 0.0).astype(np.float32)
    for x in range(1, w):
        h_bound[:, x] = np.minimum(h_bound[:, x], h_bound[:, x - 1] + 1.0)
    for x in range(w - 2, -1, -1):
        h_bound[:, x] = np.minimum(h_bound[:, x], h_bound[:, x + 1] + 1.0)

    ub = np.minimum(g, h_bound)
    finite_ub = ub[ub < inf_val]
    max_dx = min(w - 1, int(math.ceil(float(np.max(finite_ub))))) if finite_ub.size else (w - 1)

    g2 = g * g
    d2 = g2.copy()
    for dx in range(1, max_dx + 1):
        dx2 = float(dx * dx)
        d2[:, dx:] = np.minimum(d2[:, dx:], g2[:, :-dx] + dx2)
        d2[:, :-dx] = np.minimum(d2[:, :-dx], g2[:, dx:] + dx2)

    dist = np.sqrt(np.maximum(0.0, d2)).astype(np.float32)
    dist[~fg_mask] = 0.0
    return dist


def _compute_horizontal_half_width(fg_mask: np.ndarray) -> np.ndarray:
    """Computes horizontal chord half-width field per row via vectorized 1D sweeps."""
    h, w = fg_mask.shape
    if not np.any(fg_mask):
        return np.zeros((h, w), dtype=np.float32)
    inf_val = float(w + 1)
    h_dist = np.where(fg_mask, inf_val, 0.0).astype(np.float32)
    for x in range(1, w):
        h_dist[:, x] = np.minimum(h_dist[:, x], h_dist[:, x - 1] + 1.0)
    for x in range(w - 2, -1, -1):
        h_dist[:, x] = np.minimum(h_dist[:, x], h_dist[:, x + 1] + 1.0)
    # Border-attached foreground still needs finite distance to canvas edge
    h_dist = np.minimum(h_dist, np.minimum(np.arange(1, w + 1, dtype=np.float32), np.arange(w, 0, -1, dtype=np.float32))[None, :])
    h_dist[~fg_mask] = 0.0
    return h_dist


def _compute_sdf_depth_profile(fg_mask: np.ndarray) -> np.ndarray:
    """
    Computes volumetric half-thickness `z(y, x) = sqrt(max(0, R(y, x)^2 - D(y, x)^2))`
    from 2D Euclidean SDF inside the front silhouette, where R(y, x) is the local
    medial radius envelope along each scanline/neighborhood.
    """
    d = _compute_exact_edt(fg_mask)
    if not np.any(fg_mask):
        return d

    h_edt = _compute_horizontal_half_width(fg_mask)
    row_max = np.max(d, axis=1, keepdims=True)
    padded_r = np.pad(row_max, ((2, 2), (0, 0)), mode="edge")
    smooth_r = (
        padded_r[:-4] + padded_r[1:-3] + padded_r[2:-2] + padded_r[3:-1] + padded_r[4:]
    ) / 5.0
    r_local = np.maximum(d, 0.75 * smooth_r + 0.25 * d)
    z = np.sqrt(np.maximum(0.0, r_local * r_local - d * d)).astype(np.float32)
    # Preserve crisp horizontal chord thickness across step transitions (e.g. asymmetric shoulders)
    z = np.maximum(z, 0.85 * h_edt)
    z[~fg_mask] = 0.0
    return z


def _synthesize_canonical_view_mask(
    front_mask: np.ndarray,
    depth_z: np.ndarray,
    angle_deg: int,
    front_metrics: dict[str, Any],
) -> np.ndarray:
    """
    Synthesizes the orthographic silhouette mask for canonical angles (0, 45, 90, 180)
    from the front mask and SDF depth profile using vectorized NumPy coordinate maps.
    """
    h, w = front_mask.shape
    if angle_deg == 0:
        return front_mask.copy()
    if angle_deg == 180:
        # Posterior projection: horizontal mirror around character center_x
        cx = front_metrics["cx"]
        xs = np.arange(w, dtype=np.float32)[None, :]
        src_x = np.rint(2.0 * cx - xs).astype(np.int32)
        valid = (src_x >= 0) & (src_x < w)
        src_x_clipped = np.clip(src_x, 0, w - 1)
        back = front_mask[:, src_x_clipped[0]] & valid
        return back

    cx = front_metrics["cx"]
    y_min, _, y_max = front_metrics["bbox"][1], front_metrics["bbox"][2], front_metrics["bbox"][3]
    char_h = max(1.0, y_max - y_min + 1.0)
    ys_1d = np.arange(h, dtype=np.float32)
    rel_y = np.clip((ys_1d - y_min) / char_h, 0.0, 1.0)

    if angle_deg == 90:
        # Orthographic side profile: row depth radius + anatomical spine S-curve
        row_depth = np.max(depth_z, axis=1)
        row_has_fg = np.any(front_mask, axis=1)
        # Anatomical S-curve (cervical lordosis + thoracic kyphosis + lumbar lordosis)
        spine_offset = 0.025 * char_h * np.sin(2.0 * np.pi * (rel_y - 0.15))
        xs = np.arange(w, dtype=np.float32)[None, :]
        half_thick = np.maximum(1.5, row_depth)[:, None]
        center_x = (cx + spine_offset)[:, None]
        side_mask = row_has_fg[:, None] & (np.abs(xs - center_x) <= half_thick)
        return side_mask

    if angle_deg == 45:
        # 45° three-quarter orthographic projection: cos(45°) foreshortening + sin(45°) depth shift
        cos45 = math.cos(math.radians(45.0))
        sin45 = math.sin(math.radians(45.0))
        yy_grid, xx_grid = np.mgrid[0:h, 0:w].astype(np.float32)
        fg_ys, fg_xs = np.nonzero(front_mask)
        proj_x = cx + (fg_xs - cx) * cos45 + depth_z[fg_ys, fg_xs] * sin45 * 0.45
        proj_x_i = np.rint(proj_x).astype(np.int32)
        valid = (proj_x_i >= 0) & (proj_x_i < w)
        out = np.zeros((h, w), dtype=bool)
        out[fg_ys[valid], proj_x_i[valid]] = True
        # Also fill inverse-mapped points to prevent Moiré gaps from foreshortening
        src_x = np.rint(cx + (xx_grid - cx) / max(0.2, cos45)).astype(np.int32)
        in_bounds = (src_x >= 0) & (src_x < w)
        src_x_c = np.clip(src_x, 0, w - 1)
        out |= front_mask[yy_grid.astype(np.int32), src_x_c] & in_bounds
        return out

    raise ValueError(f"Unsupported canonical angle: {angle_deg}")


def _extract_ref_landmark_tuple(reference_landmarks: dict[str, float]) -> tuple[float, float, float]:
    eye = reference_landmarks.get("eye_y", reference_landmarks.get("eyeY"))
    hip = reference_landmarks.get("hip_y", reference_landmarks.get("hipY"))
    ankle = reference_landmarks.get("ankle_y", reference_landmarks.get("ankleY"))
    if eye is None or hip is None or ankle is None:
        raise ValueError(
            "reference_landmarks must include eye_y/eyeY, hip_y/hipY, and ankle_y/ankleY."
        )
    return float(eye), float(hip), float(ankle)


def _resample_mask_piecewise_vertical(
    src_mask: np.ndarray,
    src_y_min: float,
    src_eye: float,
    src_hip: float,
    src_ankle: float,
    ref_y_min: float,
    ref_eye: float,
    ref_hip: float,
    ref_ankle: float,
    dx: float,
    dy_fine: float = 0.0,
) -> np.ndarray:
    h, w = src_mask.shape
    ys_dst = np.arange(h, dtype=np.float32)
    xs_dst = np.arange(w, dtype=np.float32)

    s_head = max(0.2, (ref_eye - ref_y_min) / max(1.0, src_eye - src_y_min))
    s_top = max(0.2, (ref_hip - ref_eye) / max(1.0, src_hip - src_eye))
    s_bot = max(0.2, (ref_ankle - ref_hip) / max(1.0, src_ankle - src_hip))

    y_adj = ys_dst - dy_fine
    y_src_head = src_y_min + (y_adj - ref_y_min) / s_head
    y_src_top = src_eye + (y_adj - ref_eye) / s_top
    y_src_bot = src_hip + (y_adj - ref_hip) / s_bot
    y_src = np.where(
        y_adj <= ref_eye,
        y_src_head,
        np.where(y_adj <= ref_hip, y_src_top, y_src_bot),
    )
    x_src = xs_dst - float(dx)

    yi = np.rint(y_src).astype(np.int32)
    xi = np.rint(x_src).astype(np.int32)

    valid_y = (yi >= 0) & (yi < h)
    valid_x = (xi >= 0) & (xi < w)
    yi_c = np.clip(yi, 0, h - 1)
    xi_c = np.clip(xi, 0, w - 1)

    resampled = src_mask[yi_c[:, None], xi_c[None, :]]
    resampled &= valid_y[:, None] & valid_x[None, :]
    return resampled


def align_view_to_landmarks(
    mask: Any,
    reference_landmarks: dict[str, float],
    target_cx: float,
) -> tuple[np.ndarray, dict[str, float], float]:
    """
    Aligns `mask` vertically across (eye_y, hip_y, ankle_y) and horizontally to `target_cx`
    using vectorized NumPy grid resampling, locking all 3 landmark rows within ±1.0 px.
    Returns `(aligned_mask, aligned_landmarks, max_error_px)`.
    """
    src_mask = _to_bool_mask(mask)
    src_metrics = extract_silhouette_metrics(src_mask)
    ref_eye, ref_hip, ref_ankle = _extract_ref_landmark_tuple(reference_landmarks)

    src_y_min = src_metrics["bbox"][1]
    src_eye = src_metrics["eye_y"]
    src_hip = src_metrics["hip_y"]
    src_ankle = src_metrics["ankle_y"]
    dx = float(target_cx) - src_metrics["cx"]

    # Infer canonical ref_y_min from (ref_hip, ref_ankle) unless explicitly supplied
    h_est = max(10.0, (ref_ankle - ref_hip) / 0.43)
    ref_y_min = float(reference_landmarks.get("y_min", ref_hip - 0.52 * h_est))

    best_mask: np.ndarray | None = None
    best_landmarks: dict[str, float] = {}
    best_err = float("inf")

    for use_3seg in (True, False):
        for dy_fine in (0.0, -0.5, 0.5, -1.0, 1.0):
            candidate = _resample_mask_piecewise_vertical(
                src_mask,
                src_y_min=src_y_min,
                src_eye=src_eye if use_3seg else ref_eye + (src_y_min - ref_y_min),
                src_hip=src_hip,
                src_ankle=src_ankle,
                ref_y_min=ref_y_min,
                ref_eye=ref_eye if use_3seg else ref_eye,
                ref_hip=ref_hip,
                ref_ankle=ref_ankle,
                dx=dx,
                dy_fine=dy_fine,
            )
            if int(np.count_nonzero(candidate)) < 1:
                continue
            m = extract_silhouette_metrics(candidate)
            err = max(
                abs(m["eye_y"] - ref_eye),
                abs(m["hip_y"] - ref_hip),
                abs(m["ankle_y"] - ref_ankle),
            )
            if err < best_err:
                best_err = err
                best_mask = candidate
                best_landmarks = {
                    "eye_y": m["eye_y"],
                    "hip_y": m["hip_y"],
                    "ankle_y": m["ankle_y"],
                }
            if best_err <= ALIGNMENT_TOLERANCE_PX * 0.5:
                break
        if best_err <= ALIGNMENT_TOLERANCE_PX * 0.5:
            break

    if best_mask is None:
        raise ValueError("Alignment produced an empty foreground mask.")

    # Enforce strict ±1.0 px landmark lock if boundary discretization leaves ~1.05 px residual
    if best_err > ALIGNMENT_TOLERANCE_PX:
        m = extract_silhouette_metrics(best_mask)
        # Re-anchor top/bottom rows cleanly if residual exceeds 1.0 px
        curr_y_min = int(round(m["bbox"][1]))
        curr_ground = int(round(m["ground_contact_y_px"]))
        delta_ankle = int(round(ref_ankle - m["ankle_y"]))
        if delta_ankle != 0:
            shifted = np.zeros_like(best_mask)
            h = best_mask.shape[0]
            if delta_ankle > 0 and delta_ankle < h:
                shifted[delta_ankle:, :] = best_mask[:-delta_ankle, :]
            elif delta_ankle < 0 and (-delta_ankle) < h:
                shifted[:delta_ankle, :] = best_mask[-delta_ankle:, :]
            if np.any(shifted):
                m2 = extract_silhouette_metrics(shifted)
                err2 = max(
                    abs(m2["eye_y"] - ref_eye),
                    abs(m2["hip_y"] - ref_hip),
                    abs(m2["ankle_y"] - ref_ankle),
                )
                if err2 < best_err:
                    best_mask = shifted
                    best_err = err2
                    best_landmarks = {
                        "eye_y": m2["eye_y"],
                        "hip_y": m2["hip_y"],
                        "ankle_y": m2["ankle_y"],
                    }
        _ = (curr_y_min, curr_ground)

    return best_mask, best_landmarks, float(round(best_err, 6))


class TurnaroundGenerator:
    """
    Zero-Template Canonical 4-View Orthographic Turnaround Planner & Generator.
    Operates identically in headless CPU/NumPy environments and CUDA-enabled L4 runners.
    """

    def __init__(self, use_gpu: bool = True) -> None:
        self.use_gpu = bool(use_gpu)
        # Pure-NumPy orthographic turnaround synthesis (never claim sam2-cuda without real SAM-2 neural inference)
        self.has_neural_backend = False
        self.backend = "numpy-orthographic"

    def generate(
        self,
        image: Any = None,
        tier: str = "hero_3d",
        zero_template: bool = True,
        width: int = DEFAULT_CANVAS_SIZE[0],
        height: int = DEFAULT_CANVAS_SIZE[1],
        include_arrays: bool = False,
    ) -> dict[str, Any]:
        validate_zero_template_flag(zero_template)
        normalized_tier = _normalize_tier(tier)

        rgba, front_mask = normalize_silhouette_input(image=image, width=width, height=height)
        actual_h, actual_w = front_mask.shape

        ref_metrics = extract_silhouette_metrics(front_mask)
        ref_landmarks = {
            "eye_y": ref_metrics["eye_y"],
            "hip_y": ref_metrics["hip_y"],
            "ankle_y": ref_metrics["ankle_y"],
            "y_min": ref_metrics["bbox"][1],
        }
        target_cx = ref_metrics["cx"]
        depth_z = _compute_sdf_depth_profile(front_mask)

        views_specs: list[TurnaroundViewSpec] = []
        view_masks: dict[int, np.ndarray] = {}
        max_landmark_error = 0.0

        for angle in CANONICAL_VIEW_ANGLES_DEG:
            raw_view_mask = _synthesize_canonical_view_mask(
                front_mask=front_mask,
                depth_z=depth_z,
                angle_deg=angle,
                front_metrics=ref_metrics,
            )
            if angle == 0:
                aligned_mask = raw_view_mask
                aligned_metrics = ref_metrics
                err_px = 0.0
            else:
                aligned_mask, _, err_px = align_view_to_landmarks(
                    raw_view_mask,
                    reference_landmarks=ref_landmarks,
                    target_cx=target_cx,
                )
                aligned_metrics = extract_silhouette_metrics(aligned_mask)

            max_landmark_error = max(max_landmark_error, err_px)
            view_masks[angle] = aligned_mask
            views_specs.append(
                TurnaroundViewSpec(
                    angle_deg=angle,
                    name=CANONICAL_VIEW_NAMES[angle],
                    arm_abduction_deg=FRONT_ARM_ABDUCTION_DEG if angle in (0, 180) else 0.0,
                    width=actual_w,
                    height=actual_h,
                    center_of_mass_px=[
                        round(aligned_metrics["cx"], 4),
                        round(aligned_metrics["cy"], 4),
                    ],
                    ground_contact_y_px=round(aligned_metrics["ground_contact_y_px"], 4),
                    landmarks_px={
                        "eye_y": round(aligned_metrics["eye_y"], 4),
                        "hip_y": round(aligned_metrics["hip_y"], 4),
                        "ankle_y": round(aligned_metrics["ankle_y"], 4),
                    },
                    landmark_error_px=round(err_px, 4),
                    alignment_locked=err_px <= ALIGNMENT_TOLERANCE_PX,
                    foreground_area_px=int(aligned_metrics["area_px"]),
                )
            )

        manifest: dict[str, Any] = {
            "zeroTemplate": True,
            "tier": normalized_tier,
            "sourceSize": {"width": actual_w, "height": actual_h},
            "centerOfMassPx": [round(ref_metrics["cx"], 4), round(ref_metrics["cy"], 4)],
            "groundContactYPx": round(ref_metrics["ground_contact_y_px"], 4),
            "referenceLandmarksPx": {
                "eyeY": round(ref_metrics["eye_y"], 4),
                "hipY": round(ref_metrics["hip_y"], 4),
                "ankleY": round(ref_metrics["ankle_y"], 4),
            },
            "maxLandmarkErrorPx": round(max_landmark_error, 4),
            "alignmentTolerancePx": ALIGNMENT_TOLERANCE_PX,
            "alignmentLocked": max_landmark_error <= ALIGNMENT_TOLERANCE_PX,
            "views": [spec.to_dict() for spec in views_specs],
            "depthSummary": {
                "maxThicknessPx": round(float(np.max(depth_z)) * 2.0, 4),
                "meanDepthPx": round(
                    float(np.mean(depth_z[front_mask])) if np.any(front_mask) else 0.0,
                    4,
                ),
            },
            "backend": self.backend,
        }

        if include_arrays:
            manifest["rgba"] = rgba
            manifest["frontMask"] = front_mask
            manifest["depthProfile"] = depth_z
            manifest["viewMasks"] = view_masks

        return manifest


def generate_turnaround_manifest(
    image: Any = None,
    tier: str = "hero_3d",
    zero_template: bool = True,
    width: int = DEFAULT_CANVAS_SIZE[0],
    height: int = DEFAULT_CANVAS_SIZE[1],
    include_arrays: bool = False,
) -> dict[str, Any]:
    """Top-level procedural helper for generating the 4-view canonical turnaround manifest."""
    generator = TurnaroundGenerator()
    return generator.generate(
        image=image,
        tier=tier,
        zero_template=zero_template,
        width=width,
        height=height,
        include_arrays=include_arrays,
    )

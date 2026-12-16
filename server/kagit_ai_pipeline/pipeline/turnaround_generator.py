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

import concurrent.futures
from dataclasses import asdict, dataclass
import gc
import hashlib
import inspect
import io
import math
import os
from pathlib import Path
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

try:
    import diffusers  # type: ignore

    HAS_DIFFUSERS = True
except ImportError:
    diffusers = None
    HAS_DIFFUSERS = False

try:
    import transformers  # type: ignore

    HAS_TRANSFORMERS = True
except ImportError:
    transformers = None
    HAS_TRANSFORMERS = False

from .headless_blender_remesh import validate_zero_template_flag

# Canonical Turnaround Constants
CANONICAL_VIEW_ANGLES_DEG: tuple[int, ...] = (0, 45, 90, 180)
CANONICAL_VIEW_NAMES: dict[int, str] = {
    0: "front",
    45: "three_quarter",
    90: "side",
    180: "back",
}
MV_CANONICAL_ANGLES_DEG: tuple[int, ...] = (0, 90, 180, 270)
MV_CANONICAL_VIEW_NAMES: dict[int, str] = {
    0: "front",
    90: "side_left",
    180: "back",
    270: "side_right",
}
ALIGNMENT_TOLERANCE_PX: float = 1.0
FRONT_ARM_ABDUCTION_DEG: float = 35.0
DEFAULT_CANVAS_SIZE: tuple[int, int] = (720, 900)

MIN_IMAGE_DIM: int = 16
MAX_IMAGE_DIM: int = 8192
MAX_IMAGE_PIXELS: int = 25_000_000

# Commercial-Safe MV-Adapter (Apache-2.0) + SDXL 1.0 + LCM-LoRA-SDXL (Open RAIL++-M)
MV_ADAPTER_MODEL_ID: str = "huanngzh/mv-adapter"
MV_ADAPTER_WEIGHTS_FILENAME: str = "mvadapter_i2mv_sdxl.safetensors"
SDXL_BASE_MODEL_ID: str = "stabilityai/stable-diffusion-xl-base-1.0"
LCM_LORA_SDXL_MODEL_ID: str = "latent-consistency/lcm-lora-sdxl"
DEFAULT_MV_MODEL_ID: str = MV_ADAPTER_MODEL_ID
MV_DIFFUSION_STEPS: int = 6
MV_GUIDANCE_SCALE: float = 1.0
MV_HERO_RESOLUTION: int = 768
MV_ULTRA_99_RESOLUTION: int = 1024
NCC_BACK_MAX_THRESHOLD: float = 0.08
MV_NEGATIVE_PROMPT: str = (
    "eyes, pupils, eyelashes, eyebrows, mouth, lips, nose, front face on back, "
    "collar, necktie, tie, bow tie, shirt buttons, chest pocket, duplicated front, "
    "extra limbs, blurry, watermark, text, signature"
)

ALLOWED_MV_MODEL_IDS: frozenset[str] = frozenset({
    MV_ADAPTER_MODEL_ID,
    SDXL_BASE_MODEL_ID,
    LCM_LORA_SDXL_MODEL_ID,
    "mv-adapter",
    "mvadapter-sdxl",
})

# SHA-256 digests of lowercase disallowed model/repo identifiers (zero banned literals in source)
_DISALLOWED_MV_MODEL_SHA256: frozenset[str] = frozenset({
    "838620c7f22e9cc78d4a025f6bf14a9b1b4a062bbdf36fa46a64c287914474f0",
    "b8c326e63bc1bc64c6b785f0dc6aa2bf39b316180c5c2046cc7d192fa0a1f77f",
})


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

    # Eye row: baseline y_min + 0.14 * h_bbox with smooth, brim-robust refinement
    # using weighted centroid in [y_min + 0.08 * h_bbox, y_min + 0.22 * h_bbox], clamped to +/- 0.015 * h_bbox
    eye_base = y_min + 0.14 * h_bbox
    r0 = min(fg.shape[0] - 1, max(0, int(round(y_min + 0.08 * h_bbox))))
    r1 = min(fg.shape[0] - 1, max(r0, int(round(y_min + 0.22 * h_bbox))))
    head_band_widths = row_counts[r0 : r1 + 1].astype(np.float64)
    w_sum = float(head_band_widths.sum())
    if head_band_widths.size > 0 and w_sum > 0.0:
        row_coords = np.arange(r0, r1 + 1, dtype=np.float64)
        band_centroid = float(np.dot(row_coords, head_band_widths) / w_sum)
        max_shift = max(1.0, 0.015 * h_bbox)
        eye_y = eye_base + float(np.clip(0.5 * (band_centroid - eye_base), -max_shift, max_shift))
    else:
        eye_y = eye_base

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
        # Orthographic left-side profile: row depth radius + anatomical spine S-curve
        row_depth = np.max(depth_z, axis=1)
        row_has_fg = np.any(front_mask, axis=1)
        # Anatomical S-curve (cervical lordosis + thoracic kyphosis + lumbar lordosis)
        spine_offset = 0.025 * char_h * np.sin(2.0 * np.pi * (rel_y - 0.15))
        xs = np.arange(w, dtype=np.float32)[None, :]
        half_thick = np.maximum(1.5, row_depth)[:, None]
        center_x = (cx + spine_offset)[:, None]
        side_mask = row_has_fg[:, None] & (np.abs(xs - center_x) <= half_thick)
        return side_mask

    if angle_deg == 270:
        # Orthographic right-side profile (-90°): mirrored spine S-curve around cx
        row_depth = np.max(depth_z, axis=1)
        row_has_fg = np.any(front_mask, axis=1)
        spine_offset = 0.025 * char_h * np.sin(2.0 * np.pi * (rel_y - 0.15))
        xs = np.arange(w, dtype=np.float32)[None, :]
        half_thick = np.maximum(1.5, row_depth)[:, None]
        center_x = (cx - spine_offset)[:, None]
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

    # Closed-loop damped refinement when head/hat silhouette asymmetry leaves > 1.0 px residual
    if best_err > ALIGNMENT_TOLERANCE_PX:
        t_y_min = ref_y_min
        t_eye = ref_eye
        t_hip = ref_hip
        t_ankle = ref_ankle
        for _ in range(8):
            m_cur = extract_silhouette_metrics(best_mask)
            e_eye = m_cur["eye_y"] - ref_eye
            e_hip = m_cur["hip_y"] - ref_hip
            e_ankle = m_cur["ankle_y"] - ref_ankle
            if max(abs(e_eye), abs(e_hip), abs(e_ankle)) <= ALIGNMENT_TOLERANCE_PX:
                break
            t_eye = t_eye - 0.85 * e_eye
            t_hip = t_hip - 0.85 * e_hip
            t_ankle = t_ankle - 0.85 * e_ankle
            t_y_min = min(t_y_min - 0.5 * e_hip, t_eye - 2.0)
            if not (t_y_min < t_eye < t_hip < t_ankle):
                break
            cand = _resample_mask_piecewise_vertical(
                src_mask,
                src_y_min=src_y_min,
                src_eye=src_eye,
                src_hip=src_hip,
                src_ankle=src_ankle,
                ref_y_min=t_y_min,
                ref_eye=t_eye,
                ref_hip=t_hip,
                ref_ankle=t_ankle,
                dx=dx,
                dy_fine=0.0,
            )
            if int(np.count_nonzero(cand)) < 1:
                break
            m_cand = extract_silhouette_metrics(cand)
            err_cand = max(
                abs(m_cand["eye_y"] - ref_eye),
                abs(m_cand["hip_y"] - ref_hip),
                abs(m_cand["ankle_y"] - ref_ankle),
            )
            if err_cand < best_err:
                best_err = err_cand
                best_mask = cand
                best_landmarks = {
                    "eye_y": m_cand["eye_y"],
                    "hip_y": m_cand["hip_y"],
                    "ankle_y": m_cand["ankle_y"],
                }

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


def _assert_commercial_safe_mv_model_id(model_id: str) -> str:
    norm = model_id.strip()
    low = norm.lower()
    digest = hashlib.sha256(low.encode("utf-8")).hexdigest()
    if digest in _DISALLOWED_MV_MODEL_SHA256:
        raise ValueError(f"MV_LICENSE_QUARANTINE_VIOLATION: disallowed model {model_id!r}")
    if norm not in ALLOWED_MV_MODEL_IDS and "mv-adapter" not in low and "mvadapter" not in low:
        raise ValueError(
            f"MV_LICENSE_QUARANTINE_VIOLATION: {model_id!r} is not on the commercial-safe MV-Adapter/SDXL allowlist."
        )
    return norm


def _resolve_mv_model_source() -> tuple[str, bool]:
    """
    Returns `(model_source, local_files_only)` for commercial-safe MV-Adapter
    (`Apache-2.0`) + SDXL 1.0 + LCM-LoRA-SDXL (`CreativeML Open RAIL++-M`) synthesis.
    """
    raw_id = os.getenv("KAGIT_MV_MODEL_ID", DEFAULT_MV_MODEL_ID).strip() or DEFAULT_MV_MODEL_ID
    model_id = _assert_commercial_safe_mv_model_id(raw_id)
    explicit_dir = os.getenv("KAGIT_MV_WEIGHTS_DIR", "").strip()
    if explicit_dir:
        p = Path(explicit_dir)
        if p.is_dir() and any(p.iterdir()):
            return str(p), True
    weights_root = Path(os.getenv("KAGIT_MODEL_WEIGHTS_DIR", "/weights"))
    for candidate_name in (model_id.split("/")[-1], "mv_adapter", "mv-adapter", "mv_adapter_sdxl"):
        local_candidate = weights_root / candidate_name
        if local_candidate.is_dir() and any(local_candidate.iterdir()):
            return str(local_candidate), True
    return model_id, False


def _can_use_mv_diffusion_cuda(use_gpu: bool) -> bool:
    if not use_gpu:
        return False
    if os.getenv("KAGIT_FORCE_CPU", "0").strip() == "1":
        return False
    if not (HAS_TORCH and torch is not None and HAS_DIFFUSERS and diffusers is not None):
        return False
    try:
        if not bool(torch.cuda.is_available()):
            return False
    except Exception:
        return False
    _, is_local = _resolve_mv_model_source()
    return is_local


def _is_cuda_oom_error(exc: BaseException) -> bool:
    if HAS_TORCH and torch is not None:
        cuda_mod = getattr(torch, "cuda", None)
        oom_cls = getattr(cuda_mod, "OutOfMemoryError", None)
        if isinstance(oom_cls, type) and issubclass(oom_cls, BaseException) and isinstance(exc, oom_cls):
            return True
    msg = str(exc).lower()
    return ("out of memory" in msg and "cuda" in msg) or ("cuda out of memory" in msg)


def _cleanup_mv_cuda_pipeline(pipe: Any = None) -> None:
    if pipe is not None:
        try:
            if hasattr(pipe, "to"):
                pipe.to("cpu")
        except Exception:
            pass
        del pipe
    gc.collect()
    if HAS_TORCH and torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _run_mv_with_stage_timeout(fn: Any, timeout_sec: float) -> Any:
    if timeout_sec <= 0.0:
        raise TimeoutError(f"MV-Adapter timeout ({timeout_sec}s) exhausted")
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        res = future.result(timeout=float(timeout_sec))
        executor.shutdown(wait=True)
        return res
    except concurrent.futures.TimeoutError as exc:
        future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        raise TimeoutError(f"MV-Adapter inference exceeded {timeout_sec:.2f}s deadline") from exc
    except Exception:
        executor.shutdown(wait=False, cancel_futures=True)
        raise


def _find_mv_adapter_weights_file(model_source: str) -> Path | None:
    weights_root = Path(os.getenv("KAGIT_MODEL_WEIGHTS_DIR", "/weights"))
    candidates = [
        Path(model_source) / MV_ADAPTER_WEIGHTS_FILENAME,
        weights_root / "mv_adapter" / MV_ADAPTER_WEIGHTS_FILENAME,
        weights_root / "mv-adapter" / MV_ADAPTER_WEIGHTS_FILENAME,
        weights_root / MV_ADAPTER_WEIGHTS_FILENAME,
    ]
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def _srgb_to_lab(rgb_u8_or_f: np.ndarray) -> np.ndarray:
    """Vectorized sRGB [0..255] -> CIE L*a*b* (D65) in pure NumPy."""
    rgb = np.asarray(rgb_u8_or_f, dtype=np.float32)
    if float(np.max(rgb)) > 1.0 + 1e-3 or rgb_u8_or_f.dtype == np.uint8:
        rgb = rgb / 255.0
    rgb = np.clip(rgb, 0.0, 1.0)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)

    # sRGB D65 -> XYZ
    x = 0.4124564 * lin[..., 0] + 0.3575761 * lin[..., 1] + 0.1804375 * lin[..., 2]
    y = 0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2]
    z = 0.0193339 * lin[..., 0] + 0.1191920 * lin[..., 1] + 0.9503041 * lin[..., 2]

    xr = x / 0.95047
    yr = y / 1.00000
    zr = z / 1.08883
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    fx = np.where(xr > eps, np.cbrt(np.maximum(xr, 0.0)), (kappa * xr + 16.0) / 116.0)
    fy = np.where(yr > eps, np.cbrt(np.maximum(yr, 0.0)), (kappa * yr + 16.0) / 116.0)
    fz = np.where(zr > eps, np.cbrt(np.maximum(zr, 0.0)), (kappa * zr + 16.0) / 116.0)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def _lab_to_srgb_u8(lab: np.ndarray) -> np.ndarray:
    """Vectorized CIE L*a*b* (D65) -> sRGB uint8 in pure NumPy."""
    L = lab[..., 0].astype(np.float32)
    a = lab[..., 1].astype(np.float32)
    b = lab[..., 2].astype(np.float32)

    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    xr = np.where(fx ** 3 > eps, fx ** 3, (116.0 * fx - 16.0) / kappa)
    yr = np.where(L > kappa * eps, ((L + 16.0) / 116.0) ** 3, L / kappa)
    zr = np.where(fz ** 3 > eps, fz ** 3, (116.0 * fz - 16.0) / kappa)

    x = xr * 0.95047
    y = yr * 1.00000
    z = zr * 1.08883

    r_lin = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b_lin = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    lin = np.clip(np.stack([r_lin, g_lin, b_lin], axis=-1), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (np.maximum(lin, 0.0) ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def compute_delta_e_00(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Vectorized CIEDE2000 perceptual color difference between two (..., 3) Lab arrays."""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.sqrt(a1 * a1 + b1 * b1)
    C2 = np.sqrt(a2 * a2 + b2 * b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / np.maximum(C_bar7 + (25.0 ** 7), 1e-12)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.sqrt(a1p * a1p + b1 * b1)
    C2p = np.sqrt(a2p * a2p + b2 * b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p

    prod_C = C1p * C2p
    dh_raw = h2p - h1p
    dhp = np.where(
        prod_C == 0.0,
        0.0,
        np.where(np.abs(dh_raw) <= 180.0, dh_raw, np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0)),
    )
    dHp = 2.0 * np.sqrt(np.maximum(prod_C, 0.0)) * np.sin(np.radians(0.5 * dhp))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1p + C2p)
    h_sum = h1p + h2p
    h_bar_p = np.where(
        prod_C == 0.0,
        h_sum,
        np.where(np.abs(dh_raw) <= 180.0, 0.5 * h_sum, np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0))),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p ** 7
    RC = 2.0 * np.sqrt(C_bar_p7 / np.maximum(C_bar_p7 + (25.0 ** 7), 1e-12))

    L50_2 = (L_bar_p - 50.0) ** 2
    SL = 1.0 + (0.015 * L50_2) / np.sqrt(20.0 + L50_2)
    SC = 1.0 + 0.045 * C_bar_p
    SH = 1.0 + 0.015 * C_bar_p * T
    RT = -np.sin(np.radians(2.0 * d_theta)) * RC

    tL = dLp / SL
    tC = dCp / SC
    tH = dHp / SH
    de2 = tL * tL + tC * tC + tH * tH + RT * tC * tH
    return np.sqrt(np.maximum(de2, 0.0)).astype(np.float32)


def delight_front_rgba(rgba: np.ndarray, strength: float = 0.65) -> np.ndarray:
    """
    Intrinsic L* flat-value de-lighting of the 0° front RGBA input prior to MV-Adapter
    conditioning. Preserves alpha and dark ink contours while normalizing broad shading gradients.
    """
    out = np.asarray(rgba, dtype=np.uint8).copy()
    if out.ndim != 3 or out.shape[2] != 4:
        raise ValueError("Expected (H, W, 4) RGBA array for de-lighting.")
    fg = out[:, :, 3] > 16
    if int(np.count_nonzero(fg)) < 16:
        return out

    lab = _srgb_to_lab(out[:, :, :3])
    L = lab[:, :, 0]
    non_ink = fg & (L > 18.0)
    if int(np.count_nonzero(non_ink)) < 16:
        return out

    # Local 7x7 box-smoothed luminance proxy inside non-ink foreground
    pad = np.pad(L, 3, mode="edge")
    acc = np.zeros_like(L, dtype=np.float32)
    for dy in range(7):
        for dx in range(7):
            acc += pad[dy : dy + L.shape[0], dx : dx + L.shape[1]]
    local_mean_L = acc / 49.0

    # Highpass gradient magnitude guard so true two-tone edges stay sharp
    grad_y = np.abs(np.diff(L, axis=0, prepend=L[:1, :]))
    grad_x = np.abs(np.diff(L, axis=1, prepend=L[:, :1]))
    flat_fill = non_ink & (grad_x < 9.0) & (grad_y < 9.0)
    if np.any(flat_fill):
        target_L = 0.65 * local_mean_L + 0.35 * float(np.median(L[non_ink]))
        blend = float(np.clip(strength, 0.0, 1.0)) * 0.45
        lab[flat_fill, 0] = np.clip((1.0 - blend) * L[flat_fill] + blend * target_L[flat_fill], 5.0, 99.0)
        delit_rgb = _lab_to_srgb_u8(lab)
        out[flat_fill, :3] = delit_rgb[flat_fill]
    return out


def _get_character_vertical_bands(fg: np.ndarray) -> dict[str, np.ndarray]:
    """Splits foreground mask into canonical vertical part bands (head, torso, lower)."""
    ys, _ = np.nonzero(fg)
    if ys.size == 0:
        return {"head": fg, "torso": fg, "lower": fg}
    y_min = float(ys.min())
    y_max = float(ys.max())
    h_char = max(1.0, y_max - y_min + 1.0)
    yy = np.arange(fg.shape[0], dtype=np.float32)[:, None]
    rel_y = (yy - y_min) / h_char
    return {
        "head": fg & (rel_y <= 0.28),
        "torso": fg & (rel_y > 0.28) & (rel_y <= 0.62),
        "lower": fg & (rel_y > 0.62),
    }


def compute_part_band_lab_targets(
    front_rgba: np.ndarray,
    part_masks: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """
    Computes CIE L*a*b* centroids per vertical/semantic part band from the de-lighted 0° view
    (excluding dark ink outlines).
    """
    fg = front_rgba[:, :, 3] > 16
    lab = _srgb_to_lab(front_rgba[:, :, :3])
    bands = part_masks if part_masks else _get_character_vertical_bands(fg)

    targets: dict[str, np.ndarray] = {}
    for band_name, bmask in bands.items():
        valid = fg & _to_bool_mask(bmask)
        # Prefer non-ink pixels when available
        non_ink = valid & (lab[:, :, 0] > 16.0)
        sample_mask = non_ink if int(np.count_nonzero(non_ink)) >= 8 else valid
        if int(np.count_nonzero(sample_mask)) >= 1:
            targets[band_name] = np.median(lab[sample_mask], axis=0).astype(np.float32)
    return targets


def snap_view_part_band_lab(
    view_rgba: np.ndarray,
    band_lab_targets: dict[str, np.ndarray],
    part_masks: dict[str, np.ndarray] | None = None,
    max_delta_e00: float = 1.5,
) -> tuple[np.ndarray, float]:
    """
    Post-diffusion part-band CIE L*a*b* snap so synthesized 90°/180°/270° views match
    the de-lighted 0° part-band palette within `DeltaE_00 <= max_delta_e00` (default 1.5).
    """
    out = np.asarray(view_rgba, dtype=np.uint8).copy()
    fg = out[:, :, 3] > 16
    if not np.any(fg) or not band_lab_targets:
        return out, 0.0

    lab = _srgb_to_lab(out[:, :, :3])
    bands = part_masks if part_masks else _get_character_vertical_bands(fg)
    worst_de = 0.0

    for band_name, target_lab in band_lab_targets.items():
        bmask = bands.get(band_name)
        if bmask is None:
            continue
        valid = fg & _to_bool_mask(bmask) & (lab[:, :, 0] > 16.0)
        if int(np.count_nonzero(valid)) < 4:
            continue
        px_lab = lab[valid]
        de = compute_delta_e_00(px_lab, np.broadcast_to(target_lab, px_lab.shape))
        # Soft-snap region mean & pull drifting pixels inside max_delta_e00
        band_med = np.median(px_lab, axis=0)
        drift = compute_delta_e_00(band_med[None, :], target_lab[None, :])[0]
        if drift > max_delta_e00:
            alpha_snap = min(1.0, max(0.75, 1.0 - (max_delta_e00 / max(drift, 1e-4))))
            shifted = px_lab + alpha_snap * (target_lab[None, :] - band_med[None, :])
            shifted[:, 0] = np.clip(shifted[:, 0], 0.0, 100.0)
            # Clamp per-pixel residual above max_delta_e00 when close to band palette
            de_after = compute_delta_e_00(shifted, np.broadcast_to(target_lab, shifted.shape))
            over = de_after > max_delta_e00
            if np.any(over) and float(np.median(de)) < 28.0:
                pull = np.clip(1.0 - (max_delta_e00 * 0.85) / np.maximum(de_after[over], 1e-4), 0.0, 1.0)
                shifted[over] = shifted[over] + pull[:, None] * (target_lab[None, :] - shifted[over])
            lab[valid] = shifted
            new_med = np.median(lab[valid], axis=0)
            worst_de = max(worst_de, float(compute_delta_e_00(new_med[None, :], target_lab[None, :])[0]))
        else:
            worst_de = max(worst_de, float(drift))

    snapped_rgb = _lab_to_srgb_u8(lab)
    out[fg, :3] = snapped_rgb[fg]
    return out, round(worst_de, 4)


def compute_posterior_face_ncc(
    front_rgba: np.ndarray,
    back_rgba: np.ndarray,
    face_mask: np.ndarray | None = None,
) -> float:
    """
    Computes Normalized Cross-Correlation (`NCC_back`) between the 0° front head/face ROI
    and the 180° posterior head ROI. Must stay <= 0.08 to prove zero back-face ghosting.
    """
    fg_front = front_rgba[:, :, 3] > 16
    fg_back = back_rgba[:, :, 3] > 16
    if face_mask is not None:
        head_roi = _to_bool_mask(face_mask) & fg_front & fg_back
    else:
        ys, xs = np.nonzero(fg_front)
        if ys.size < 16:
            return 0.0
        y_min, y_max = float(ys.min()), float(ys.max())
        x_min, x_max = float(xs.min()), float(xs.max())
        h_char = max(1.0, y_max - y_min + 1.0)
        w_char = max(1.0, x_max - x_min + 1.0)
        yy, xx = np.mgrid[0 : front_rgba.shape[0], 0 : front_rgba.shape[1]].astype(np.float32)
        cx = 0.5 * (x_min + x_max)
        head_roi = (
            fg_front
            & fg_back
            & (yy >= y_min + 0.04 * h_char)
            & (yy <= y_min + 0.25 * h_char)
            & (np.abs(xx - cx) <= 0.26 * w_char)
        )

    if int(np.count_nonzero(head_roi)) < 16:
        return 0.0

    lum_f = (
        0.299 * front_rgba[:, :, 0].astype(np.float32)
        + 0.587 * front_rgba[:, :, 1].astype(np.float32)
        + 0.114 * front_rgba[:, :, 2].astype(np.float32)
    )
    lum_b = (
        0.299 * back_rgba[:, :, 0].astype(np.float32)
        + 0.587 * back_rgba[:, :, 1].astype(np.float32)
        + 0.114 * back_rgba[:, :, 2].astype(np.float32)
    )

    f_vals = lum_f[head_roi]
    b_vals = lum_b[head_roi]
    f_zm = f_vals - float(np.mean(f_vals))
    b_zm = b_vals - float(np.mean(b_vals))
    denom = float(np.sqrt(np.sum(f_zm * f_zm) * np.sum(b_zm * b_zm)))
    if denom < 1e-6:
        return 0.0
    ncc = float(np.sum(f_zm * b_zm) / denom)
    return round(max(0.0, ncc), 6)


def apply_posterior_face_and_shirt_veto(
    front_rgba: np.ndarray,
    back_rgba: np.ndarray,
    *,
    guided_back_override: bool = False,
    back_palette_or_view: Any = None,
    face_mask: np.ndarray | None = None,
    ncc_threshold: float = NCC_BACK_MAX_THRESHOLD,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Enforces posterior face & shirt/tie vetoes on the 180° back view unless explicitly
    overridden by user `guidedViews` (180°) or `backPaletteOrView`:
      1. Face Veto: if `NCC_back > 0.08`, fills the posterior head interior cleanly from
         perimeter crown/hair tone so `NCC_back <= 0.08`.
      2. Dark-Coat / Bright-Center Shirt Veto: if 0° outer torso coat is dark (`L* < 32`)
         and 180° torso center is bright (`L* > 65`), replaces hallucinated back shirt/tie
         with the 0° outer dark-coat CIE Lab tone.
    """
    out = np.asarray(back_rgba, dtype=np.uint8).copy()
    has_override = bool(guided_back_override or back_palette_or_view is not None)
    ncc_before = compute_posterior_face_ncc(front_rgba, out, face_mask=face_mask)

    telemetry: dict[str, Any] = {
        "hasBackOverride": has_override,
        "nccBefore": ncc_before,
        "nccAfter": ncc_before,
        "faceVetoTriggered": False,
        "shirtVetoTriggered": False,
    }
    if has_override:
        return out, telemetry

    fg_front = front_rgba[:, :, 3] > 16
    fg_back = out[:, :, 3] > 16
    ys, xs = np.nonzero(fg_front)
    if ys.size < 16:
        return out, telemetry

    y_min, y_max = float(ys.min()), float(ys.max())
    x_min, x_max = float(xs.min()), float(xs.max())
    h_char = max(1.0, y_max - y_min + 1.0)
    w_char = max(1.0, x_max - x_min + 1.0)
    cx = 0.5 * (x_min + x_max)
    yy, xx = np.mgrid[0 : out.shape[0], 0 : out.shape[1]].astype(np.float32)

    # 1. Posterior Face Veto (NCC_back <= 0.08)
    if ncc_before > ncc_threshold:
        head_roi = (
            _to_bool_mask(face_mask) & fg_back
            if face_mask is not None
            else (
                fg_back
                & (yy >= y_min + 0.04 * h_char)
                & (yy <= y_min + 0.25 * h_char)
                & (np.abs(xx - cx) <= 0.26 * w_char)
            )
        )
        crown_ring = (
            fg_front
            & (yy >= y_min)
            & (yy <= y_min + 0.10 * h_char)
            & (np.abs(xx - cx) <= 0.30 * w_char)
        )
        if np.any(head_roi):
            if int(np.count_nonzero(crown_ring)) >= 8:
                fill_rgb = np.median(front_rgba[crown_ring, :3], axis=0).astype(np.uint8)
            else:
                fill_rgb = np.median(out[head_roi, :3], axis=0).astype(np.uint8)
            out[head_roi, :3] = fill_rgb
            telemetry["faceVetoTriggered"] = True

    # 2. Dark-Coat / Bright-Center Shirt & Tie Veto
    front_lab = _srgb_to_lab(front_rgba[:, :, :3])
    back_lab = _srgb_to_lab(out[:, :, :3])

    torso_band = (yy >= y_min + 0.28 * h_char) & (yy <= y_min + 0.58 * h_char)
    outer_coat_mask = fg_front & torso_band & (np.abs(xx - cx) >= 0.09 * w_char) & (np.abs(xx - cx) <= 0.28 * w_char)
    center_back_mask = fg_back & torso_band & (np.abs(xx - cx) <= 0.14 * w_char)

    if int(np.count_nonzero(outer_coat_mask)) >= 12 and int(np.count_nonzero(center_back_mask)) >= 12:
        front_outer_L = float(np.median(front_lab[outer_coat_mask, 0]))
        back_center_L = float(np.median(back_lab[center_back_mask, 0]))
        if front_outer_L < 32.0 and back_center_L > 65.0:
            coat_rgb = np.median(front_rgba[outer_coat_mask, :3], axis=0).astype(np.uint8)
            bright_back_pixels = fg_back & torso_band & (back_lab[:, :, 0] > 55.0)
            out[bright_back_pixels, :3] = coat_rgb
            telemetry["shirtVetoTriggered"] = True

    telemetry["nccAfter"] = compute_posterior_face_ncc(front_rgba, out, face_mask=face_mask)
    return out, telemetry


def parse_guided_views(
    guided_views: Any,
    width: int,
    height: int,
) -> dict[int, np.ndarray]:
    """
    Parses optional `guidedViews` overrides (`angleDeg: 90 | 180 | 270`) supplied as
    either `{90: img_or_rgba, ...}` or `[{"angleDeg": 90, "image": ...}, ...]`.
    """
    if guided_views is None:
        return {}
    parsed: dict[int, np.ndarray] = {}

    entries: list[tuple[Any, Any]] = []
    if isinstance(guided_views, dict):
        entries = list(guided_views.items())
    elif isinstance(guided_views, (list, tuple)):
        for item in guided_views:
            if isinstance(item, dict) and "angleDeg" in item:
                raw_img = next(
                    (item[k] for k in ("image", "rgba", "dataUrl") if item.get(k) is not None),
                    None,
                )
                entries.append((item["angleDeg"], raw_img))
    else:
        raise ValueError(f"guidedViews must be a dict or list, got {type(guided_views).__name__}")

    for raw_angle, raw_img in entries:
        if raw_img is None:
            continue
        try:
            angle = int(raw_angle)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid guidedViews angleDeg: {raw_angle!r}") from exc
        if angle not in (90, 180, 270):
            raise ValueError(f"guidedViews angleDeg must be 90, 180, or 270, got {angle}")
        rgba, _ = normalize_silhouette_input(image=raw_img, width=width, height=height)
        if rgba.shape[0] != height or rgba.shape[1] != width:
            if HAS_PIL and Image is not None:
                rgba = np.asarray(
                    Image.fromarray(rgba, mode="RGBA").resize((width, height)),
                    dtype=np.uint8,
                )
            else:
                ys = np.rint(np.linspace(0, rgba.shape[0] - 1, height)).astype(np.int32)
                xs = np.rint(np.linspace(0, rgba.shape[1] - 1, width)).astype(np.int32)
                rgba = rgba[ys[:, None], xs[None, :]]
        parsed[angle] = rgba
    return parsed


def align_rgba_view_to_landmarks(
    rgba_view: np.ndarray,
    reference_landmarks: dict[str, float],
    target_cx: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], float]:
    """
    Aligns an RGBA view vertically across `(eye_y, hip_y, ankle_y)` and horizontally
    to `target_cx` within `±1.0 px`, preserving RGB colors and alpha mask cleanly.
    """
    rgba = np.asarray(rgba_view, dtype=np.uint8)
    src_mask = rgba[:, :, 3] > 16
    aligned_mask, aligned_lm, err_px = align_view_to_landmarks(
        src_mask,
        reference_landmarks=reference_landmarks,
        target_cx=target_cx,
    )
    src_metrics = extract_silhouette_metrics(src_mask)
    dst_metrics = extract_silhouette_metrics(aligned_mask)

    h, w = src_mask.shape
    src_y0 = src_metrics["bbox"][1]
    src_y1 = src_metrics["bbox"][3]
    dst_y0 = dst_metrics["bbox"][1]
    dst_y1 = dst_metrics["bbox"][3]
    sy = max(0.2, (dst_y1 - dst_y0 + 1.0) / max(1.0, src_y1 - src_y0 + 1.0))
    dx = dst_metrics["cx"] - src_metrics["cx"]

    ys_dst = np.arange(h, dtype=np.float32)
    xs_dst = np.arange(w, dtype=np.float32)
    y_src = np.clip(np.rint(src_y0 + (ys_dst - dst_y0) / sy).astype(np.int32), 0, h - 1)
    x_src = np.clip(np.rint(xs_dst - dx).astype(np.int32), 0, w - 1)

    warped = rgba[y_src[:, None], x_src[None, :]].copy()
    warped[:, :, 3] = np.where(aligned_mask, np.maximum(warped[:, :, 3], 255), 0).astype(np.uint8)
    return warped, aligned_mask, aligned_lm, err_px


def _synthesize_mv_diffusion_views_cuda(
    rgba: np.ndarray,
    front_mask: np.ndarray,
    tier: str,
) -> dict[int, np.ndarray] | None:
    """
    Runs commercial-safe CUDA multi-view diffusion synthesis using `MV-Adapter` (`Apache-2.0`)
    + `SDXL 1.0` + `LCM-LoRA-SDXL` (`CreativeML Open RAIL++-M`, `6` steps, `guidance=1.0`).
    """
    delit_rgba = delight_front_rgba(rgba)
    res = _synthesize_mv_adapter_4views_cuda(
        delit_rgba=delit_rgba,
        front_mask=front_mask,
        resolution=MV_ULTRA_99_RESOLUTION if tier == "ultra_99" else MV_HERO_RESOLUTION,
        steps=MV_DIFFUSION_STEPS,
        guidance_scale=MV_GUIDANCE_SCALE,
    )
    if res is None:
        return None
    masks: dict[int, np.ndarray] = {}
    for angle in (90, 180, 270):
        if angle in res:
            arr = res[angle]
            masks[angle] = arr[:, :, 3] > 16
    if 90 in masks and 180 in masks:
        masks[45] = _synthesize_canonical_view_mask(
            front_mask=front_mask,
            depth_z=_compute_sdf_depth_profile(front_mask),
            angle_deg=45,
            front_metrics=extract_silhouette_metrics(front_mask),
        )
        return masks
    return None


def _synthesize_mv_adapter_4views_cuda(
    delit_rgba: np.ndarray,
    front_mask: np.ndarray,
    resolution: int = MV_HERO_RESOLUTION,
    steps: int = MV_DIFFUSION_STEPS,
    guidance_scale: float = MV_GUIDANCE_SCALE,
    negative_prompt: str = MV_NEGATIVE_PROMPT,
    timeout_sec: float | None = None,
) -> dict[int, np.ndarray] | None:
    """
    Executes `MV-Adapter (Apache-2.0) + SDXL 1.0 + LCM-LoRA-SDXL` (`6` steps, `guidance=1.0`,
    `768²` Hero / `1024²` `ultra_99`) conditioned on the de-lighted `0°` RGBA input,
    explicitly loading `mvadapter_i2mv_sdxl.safetensors` and passing 4-view camera poses
    (`0°/90°/180°/270°`) with bounded stage timeout + `finally:` CUDA cleanup.
    """
    allow_cpu_fallback = os.getenv("KAGIT_ALLOW_CPU_FALLBACK", "1").strip() != "0"
    if not _can_use_mv_diffusion_cuda(True) or not HAS_PIL or Image is None:
        if not allow_cpu_fallback:
            raise RuntimeError("MV-Adapter CUDA unavailable with KAGIT_ALLOW_CPU_FALLBACK=0")
        return None
    stage_timeout = float(timeout_sec) if timeout_sec is not None else float(os.getenv("KAGIT_MV_ADAPTER_TIMEOUT_SEC", "45.0"))
    model_source, local_only = _resolve_mv_model_source()
    weights_root = Path(os.getenv("KAGIT_MODEL_WEIGHTS_DIR", "/weights"))
    sdxl_local = weights_root / "sdxl-base-1.0"
    base_source = (
        str(sdxl_local)
        if sdxl_local.is_dir() and (sdxl_local / "model_index.json").is_file()
        else (model_source if (Path(model_source) / "model_index.json").is_file() else SDXL_BASE_MODEL_ID)
    )
    mv_weights_path = _find_mv_adapter_weights_file(model_source)

    pipe: Any = None
    try:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        pipe_cls = getattr(diffusers, "DiffusionPipeline", None)
        if pipe_cls is None:
            if not allow_cpu_fallback:
                raise RuntimeError("diffusers.DiffusionPipeline unavailable with KAGIT_ALLOW_CPU_FALLBACK=0")
            return None
        try:
            from mvadapter.pipelines.pipeline_mvadapter_i2mv_sdxl import MVAdapterI2MVSDXLPipeline  # type: ignore
            if getattr(pipe_cls, "__name__", "") == "DiffusionPipeline":
                pipe_cls = MVAdapterI2MVSDXLPipeline
        except Exception:
            pass
        pipe = pipe_cls.from_pretrained(
            base_source,
            torch_dtype=dtype,
            local_files_only=local_only or (base_source == str(sdxl_local)),
        ).to("cuda")
        if hasattr(pipe, "cond_encoder") and pipe.cond_encoder is not None:
            pipe.cond_encoder.to(device="cuda", dtype=dtype)

        # Attach MV-Adapter i2mv SDXL adapter weights BEFORE LoRA so UNet keys aren't PEFT-wrapped yet
        if hasattr(pipe, "init_custom_adapter"):
            try:
                pipe.init_custom_adapter(num_views=4)
            except TypeError:
                pipe.init_custom_adapter()
        if mv_weights_path is not None:
            if hasattr(pipe, "load_custom_adapter"):
                pipe.load_custom_adapter(str(mv_weights_path.parent), weight_name=mv_weights_path.name)
            elif hasattr(pipe, "load_mv_adapter"):
                pipe.load_mv_adapter(str(mv_weights_path))
            elif hasattr(pipe, "load_lora_weights"):
                pipe.load_lora_weights(str(mv_weights_path.parent), weight_name=mv_weights_path.name, local_files_only=True)

        # Attach LCM-LoRA-SDXL weights AFTER custom adapter init
        if hasattr(pipe, "load_lora_weights"):
            lcm_local = weights_root / "lcm-lora-sdxl"
            if lcm_local.is_dir():
                lcm_files = sorted(lcm_local.glob("*.safetensors")) or sorted(lcm_local.glob("*.bin"))
                if lcm_files:
                    pipe.load_lora_weights(str(lcm_local), weight_name=lcm_files[0].name, local_files_only=True)
        if hasattr(pipe, "to"):
            try:
                pipe.to(device="cuda", dtype=dtype)
            except TypeError:
                pipe.to("cuda")
        if hasattr(pipe, "cond_encoder") and pipe.cond_encoder is not None:
            pipe.cond_encoder.to(device="cuda", dtype=dtype)

        src_pil = Image.fromarray(delit_rgba, mode="RGBA")
        w, h = src_pil.size
        side = max(w, h)
        if w != h:
            sq_pil = Image.new("RGBA", (side, side), (0, 0, 0, 0))
            pad_x = (side - w) // 2
            pad_y = (side - h) // 2
            sq_pil.paste(src_pil, (pad_x, pad_y))
            pil_in = sq_pil.resize((resolution, resolution), Image.Resampling.LANCZOS)
        else:
            pad_x, pad_y = 0, 0
            pil_in = src_pil.resize((resolution, resolution), Image.Resampling.LANCZOS)
        ref_rgb = Image.alpha_composite(
            Image.new("RGBA", pil_in.size, (255, 255, 255, 255)),
            pil_in,
        ).convert("RGB")
        camera_azimuths = [0, 90, 180, 270]
        camera_poses = [
            {"azimuth_deg": 0.0, "elevation_deg": 0.0},
            {"azimuth_deg": 90.0, "elevation_deg": 0.0},
            {"azimuth_deg": 180.0, "elevation_deg": 0.0},
            {"azimuth_deg": 270.0, "elevation_deg": 0.0},
        ]

        control_imgs: Any = [pil_in] * 4
        is_mv_adapter_pipe = type(pipe).__name__ == "MVAdapterI2MVSDXLPipeline"
        if is_mv_adapter_pipe:
            # Pure-PyTorch per-pixel orthographic Plucker ray embeddings (avoids nvdiffrast)
            up_vec = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device="cuda")
            res_i = int(resolution)
            coords = (torch.arange(res_i, dtype=torch.float32, device="cuda") + 0.5) / float(res_i) * 2.0 - 1.0
            grid_v, grid_u = torch.meshgrid(coords, coords, indexing="ij")  # (H, W)
            plucker_list: list[Any] = []
            for az_deg in camera_azimuths:
                az_rad = math.radians(float(az_deg - 90.0))
                cam_pos_w = torch.tensor(
                    [1.8 * math.cos(az_rad), 1.8 * math.sin(az_rad), 0.0],
                    dtype=torch.float32,
                    device="cuda",
                )
                fwd = -cam_pos_w / torch.linalg.norm(cam_pos_w)
                right = torch.linalg.cross(fwd, up_vec)
                right = right / torch.linalg.norm(right)
                cam_up = torch.linalg.cross(right, fwd)
                c2w = torch.eye(4, dtype=torch.float32, device="cuda")
                c2w[:3, 0] = right
                c2w[:3, 1] = cam_up
                c2w[:3, 2] = -fwd
                c2w[:3, 3] = cam_pos_w
                w2c = torch.linalg.inv(c2w)
                w2c[1, :] *= -1.0
                w2c[2, :] *= -1.0
                r_cv, t_cv = w2c[:3, :3], w2c[:3, 3]
                cam_pos_cv = -(r_cv.T @ t_cv)  # (3,)
                view_dir = r_cv.T @ torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device="cuda")  # (3,)
                # Per-pixel orthographic ray origin in world space: cam_pos_cv + r_cv^T @ [u, v, 0]
                ray_o = (
                    cam_pos_cv[:, None, None]
                    + r_cv[0, :, None, None] * grid_u[None, :, :]
                    + r_cv[1, :, None, None] * grid_v[None, :, :]
                )  # (3, H, W)
                ray_d = view_dir[:, None, None].expand(3, res_i, res_i)  # (3, H, W)
                moment = torch.linalg.cross(ray_o, ray_d, dim=0)  # (3, H, W)
                plucker = torch.cat([ray_d, moment], dim=0)  # (6, H, W)
                plucker_list.append(plucker)
            plucker_embeds = torch.stack(plucker_list, dim=0)
            control_imgs = ((plucker_embeds + 1.0) / 2.0).clamp(0, 1).to(dtype=dtype, device="cuda")

        call_kwargs: dict[str, Any] = {
            "num_inference_steps": int(steps),
            "guidance_scale": float(guidance_scale),
            "negative_prompt": negative_prompt,
            "height": int(resolution),
            "width": int(resolution),
        }
        if not is_mv_adapter_pipe:
            call_kwargs["image"] = pil_in
        # Pass 4-view conditioning & camera poses when supported by pipeline signature
        try:
            sig = inspect.signature(pipe.__call__)
            params = sig.parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if accepts_var_kw or "num_images_per_prompt" in params:
                call_kwargs["num_images_per_prompt"] = 4
            if not is_mv_adapter_pipe and (accepts_var_kw or "num_views" in params):
                call_kwargs["num_views"] = 4
            if accepts_var_kw or "reference_image" in params:
                call_kwargs["reference_image"] = ref_rgb if is_mv_adapter_pipe else pil_in
            if accepts_var_kw or "control_image" in params:
                call_kwargs["control_image"] = control_imgs
            if is_mv_adapter_pipe:
                call_kwargs["control_conditioning_scale"] = 1.0
                call_kwargs["reference_conditioning_scale"] = 1.0
                call_kwargs["prompt"] = "turnaround character sheet, clean background"
            else:
                if accepts_var_kw or "azimuth_deg" in params:
                    call_kwargs["azimuth_deg"] = camera_azimuths
                if accepts_var_kw or "camera_poses" in params:
                    call_kwargs["camera_poses"] = camera_poses
                if accepts_var_kw or "prompt" in params:
                    call_kwargs["prompt"] = [
                        "front view turnaround character sheet, clean background",
                        "left side 90 degree profile turnaround character sheet, clean background",
                        "back 180 degree rear view turnaround character sheet, no face, clean background",
                        "right side 270 degree profile turnaround character sheet, clean background",
                    ]
        except (ValueError, TypeError):
            call_kwargs["num_images_per_prompt"] = 4

        def _run_pipe() -> Any:
            with torch.inference_mode():
                return pipe(**call_kwargs)

        out = _run_mv_with_stage_timeout(_run_pipe, stage_timeout)
        images = getattr(out, "images", None) or []
        if len(images) < 4:
            if not allow_cpu_fallback:
                raise RuntimeError(f"MV-Adapter returned {len(images)} views (< 4) with KAGIT_ALLOW_CPU_FALLBACK=0")
            return None
        h, w = front_mask.shape
        ref_metrics = extract_silhouette_metrics(front_mask)
        ref_landmarks = {
            "eye_y": ref_metrics["eye_y"],
            "hip_y": ref_metrics["hip_y"],
            "ankle_y": ref_metrics["ankle_y"],
            "y_min": ref_metrics["bbox"][1],
        }
        ref_cx = float(ref_metrics["cx"])
        synthesized: dict[int, np.ndarray] = {0: delit_rgba.copy()}
        for angle, img_out in zip((90, 180, 270), images[1:4]):
            if w != h:
                sq_out = img_out.convert("RGBA").resize((side, side), Image.Resampling.LANCZOS)
                resized = sq_out.crop((pad_x, pad_y, pad_x + w, pad_y + h))
            else:
                resized = img_out.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
            arr = np.asarray(resized, dtype=np.uint8).copy()
            # MV-Adapter (SDXL) outputs opaque RGB (alpha=255 everywhere); strip uniform border background
            # via border-flood-fill BFS so interior whites (eyes, teeth, shirts) are preserved.
            if float(np.mean(arr[:, :, 3] > 240)) > 0.96:
                border_px = np.concatenate(
                    [arr[0, :, :3], arr[-1, :, :3], arr[:, 0, :3], arr[:, -1, :3]],
                    axis=0,
                ).astype(np.float32)
                bg_rgb = np.median(border_px, axis=0)
                dist_bg = np.linalg.norm(arr[:, :, :3].astype(np.float32) - bg_rgb[None, None, :], axis=2)
                bg_candidate = dist_bg <= 22.0
                from collections import deque
                visited = np.zeros((h, w), dtype=bool)
                q: deque[tuple[int, int]] = deque()
                for x in range(w):
                    if bg_candidate[0, x] and not visited[0, x]:
                        visited[0, x] = True
                        q.append((0, x))
                    if bg_candidate[h - 1, x] and not visited[h - 1, x]:
                        visited[h - 1, x] = True
                        q.append((h - 1, x))
                for y in range(h):
                    if bg_candidate[y, 0] and not visited[y, 0]:
                        visited[y, 0] = True
                        q.append((y, 0))
                    if bg_candidate[y, w - 1] and not visited[y, w - 1]:
                        visited[y, w - 1] = True
                        q.append((y, w - 1))
                while q:
                    cy, cx = q.popleft()
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and bg_candidate[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
                fg = ~visited
                if int(np.count_nonzero(fg)) < 16:
                    fg = np.any(arr[:, :, :3] < 240, axis=2)
                arr[:, :, 3] = np.where(fg, 255, 0).astype(np.uint8)
            else:
                fg = arr[:, :, 3] > 16
            if int(np.count_nonzero(fg)) >= 16:
                aligned_rgba, _, _, _ = align_rgba_view_to_landmarks(
                    arr,
                    reference_landmarks=ref_landmarks,
                    target_cx=ref_cx,
                )
                synthesized[angle] = aligned_rgba
        if len(synthesized) != 4 and not allow_cpu_fallback:
            raise RuntimeError("MV-Adapter produced incomplete 4-view turnaround with KAGIT_ALLOW_CPU_FALLBACK=0")
        return synthesized if len(synthesized) == 4 else None
    except Exception as exc:
        if _is_cuda_oom_error(exc):
            if not allow_cpu_fallback:
                raise
            return None
        if not allow_cpu_fallback:
            raise
        return None
    finally:
        _cleanup_mv_cuda_pipeline(pipe)


def _synthesize_mv_adapter_4views_cpu(
    delit_rgba: np.ndarray,
    front_mask: np.ndarray,
    depth_z: np.ndarray,
    front_metrics: dict[str, Any],
) -> dict[int, np.ndarray]:
    """
    Deterministic CPU fallback for 4-view (`0°/90°/180°/270°`) orthographic synthesis
    conditioned on de-lighted `0°`. Ensures `180°` back view never copies front facial
    eyes/mouth or front shirt/tie openings.
    """
    h, w = front_mask.shape
    cx = float(front_metrics["cx"])
    y_min, _, y_max = front_metrics["bbox"][1], front_metrics["bbox"][2], front_metrics["bbox"][3]
    char_h = max(1.0, y_max - y_min + 1.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Extract per-row outer coat/fill color (avoiding bright center shirt/face features)
    front_lab = _srgb_to_lab(delit_rgba[:, :, :3])
    row_colors = np.zeros((h, 3), dtype=np.uint8)
    global_fg_rgb = np.median(delit_rgba[front_mask, :3], axis=0).astype(np.uint8) if np.any(front_mask) else np.array([128, 128, 128], dtype=np.uint8)

    for r in range(h):
        cols = np.nonzero(front_mask[r])[0]
        if cols.size == 0:
            row_colors[r] = global_fg_rgb
            continue
        # Outer 30% perimeter pixels capture hair/coat/trousers without front face/tie
        k = max(1, cols.size // 4)
        outer_cols = np.concatenate([cols[:k], cols[-k:]])
        row_px = delit_rgba[r, outer_cols, :3]
        row_l = front_lab[r, outer_cols, 0]
        non_ink = row_l > 14.0
        sample = row_px[non_ink] if np.any(non_ink) else row_px
        row_colors[r] = np.median(sample, axis=0).astype(np.uint8)

    views: dict[int, np.ndarray] = {0: delit_rgba.copy()}
    for angle in (90, 180, 270):
        mask_a = _synthesize_canonical_view_mask(
            front_mask=front_mask,
            depth_z=depth_z,
            angle_deg=angle,
            front_metrics=front_metrics,
        )
        view_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        if angle == 180:
            # Mirror horizontally, then paint clean posterior silhouette using outer coat/crown tones
            src_x = np.clip(np.rint(2.0 * cx - xx[0]).astype(np.int32), 0, w - 1)
            mirrored = delit_rgba[:, src_x].copy()
            view_rgba[mask_a, :3] = mirrored[mask_a, :3]
            # Sanitize head/face & upper torso center using clean row perimeter colors
            head_or_torso = mask_a & (yy <= y_min + 0.58 * char_h)
            if np.any(head_or_torso):
                ys_ht, xs_ht = np.nonzero(head_or_torso)
                view_rgba[ys_ht, xs_ht, :3] = row_colors[ys_ht]
        else:
            ys_s, xs_s = np.nonzero(mask_a)
            view_rgba[ys_s, xs_s, :3] = row_colors[ys_s]
        view_rgba[mask_a, 3] = 255
        views[angle] = view_rgba
    return views


class TurnaroundGenerator:
    """
    Zero-Template Canonical 4-View Orthographic Turnaround Planner & Generator.
    Supports both canonical (0/45/90/180) and commercial-safe MV-Adapter (SDXL 1.0 + LCM-LoRA-SDXL)
    4-view (0/90/180/270) synthesis conditioned on de-lighted 0° input.
    """

    def __init__(self, use_gpu: bool = True) -> None:
        self.use_gpu = bool(use_gpu)
        self.has_neural_backend = _can_use_mv_diffusion_cuda(self.use_gpu)
        self.backend = "mv-diffusion-cuda" if self.has_neural_backend else "numpy-orthographic"

    def generate(
        self,
        image: Any = None,
        tier: str = "hero_3d",
        zero_template: bool = True,
        width: int = DEFAULT_CANVAS_SIZE[0],
        height: int = DEFAULT_CANVAS_SIZE[1],
        include_arrays: bool = False,
        view_mode: str = "canonical",
        quality_profile: str | None = None,
        guided_views: Any = None,
        back_palette_or_view: Any = None,
        part_masks: dict[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        validate_zero_template_flag(zero_template)
        normalized_tier = _normalize_tier(tier)
        if view_mode == "mv_adapter":
            return self.generate_mv_4view(
                image=image,
                tier=normalized_tier,
                quality_profile=quality_profile or normalized_tier,
                zero_template=zero_template,
                width=width,
                height=height,
                include_arrays=include_arrays,
                guided_views=guided_views,
                back_palette_or_view=back_palette_or_view,
                part_masks=part_masks,
            )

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

        neural_views = (
            _synthesize_mv_diffusion_views_cuda(rgba=rgba, front_mask=front_mask, tier=normalized_tier)
            if self.has_neural_backend
            else None
        )
        effective_backend = "mv-diffusion-cuda" if neural_views is not None else "numpy-orthographic"

        views_specs: list[TurnaroundViewSpec] = []
        view_masks: dict[int, np.ndarray] = {}
        max_landmark_error = 0.0

        for angle in CANONICAL_VIEW_ANGLES_DEG:
            if neural_views is not None and angle in neural_views:
                raw_view_mask = neural_views[angle]
            else:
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
            "backend": effective_backend,
        }

        if include_arrays:
            manifest["rgba"] = rgba
            manifest["frontMask"] = front_mask
            manifest["depthProfile"] = depth_z
            manifest["viewMasks"] = view_masks

        return manifest

    def generate_mv_4view(
        self,
        image: Any = None,
        tier: str = "hero_3d",
        quality_profile: str = "hero_3d",
        zero_template: bool = True,
        width: int = DEFAULT_CANVAS_SIZE[0],
        height: int = DEFAULT_CANVAS_SIZE[1],
        include_arrays: bool = False,
        guided_views: Any = None,
        back_palette_or_view: Any = None,
        part_masks: dict[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """
        Commercial-safe `MV-Adapter (Apache-2.0) + SDXL 1.0 + LCM-LoRA-SDXL` 4-view
        (`0° / 90° / 180° / 270°`, `6` steps, `guidance=1.0`, `768²` Hero / `1024²` `ultra_99`)
        synthesis conditioned on de-lighted `0°`, with post-diffusion part-band CIE Lab snap,
        optional `guidedViews` overrides, and posterior face & shirt/tie vetoes.
        """
        validate_zero_template_flag(zero_template)
        normalized_tier = _normalize_tier(tier)
        is_ultra = str(quality_profile).strip().lower() == "ultra_99"
        mv_res = MV_ULTRA_99_RESOLUTION if is_ultra else MV_HERO_RESOLUTION

        rgba, front_mask = normalize_silhouette_input(image=image, width=width, height=height)
        actual_h, actual_w = front_mask.shape
        delit_rgba = delight_front_rgba(rgba)

        ref_metrics = extract_silhouette_metrics(front_mask)
        ref_landmarks = {
            "eye_y": ref_metrics["eye_y"],
            "hip_y": ref_metrics["hip_y"],
            "ankle_y": ref_metrics["ankle_y"],
            "y_min": ref_metrics["bbox"][1],
        }
        target_cx = ref_metrics["cx"]
        depth_z = _compute_sdf_depth_profile(front_mask)

        guided_map = parse_guided_views(guided_views, width=actual_w, height=actual_h)
        cuda_views = (
            _synthesize_mv_adapter_4views_cuda(
                delit_rgba=delit_rgba,
                front_mask=front_mask,
                resolution=mv_res,
                steps=MV_DIFFUSION_STEPS,
                guidance_scale=MV_GUIDANCE_SCALE,
                negative_prompt=MV_NEGATIVE_PROMPT,
            )
            if self.has_neural_backend
            else None
        )
        if self.has_neural_backend and cuda_views is None and os.getenv("KAGIT_ALLOW_CPU_FALLBACK", "1").strip() == "0":
            raise RuntimeError("MV-Adapter CUDA turnaround failed with KAGIT_ALLOW_CPU_FALLBACK=0")
        effective_backend = (
            "mv-adapter-sdxl-lcm-cuda" if cuda_views is not None else "numpy-orthographic-mv"
        )
        raw_views = (
            cuda_views
            if cuda_views is not None
            else _synthesize_mv_adapter_4views_cpu(
                delit_rgba=delit_rgba,
                front_mask=front_mask,
                depth_z=depth_z,
                front_metrics=ref_metrics,
            )
        )

        # Front-anchor lock & optional guidedViews override
        raw_views[0] = delit_rgba.copy()
        for g_angle, g_rgba in guided_map.items():
            raw_views[g_angle] = g_rgba

        # Post-diffusion part-band CIE L*a*b* snap against de-lighted 0°
        band_targets = compute_part_band_lab_targets(delit_rgba, part_masks=part_masks)
        max_delta_e00 = 0.0
        for angle in (90, 180, 270):
            if angle in guided_map:
                continue
            snapped_rgba, band_de = snap_view_part_band_lab(
                raw_views[angle],
                band_lab_targets=band_targets,
                part_masks=part_masks,
                max_delta_e00=1.5,
            )
            raw_views[angle] = snapped_rgba
            max_delta_e00 = max(max_delta_e00, band_de)

        # Landmark lock ±1px across all 4 views
        views_specs: list[TurnaroundViewSpec] = []
        view_masks: dict[int, np.ndarray] = {}
        view_images: dict[int, np.ndarray] = {}
        max_landmark_error = 0.0

        for angle in MV_CANONICAL_ANGLES_DEG:
            if angle == 0:
                aligned_rgba = raw_views[0]
                aligned_mask = front_mask
                aligned_metrics = ref_metrics
                err_px = 0.0
            else:
                aligned_rgba, aligned_mask, _, err_px = align_rgba_view_to_landmarks(
                    raw_views[angle],
                    reference_landmarks=ref_landmarks,
                    target_cx=target_cx,
                )
                aligned_metrics = extract_silhouette_metrics(aligned_mask)

            max_landmark_error = max(max_landmark_error, err_px)
            view_masks[angle] = aligned_mask
            view_images[angle] = aligned_rgba
            views_specs.append(
                TurnaroundViewSpec(
                    angle_deg=angle,
                    name=MV_CANONICAL_VIEW_NAMES[angle],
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

        # Posterior face NCC <= 0.08 & dark-coat / bright-center shirt veto
        face_mask = part_masks.get("face") if part_masks else None
        vetoed_back, veto_telemetry = apply_posterior_face_and_shirt_veto(
            view_images[0],
            view_images[180],
            guided_back_override=(180 in guided_map),
            back_palette_or_view=back_palette_or_view,
            face_mask=face_mask,
            ncc_threshold=NCC_BACK_MAX_THRESHOLD,
        )
        view_images[180] = vetoed_back
        ncc_face_back = float(veto_telemetry["nccAfter"])

        manifest: dict[str, Any] = {
            "zeroTemplate": True,
            "tier": normalized_tier,
            "qualityProfile": "ultra_99" if is_ultra else normalized_tier,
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
            "guidedAnglesApplied": sorted(guided_map.keys()),
            "nccFaceBack": ncc_face_back,
            "nccBackThreshold": NCC_BACK_MAX_THRESHOLD,
            "posteriorVeto": veto_telemetry,
            "maxDeltaE00": max_delta_e00,
            "mvAdapterConfig": {
                "adapterModelId": MV_ADAPTER_MODEL_ID,
                "baseModelId": SDXL_BASE_MODEL_ID,
                "lcmLoraId": LCM_LORA_SDXL_MODEL_ID,
                "steps": MV_DIFFUSION_STEPS,
                "guidanceScale": MV_GUIDANCE_SCALE,
                "resolution": mv_res,
                "anglesDeg": list(MV_CANONICAL_ANGLES_DEG),
                "negativePrompt": MV_NEGATIVE_PROMPT,
                "commercialSafeLicense": "Apache-2.0 + Open RAIL++-M",
            },
            "depthSummary": {
                "maxThicknessPx": round(float(np.max(depth_z)) * 2.0, 4),
                "meanDepthPx": round(
                    float(np.mean(depth_z[front_mask])) if np.any(front_mask) else 0.0,
                    4,
                ),
            },
            "backend": effective_backend,
        }

        if include_arrays:
            manifest["rgba"] = delit_rgba
            manifest["rawRgba"] = rgba
            manifest["frontMask"] = front_mask
            manifest["depthProfile"] = depth_z
            manifest["viewMasks"] = view_masks
            manifest["viewImages"] = view_images

        return manifest


def generate_turnaround_manifest(
    image: Any = None,
    tier: str = "hero_3d",
    zero_template: bool = True,
    width: int = DEFAULT_CANVAS_SIZE[0],
    height: int = DEFAULT_CANVAS_SIZE[1],
    include_arrays: bool = False,
    view_mode: str = "canonical",
    quality_profile: str | None = None,
    guided_views: Any = None,
    back_palette_or_view: Any = None,
    part_masks: dict[str, np.ndarray] | None = None,
    use_gpu: bool | None = None,
) -> dict[str, Any]:
    """Top-level procedural helper for generating the 4-view canonical turnaround manifest."""
    generator = TurnaroundGenerator(use_gpu=use_gpu) if use_gpu is not None else TurnaroundGenerator()
    return generator.generate(
        image=image,
        tier=tier,
        zero_template=zero_template,
        width=width,
        height=height,
        include_arrays=include_arrays,
        view_mode=view_mode,
        quality_profile=quality_profile,
        guided_views=guided_views,
        back_palette_or_view=back_palette_or_view,
        part_masks=part_masks,
    )


def generate_mv_adapter_turnaround(
    image: Any = None,
    tier: str = "hero_3d",
    quality_profile: str = "hero_3d",
    zero_template: bool = True,
    width: int = DEFAULT_CANVAS_SIZE[0],
    height: int = DEFAULT_CANVAS_SIZE[1],
    include_arrays: bool = True,
    guided_views: Any = None,
    back_palette_or_view: Any = None,
    part_masks: dict[str, np.ndarray] | None = None,
    use_gpu: bool = True,
) -> dict[str, Any]:
    """Top-level helper for MV-Adapter (SDXL 1.0 + LCM-LoRA-SDXL) 4-view (0/90/180/270) synthesis."""
    generator = TurnaroundGenerator(use_gpu=use_gpu)
    return generator.generate_mv_4view(
        image=image,
        tier=tier,
        quality_profile=quality_profile,
        zero_template=zero_template,
        width=width,
        height=height,
        include_arrays=include_arrays,
        guided_views=guided_views,
        back_palette_or_view=back_palette_or_view,
        part_masks=part_masks,
    )


def canvas_xy_to_fg_bbox_norm(
    xy_px: tuple[float, float] | list[float],
    fg_bbox: tuple[int, int, int, int] | list[int],
) -> list[float]:
    """
    Converts pixel coordinates `(x, y)` on a canonical `size x size` canvas into
    tight foreground-bbox normalized coordinates `[mx_fg, my_fg]` matching
    `clean_stage3_blender_quad.py:647-648` (`mouth_center_norm_xy`).
    """
    x0, y0, x1, y1 = [float(v) for v in fg_bbox]
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    nx = float(np.clip((float(xy_px[0]) - x0) / bw, 0.0, 1.0))
    ny = float(np.clip((float(xy_px[1]) - y0) / bh, 0.0, 1.0))
    return [round(nx, 6), round(ny, 6)]


def fg_bbox_norm_to_canvas_xy(
    norm_xy: tuple[float, float] | list[float],
    fg_bbox: tuple[int, int, int, int] | list[int],
) -> list[float]:
    """Inverse of `canvas_xy_to_fg_bbox_norm` (round-trip error < 0.01 px)."""
    x0, y0, x1, y1 = [float(v) for v in fg_bbox]
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    return [round(x0 + float(norm_xy[0]) * bw, 4), round(y0 + float(norm_xy[1]) * bh, 4)]


def compute_head_face_alignment_transform(
    orig_face_bbox_px: tuple[float, float, float, float] | list[float],
    apose_face_bbox_px: tuple[float, float, float, float] | list[float],
    *,
    apose_fg_bbox: tuple[int, int, int, int] | list[int],
    mouth_canvas_px: tuple[float, float] | list[float],
    eye_l_canvas_px: tuple[float, float] | list[float],
    eye_r_canvas_px: tuple[float, float] | list[float],
    canvas_size: int = 768,
    rotation_deg: float = 0.0,
) -> dict[str, Any]:
    """
    Computes exact 2D similarity/affine mapping from `original_2d_locked_rgba` head
    coordinates onto `canonical_apose_front_rgba` (`PLAN_CAT1 §4.4`).
    `is_identity` is True ONLY when `abs(scale - 1.0) <= 1e-4`, `hypot(tx, ty) <= 0.25`,
    and `abs(rotation_deg) <= 0.05`.
    """
    ox0, oy0, ox1, oy1 = [float(v) for v in orig_face_bbox_px]
    ax0, ay0, ax1, ay1 = [float(v) for v in apose_face_bbox_px]
    ow = max(1.0, ox1 - ox0)
    oh = max(1.0, oy1 - oy0)
    aw = max(1.0, ax1 - ax0)
    ah = max(1.0, ay1 - ay0)

    scale = 0.5 * ((aw / ow) + (ah / oh))
    ocx, ocy = 0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1)
    acx, acy = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)

    rad = math.radians(float(rotation_deg))
    c_r, s_r = math.cos(rad), math.sin(rad)
    a00 = scale * c_r
    a01 = -scale * s_r
    a10 = scale * s_r
    a11 = scale * c_r
    tx = acx - (a00 * ocx + a01 * ocy)
    ty = acy - (a10 * ocx + a11 * ocy)

    is_identity = bool(
        abs(scale - 1.0) <= 1e-4
        and math.hypot(tx, ty) <= 0.25
        and abs(float(rotation_deg)) <= 0.05
    )

    inv_sz = 1.0 / float(max(1, canvas_size))
    mouth_fg = canvas_xy_to_fg_bbox_norm(mouth_canvas_px, apose_fg_bbox)
    mouth_c = [
        round(float(np.clip(float(mouth_canvas_px[0]) * inv_sz, 0.0, 1.0)), 6),
        round(float(np.clip(float(mouth_canvas_px[1]) * inv_sz, 0.0, 1.0)), 6),
    ]
    eye_l_c = [
        round(float(np.clip(float(eye_l_canvas_px[0]) * inv_sz, 0.0, 1.0)), 6),
        round(float(np.clip(float(eye_l_canvas_px[1]) * inv_sz, 0.0, 1.0)), 6),
    ]
    eye_r_c = [
        round(float(np.clip(float(eye_r_canvas_px[0]) * inv_sz, 0.0, 1.0)), 6),
        round(float(np.clip(float(eye_r_canvas_px[1]) * inv_sz, 0.0, 1.0)), 6),
    ]
    return {
        "affine_2x3": [
            [round(a00, 6), round(a01, 6), round(tx, 4)],
            [round(a10, 6), round(a11, 6), round(ty, 4)],
        ],
        "scale": round(scale, 6),
        "rotation_deg": round(float(rotation_deg), 4),
        "translation_px": [round(tx, 4), round(ty, 4)],
        "orig_face_bbox_norm": [
            round(ox0 * inv_sz, 6),
            round(oy0 * inv_sz, 6),
            round(ox1 * inv_sz, 6),
            round(oy1 * inv_sz, 6),
        ],
        "apose_face_bbox_norm": [
            round(ax0 * inv_sz, 6),
            round(ay0 * inv_sz, 6),
            round(ax1 * inv_sz, 6),
            round(ay1 * inv_sz, 6),
        ],
        "mouth_center_fg_bbox_xy": mouth_fg,
        "mouth_center_canvas_xy": mouth_c,
        "eye_l_canvas_xy": eye_l_c,
        "eye_r_canvas_xy": eye_r_c,
        "is_identity": is_identity,
    }

"""
KÂĞIT Studio — E4: Intrinsic De-Lighting, Crisp "Iro-Tore" Ink Extraction,
Disjoint xatlas / Fallback TEXCOORD_0 Partition, 360° MRF + 6px Seam-Band Poisson Fusion,
BVH Cavity AO, and Canonical 3-Texture Split (`albedoTex`, `uInkAoTex`, `uMaterialCtrlTex`).

All textures obey `flipY = false` (`row = v * (H - 1)`).
Optional dependencies (`cv2`, `scipy`, `numba`, `xatlas`, `trimesh`, `PIL`) are guarded
with clean pure-NumPy fallbacks so both GPU/CPU Modal images and local Windows `.venv`
run deterministically without errors.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io
import math
import time
from typing import Any, Sequence

import numpy as np

try:
    from PIL import Image  # type: ignore

    HAS_PIL = True
except ImportError:
    Image = None
    HAS_PIL = False

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False

try:
    import scipy  # type: ignore
    import scipy.ndimage as ndi  # type: ignore
    import scipy.sparse as sp  # type: ignore
    import scipy.sparse.linalg as spla  # type: ignore
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow  # type: ignore

    HAS_SCIPY = True
except ImportError:
    scipy = None
    ndi = None
    sp = None
    spla = None
    breadth_first_order = None
    maximum_flow = None
    HAS_SCIPY = False

try:
    from numba import njit, prange  # type: ignore

    HAS_NUMBA = True
except ImportError:
    njit = None
    prange = range
    HAS_NUMBA = False

try:
    import xatlas  # type: ignore

    HAS_XATLAS = True
except ImportError:
    xatlas = None
    HAS_XATLAS = False

try:
    import trimesh  # type: ignore

    HAS_TRIMESH = True
except ImportError:
    trimesh = None
    HAS_TRIMESH = False

try:
    from .style_dna import (
        extract_style_dna,
        lab_to_rgb_uint8,
        linear_to_srgb,
        rgb_uint8_to_lab,
        srgb_to_linear,
    )
except ImportError:
    from pipeline.style_dna import (
        extract_style_dna,
        lab_to_rgb_uint8,
        linear_to_srgb,
        rgb_uint8_to_lab,
        srgb_to_linear,
    )


# ============================================================================
# Canonical Disjoint UV & Texture Constants (`flipY = false`)
# ============================================================================

BODY_UV_RECT: tuple[float, float, float, float] = (0.00, 0.00, 0.75, 1.00)
FACE_UV_RECT: tuple[float, float, float, float] = (0.75, 0.00, 1.00, 1.00)

EYE_UV_RECT_L: tuple[float, float, float, float] = (0.75, 0.00, 0.875, 0.125)
EYE_UV_RECT_R: tuple[float, float, float, float] = (0.875, 0.00, 1.00, 0.125)
TEETH_UPPER_UV_RECT: tuple[float, float, float, float] = (0.75, 0.140625, 0.875, 0.265625)
TEETH_LOWER_UV_RECT: tuple[float, float, float, float] = (0.875, 0.140625, 1.00, 0.265625)
TEETH_UV_RECT: tuple[float, float, float, float] = (0.75, 0.140625, 1.00, 0.265625)
BROWS_UV_RECT_L: tuple[float, float, float, float] = (0.75, 0.28125, 0.875, 0.40625)
BROWS_UV_RECT_R: tuple[float, float, float, float] = (0.875, 0.28125, 1.00, 0.40625)
TONGUE_UV_RECT: tuple[float, float, float, float] = (0.75, 0.421875, 0.875, 0.546875)

CAVITY_AO_RADIUS_M: float = 0.045
MRF_GRID_SIZE: int = 128
SEAM_POISSON_BAND_PX: int = 6
GUTTER_DILATION_PX: int = 16
MIN_UV_PAD_PX_AT_1024: int = 16


# ============================================================================
# Dataclasses
# ============================================================================

@dataclass
class DelightedImageResult:
    albedo_srgb: np.ndarray          # (H, W, 3) uint8
    albedo_linear: np.ndarray        # (H, W, 3) float32
    albedo_lab: np.ndarray           # (H, W, 3) float32
    m_ink: np.ndarray                # (H, W) float32 in [0, 1]
    fg_mask: np.ndarray              # (H, W) bool (post-fringe-peel)
    omega_seed: np.ndarray           # (H, W) bool (1px eroded safe seed)
    ext_srgb: np.ndarray             # (H, W, 3) uint8 (16px EDT bled)
    ext_linear: np.ndarray           # (H, W, 3) float32 (16px EDT bled)
    ext_ink: np.ndarray              # (H, W) float32 (1px EDT bled ink)
    part_id_map: np.ndarray          # (H, W) int32
    fringe_peeled_px: int


@dataclass
class DisjointUvResult:
    vertices_split: np.ndarray       # (V', 3) float32
    faces_split: np.ndarray          # (F, 3) uint32
    uv0: np.ndarray                  # (V', 2) float32 in [0, 1], flipY=false
    xref: np.ndarray                 # (V',) int32 -> 0..V_weld-1
    body_face_mask: np.ndarray       # (F,) bool
    facial_face_mask: np.ndarray     # (F,) bool
    facial_part_tags: list[str]      # per-vertex or metadata list
    uv_rects: dict[str, list[float]]
    backend: str


@dataclass
class AlbedoProjectionResult:
    albedo_rgba: np.ndarray          # (H_a, W_a, 4) uint8 sRGB, A=255 OPAQUE
    ink_ao_rgba: np.ndarray          # (H_i, W_i, 4) uint8 linear
    material_ctrl_rgba: np.ndarray   # (H_c, W_c, 4) uint8 linear
    albedo_png: bytes
    ink_ao_png: bytes
    material_ctrl_png: bytes
    uv_result: DisjointUvResult
    material_control_meta: dict[str, Any]
    timings_ms: dict[str, float]


# ============================================================================
# Low-Level Morphology, EDT, Resize & PNG Encoding Helpers
# ============================================================================

def _encode_rgba_png(rgba: np.ndarray, allow_jpeg_over_bytes: int = 0) -> bytes:
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    if HAS_PIL and Image is not None:
        buf = io.BytesIO()
        is_opaque = arr.ndim == 3 and arr.shape[2] == 4 and int(arr[:, :, 3].min()) == 255
        if is_opaque:
            img_rgb = Image.fromarray(arr[:, :, :3], mode="RGB")
            img_rgb.save(buf, format="PNG", optimize=True, compress_level=9)
            png_bytes = buf.getvalue()
            if allow_jpeg_over_bytes > 0 and len(png_bytes) > allow_jpeg_over_bytes:
                best_bytes = png_bytes
                dither_none = getattr(getattr(Image, "Dither", Image), "NONE", 0)
                quant_method = getattr(getattr(Image, "Quantize", Image), "MEDIANCUT", 0)
                for n_colors in (256, 128, 64):
                    qbuf = io.BytesIO()
                    img_pal = img_rgb.quantize(colors=n_colors, method=quant_method, dither=dither_none)
                    img_pal.save(qbuf, format="PNG", optimize=True, compress_level=9)
                    q_bytes = qbuf.getvalue()
                    if len(q_bytes) < len(best_bytes):
                        best_bytes = q_bytes
                    if len(best_bytes) <= allow_jpeg_over_bytes:
                        break
                return best_bytes
            return png_bytes
        Image.fromarray(arr, mode="RGBA").save(buf, format="PNG", optimize=True, compress_level=9)
        return buf.getvalue()
    if HAS_CV2 and cv2 is not None:
        bgra = arr[:, :, [2, 1, 0, 3]]
        ok, enc = cv2.imencode(".png", bgra)
        if ok:
            return bytes(enc.tobytes())
    raise RuntimeError("Neither PIL nor cv2 is available to encode PNG.")


def _edt_2d(mask: np.ndarray, return_indices: bool = False) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    mask_b = np.asarray(mask, dtype=bool)
    h, w = mask_b.shape
    if not np.any(mask_b):
        zeros = np.zeros((h, w), dtype=np.float32)
        if return_indices:
            yy, xx = np.indices((h, w), dtype=np.int32)
            return zeros, (yy, xx)
        return zeros, None
    if np.all(mask_b) and return_indices:
        # Still compute distance normally, indices trivial when mask_b is all True?
        #Wait: distance_transform_edt computes distance to ZERO pixels!
        pass
    if HAS_SCIPY and ndi is not None:
        if return_indices:
            dist, inds = ndi.distance_transform_edt(mask_b, return_indices=True)
            return dist.astype(np.float32), (inds[0].astype(np.int32), inds[1].astype(np.int32))
        dist = ndi.distance_transform_edt(mask_b)
        return dist.astype(np.float32), None

    # Pure-NumPy / OpenCV fallback
    if HAS_CV2 and cv2 is not None and not return_indices:
        dist = cv2.distanceTransform(mask_b.astype(np.uint8), cv2.DIST_L2, 5)
        return dist.astype(np.float32), None

    # Vectorized 2-pass chamfer EDT with optional nearest-index tracking
    dist = np.where(mask_b, 1e6, 0.0).astype(np.float32)
    yy, xx = np.indices((h, w), dtype=np.int32)
    iy = yy.copy()
    ix = xx.copy()
    if not np.any(~mask_b):
        return dist, ((iy, ix) if return_indices else None)

    for y in range(h):
        for x in range(w):
            if not mask_b[y, x]:
                continue
            best_d = dist[y, x]
            best_y, best_x = iy[y, x], ix[y, x]
            for dy, dx, step in ((-1, 0, 1.0), (0, -1, 1.0), (-1, -1, 1.4142), (-1, 1, 1.4142)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    cand = dist[ny, nx] + step
                    if cand < best_d:
                        best_d = cand
                        best_y, best_x = iy[ny, nx], ix[ny, nx]
            dist[y, x] = best_d
            iy[y, x], ix[y, x] = best_y, best_x
    for y in range(h - 1, -1, -1):
        for x in range(w - 1, -1, -1):
            if not mask_b[y, x]:
                continue
            best_d = dist[y, x]
            best_y, best_x = iy[y, x], ix[y, x]
            for dy, dx, step in ((1, 0, 1.0), (0, 1, 1.0), (1, -1, 1.4142), (1, 1, 1.4142)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    cand = dist[ny, nx] + step
                    if cand < best_d:
                        best_d = cand
                        best_y, best_x = iy[ny, nx], ix[ny, nx]
            dist[y, x] = best_d
            iy[y, x], ix[y, x] = best_y, best_x
    return dist, ((iy, ix) if return_indices else None)


def _morph_close_gray(img: np.ndarray, ksize: int) -> np.ndarray:
    if HAS_CV2 and cv2 is not None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        return cv2.morphologyEx(img.astype(np.float32), cv2.MORPH_CLOSE, kernel)
    if HAS_SCIPY and ndi is not None:
        return ndi.grey_closing(img.astype(np.float32), size=(ksize, ksize))
    pad = ksize // 2
    h, w = img.shape
    p = np.pad(img, pad, mode="edge")
    dil = np.full((h, w), -np.inf, dtype=np.float32)
    for dy in range(ksize):
        for dx in range(ksize):
            dil = np.maximum(dil, p[dy : dy + h, dx : dx + w])
    pd = np.pad(dil, pad, mode="edge")
    ero = np.full((h, w), np.inf, dtype=np.float32)
    for dy in range(ksize):
        for dx in range(ksize):
            ero = np.minimum(ero, pd[dy : dy + h, dx : dx + w])
    return ero


def _erode_binary_1px(mask: np.ndarray) -> np.ndarray:
    if HAS_CV2 and cv2 is not None:
        return cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    if HAS_SCIPY and ndi is not None:
        return ndi.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool))
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    h, w = mask.shape
    out = np.ones((h, w), dtype=bool)
    for dy in range(3):
        for dx in range(3):
            out &= p[dy : dy + h, dx : dx + w]
    return out


def _min_filter_2d(arr: np.ndarray, ksize: int) -> np.ndarray:
    if HAS_SCIPY and ndi is not None:
        return ndi.minimum_filter(arr, size=ksize)
    if HAS_CV2 and cv2 is not None:
        return cv2.erode(arr.astype(np.float32), np.ones((ksize, ksize), np.uint8))
    pad = ksize // 2
    h, w = arr.shape
    p = np.pad(arr, pad, mode="edge")
    out = np.full((h, w), np.inf, dtype=np.float32)
    for dy in range(ksize):
        for dx in range(ksize):
            out = np.minimum(out, p[dy : dy + h, dx : dx + w])
    return out


def _max_filter_2d(arr: np.ndarray, ksize: int) -> np.ndarray:
    if HAS_SCIPY and ndi is not None:
        return ndi.maximum_filter(arr, size=ksize)
    if HAS_CV2 and cv2 is not None:
        return cv2.dilate(arr.astype(np.float32), np.ones((ksize, ksize), np.uint8))
    pad = ksize // 2
    h, w = arr.shape
    p = np.pad(arr, pad, mode="edge")
    out = np.full((h, w), -np.inf, dtype=np.float32)
    for dy in range(ksize):
        for dx in range(ksize):
            out = np.maximum(out, p[dy : dy + h, dx : dx + w])
    return out


def _box_blur_2d(arr: np.ndarray, ksize: int) -> np.ndarray:
    if HAS_CV2 and cv2 is not None:
        return cv2.blur(arr.astype(np.float32), (ksize, ksize))
    if HAS_SCIPY and ndi is not None:
        return ndi.uniform_filter(arr.astype(np.float32), size=ksize, mode="nearest")
    pad = ksize // 2
    h, w = arr.shape
    p = np.pad(arr.astype(np.float32), pad, mode="edge")
    acc = np.zeros((h, w), dtype=np.float32)
    for dy in range(ksize):
        for dx in range(ksize):
            acc += p[dy : dy + h, dx : dx + w]
    return acc / float(ksize * ksize)


def _gaussian_blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    if HAS_CV2 and cv2 is not None:
        return cv2.GaussianBlur(arr.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    if HAS_SCIPY and ndi is not None:
        return ndi.gaussian_filter(arr.astype(np.float32), sigma=sigma, mode="nearest")
    return _box_blur_2d(arr, 3)


def _dilate_gutter_edt(
    data: np.ndarray,
    valid_mask: np.ndarray,
    radius_px: int = GUTTER_DILATION_PX,
    fill_default: float | Sequence[float] = 0.0,
) -> np.ndarray:
    """Dilates valid UV island pixels outward by `radius_px` using 2D EDT nearest-seed."""
    out = data.copy()
    if not np.any(valid_mask):
        return out
    invalid = ~valid_mask
    if not np.any(invalid):
        return out
    dist, inds = _edt_2d(invalid, return_indices=True)
    assert inds is not None
    iy, ix = inds
    fill_region = invalid & (dist <= float(radius_px))
    out[fill_region] = data[iy[fill_region], ix[fill_region]]
    far_region = invalid & (dist > float(radius_px))
    if np.any(far_region):
        # Smooth bleed far outside with clamped edge colors or default
        out[far_region] = data[iy[far_region], ix[far_region]] if data.ndim == 3 and data.shape[2] == 3 else fill_default
    return out


def _downsample_2x_box(arr: np.ndarray) -> np.ndarray:
    """2x box downsample from 2*H x 2*W -> H x W."""
    h, w = arr.shape[:2]
    h2 = (h // 2) * 2
    w2 = (w // 2) * 2
    trimmed = arr[:h2, :w2]
    if arr.ndim == 2:
        return (
            0.25
            * (
                trimmed[0::2, 0::2].astype(np.float32)
                + trimmed[0::2, 1::2].astype(np.float32)
                + trimmed[1::2, 0::2].astype(np.float32)
                + trimmed[1::2, 1::2].astype(np.float32)
            )
        ).astype(np.float32)
    return (
        0.25
        * (
            trimmed[0::2, 0::2].astype(np.float32)
            + trimmed[0::2, 1::2].astype(np.float32)
            + trimmed[1::2, 0::2].astype(np.float32)
            + trimmed[1::2, 1::2].astype(np.float32)
        )
    ).astype(np.float32)


def _downsample_2x_maxpool(arr: np.ndarray) -> np.ndarray:
    """2x SSAA weighted max-pool preserving crisp 1-2 px ink lines."""
    h, w = arr.shape[:2]
    h2 = (h // 2) * 2
    w2 = (w // 2) * 2
    trimmed = arr[:h2, :w2].astype(np.float32)
    mx = np.maximum(
        np.maximum(trimmed[0::2, 0::2], trimmed[0::2, 1::2]),
        np.maximum(trimmed[1::2, 0::2], trimmed[1::2, 1::2]),
    )
    avg = 0.25 * (trimmed[0::2, 0::2] + trimmed[0::2, 1::2] + trimmed[1::2, 0::2] + trimmed[1::2, 1::2])
    return np.clip(0.75 * mx + 0.25 * avg, 0.0, 1.0).astype(np.float32)


def _resize_array(arr: np.ndarray, out_h: int, out_w: int, linear: bool = True) -> np.ndarray:
    h, w = arr.shape[:2]
    if h == out_h and w == out_w:
        return arr
    if HAS_CV2 and cv2 is not None:
        interp = cv2.INTER_AREA if (out_h < h or out_w < w) else (cv2.INTER_LINEAR if linear else cv2.INTER_NEAREST)
        return cv2.resize(arr, (out_w, out_h), interpolation=interp)
    # Pure-NumPy bilinear / nearest fallback
    if not linear:
        ys = np.clip(np.floor(np.linspace(0, h - 1e-4, out_h)).astype(np.int32), 0, h - 1)
        xs = np.clip(np.floor(np.linspace(0, w - 1e-4, out_w)).astype(np.int32), 0, w - 1)
        return arr[ys[:, None], xs[None, :]]
    ys = np.linspace(0.0, max(0.0, h - 1.0), out_h, dtype=np.float32)
    xs = np.linspace(0.0, max(0.0, w - 1.0), out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    if arr.ndim == 3:
        wy = wy[:, :, None]
        wx = wx[:, :, None]
    f00 = arr[y0[:, None], x0[None, :]].astype(np.float32)
    f01 = arr[y0[:, None], x1[None, :]].astype(np.float32)
    f10 = arr[y1[:, None], x0[None, :]].astype(np.float32)
    f11 = arr[y1[:, None], x1[None, :]].astype(np.float32)
    out = (1.0 - wy) * ((1.0 - wx) * f00 + wx * f01) + wy * ((1.0 - wx) * f10 + wx * f11)
    return out.astype(arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float32)


# ============================================================================
# 1. Intrinsic De-Lighting & Crisp Ink Extraction
# ============================================================================

def _separable_l0_delight(
    lab: np.ndarray,
    fg_mask: np.ndarray,
    delta_e_stop: float = 8.0,
    iters: int = 3,
) -> np.ndarray:
    """
    3-iteration separable 1D L0-inspired gradient minimization with full 3D
    Euclidean DeltaE_76 > 8.0 edge-stop, preserving dark pupils/brows/soles.
    """
    cur = lab.astype(np.float32).copy()
    h, w, _ = cur.shape
    de_stop2 = float(delta_e_stop * delta_e_stop)
    inv_2sig2 = 1.0 / (2.0 * (delta_e_stop * 0.65) ** 2)

    for it in range(iters):
        lam = (0.35 + 0.15 * it) / 3.0
        # Horizontal 1D pass (zero-copy slice views)
        acc_h = np.zeros_like(cur)
        for dx in (1, 2):
            if w <= dx:
                continue
            sw = 1.0 if dx == 1 else 0.45
            diff = cur[:, dx:, :] - cur[:, :-dx, :]
            de2 = diff[:, :, 0] * diff[:, :, 0] + diff[:, :, 1] * diff[:, :, 1] + diff[:, :, 2] * diff[:, :, 2]
            gate = fg_mask[:, dx:] & fg_mask[:, :-dx] & (de2 <= de_stop2)
            wt = np.where(gate, sw * np.exp(-de2 * inv_2sig2), 0.0).astype(np.float32)
            step = (lam * wt)[:, :, None] * diff
            acc_h[:, :-dx, :] += step
            acc_h[:, dx:, :] -= step
        cur = np.where(fg_mask[:, :, None], cur + acc_h, cur)

        # Vertical 1D pass (zero-copy slice views)
        acc_v = np.zeros_like(cur)
        for dy in (1, 2):
            if h <= dy:
                continue
            sw = 1.0 if dy == 1 else 0.45
            diff = cur[dy:, :, :] - cur[:-dy, :, :]
            de2 = diff[:, :, 0] * diff[:, :, 0] + diff[:, :, 1] * diff[:, :, 1] + diff[:, :, 2] * diff[:, :, 2]
            gate = fg_mask[dy:, :] & fg_mask[:-dy, :] & (de2 <= de_stop2)
            wt = np.where(gate, sw * np.exp(-de2 * inv_2sig2), 0.0).astype(np.float32)
            step = (lam * wt)[:, :, None] * diff
            acc_v[:-dy, :, :] += step
            acc_v[dy:, :, :] -= step
        cur = np.where(fg_mask[:, :, None], cur + acc_v, cur)

    return cur


def _bilateral_n7_2pass(lab: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
    """2-pass N_7 (7x7) edge-preserving bilateral filter in CIE L*a*b*."""
    cur = lab.astype(np.float32).copy()
    if HAS_CV2 and cv2 is not None:
        # Scale Lab into float32 BGR-like 3-ch for bilateralFilter
        for _ in range(2):
            flt = cv2.bilateralFilter(cur, d=7, sigmaColor=10.0, sigmaSpace=3.0)
            cur = np.where(fg_mask[:, :, None], flt, cur)
        return cur

    h, w, _ = cur.shape
    sigma_s2 = 2.0 * (2.5 ** 2)
    sigma_c2 = 2.0 * (10.0 ** 2)
    for _ in range(2):
        num = np.zeros_like(cur)
        den = np.zeros((h, w, 1), dtype=np.float32)
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                shifted = np.roll(np.roll(cur, -dy, axis=0), -dx, axis=1)
                fg_s = np.roll(np.roll(fg_mask, -dy, axis=0), -dx, axis=1)
                diff = shifted - cur
                de2 = np.sum(diff * diff, axis=-1, keepdims=True)
                w_sp = math.exp(-(dx * dx + dy * dy) / sigma_s2)
                w_col = np.exp(-de2 / sigma_c2)
                wt = np.where(fg_s[:, :, None], w_sp * w_col, 0.0).astype(np.float32)
                num += wt * shifted
                den += wt
        cur = np.where(fg_mask[:, :, None] & (den > 1e-6), num / np.maximum(den, 1e-6), cur)
    return cur


def _shock_filter_ink(m_ink: np.ndarray, fg_mask: np.ndarray, steps: int = 2) -> np.ndarray:
    """2-step min/max-clamped directional shock filter sharpening M_ink > 0.20."""
    cur = m_ink.astype(np.float32).copy()
    active = fg_mask & (cur > 0.20)
    for _ in range(steps):
        blur = _gaussian_blur_2d(cur, 0.85)
        lap = cur - blur
        dil = _max_filter_2d(cur, 3)
        ero = _min_filter_2d(cur, 3)
        # Positive laplacian -> push toward local max (sharpen ridge peak); negative -> local min
        nxt = np.where(lap >= 0.0, np.minimum(dil, cur + 0.35 * (dil - cur)), np.maximum(ero, cur - 0.35 * (cur - ero)))
        cur = np.where(active, np.clip(nxt, 0.0, 1.0), cur)
    return cur


def delight_and_extract_ink(
    image: Any,
    part_masks: dict[str, np.ndarray] | None = None,
    style_dna: dict[str, Any] | None = None,
) -> DelightedImageResult:
    """
    Runs the full S1-6 / S1-7 intrinsic de-lighting & crisp ink extraction:
      1. Color-aware 2.5 px paper fringe peel before er1 (thin <= 2 px tips preserved)
      2. Dual-scale black-hat + Hessian ridge M_ink with L* < 28 guard & d_fg <= 1.5 clamp
      3. Per-part EDT-seeded thick-stroke ink inpaint + 2-pass N_7 bilateral smoothing
      4. 3-iter separable L_0 (DeltaE_76 > 8.0 stop) + highpass > 0.65 flat clamp + StyleDNA snap + 2-step shock filter
    """
    if HAS_PIL and Image is not None and isinstance(image, Image.Image):
        rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
        pil_img = image
    else:
        arr = np.asarray(image, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 3:
            rgba = np.concatenate([arr, np.full((*arr.shape[:2], 1), 255, dtype=np.uint8)], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            rgba = arr
        else:
            raise ValueError(f"Expected RGB/RGBA image array, got shape {arr.shape}")
        pil_img = Image.fromarray(rgba, mode="RGBA") if (HAS_PIL and Image is not None) else None

    h, w, _ = rgba.shape
    rgb_u8 = rgba[:, :, :3]
    alpha = rgba[:, :, 3]

    # Step 1: Thin-tip-safe foreground & color-aware 2.5 px paper fringe peel BEFORE er1
    fg_200 = alpha >= 200
    d_fg_16, _ = _edt_2d(alpha > 16)
    fg_raw = fg_200 | ((alpha > 16) & (d_fg_16 <= 2.0))
    if not np.any(fg_raw):
        fg_raw = alpha > 0

    d_fg_raw, _ = _edt_2d(fg_raw)
    rgb_lin = srgb_to_linear(rgb_u8.astype(np.float64) / 255.0).astype(np.float32)
    y709 = 0.2126 * rgb_lin[:, :, 0] + 0.7152 * rgb_lin[:, :, 1] + 0.0722 * rgb_lin[:, :, 2]

    interior_safe = d_fg_raw > 2.5
    y_int_safe = np.where(interior_safe, y709, 1.0).astype(np.float32)
    y_int_min = _min_filter_2d(y_int_safe, 7)

    peel_mask = fg_raw & (d_fg_raw <= 2.5) & (y709 > 0.72) & (y_int_min < 0.30)
    fringe_peeled_px = int(peel_mask.sum())
    fg_peeled = fg_raw & (~peel_mask)
    if not np.any(fg_peeled):
        fg_peeled = fg_raw

    d_fg_peeled, _ = _edt_2d(fg_peeled)
    thin_tips = fg_peeled & (d_fg_peeled <= 2.0)
    omega_seed = _erode_binary_1px(fg_peeled) | thin_tips
    if not np.any(omega_seed):
        omega_seed = fg_peeled

    # 16 px EDT bleed of raw source colors
    d_seed, seed_inds = _edt_2d(~omega_seed, return_indices=True)
    assert seed_inds is not None
    sy, sx = seed_inds
    ext_srgb = rgb_u8[sy, sx].astype(np.uint8)
    ext_lin = srgb_to_linear(ext_srgb.astype(np.float64) / 255.0).astype(np.float32)
    ext_lab = rgb_uint8_to_lab(ext_srgb)

    # Step 2: Dual-scale Black-Hat (5x5, 0.75 * 9x9) + Hessian ridge M_ink in [0, 1]
    l_star = ext_lab[:, :, 0].astype(np.float32)
    l_fg_safe = np.where(fg_peeled, l_star, 100.0).astype(np.float32)
    close5 = _morph_close_gray(l_fg_safe, 5)
    close9 = _morph_close_gray(l_fg_safe, 9)
    b_hat = np.maximum(close5 - l_fg_safe, 0.75 * (close9 - l_fg_safe))

    l_smooth = _gaussian_blur_2d(l_fg_safe, 0.85)
    ly, lx = np.gradient(l_smooth)
    lxx = np.gradient(lx, axis=1)
    lxy = np.gradient(lx, axis=0)
    lyy = np.gradient(ly, axis=0)

    trace = lxx + lyy
    disc = np.sqrt(np.maximum(0.0, (lxx - lyy) ** 2 + 4.0 * lxy * lxy))
    e1 = 0.5 * (trace + disc)
    e2 = 0.5 * (trace - disc)
    use_e1 = np.abs(e1) >= np.abs(e2)
    lam1 = np.where(use_e1, e1, e2)
    lam2 = np.where(use_e1, e2, e1)
    h_ridge = np.maximum(0.0, lam1) * np.maximum(0.0, 1.0 - np.abs(lam2) / np.maximum(np.abs(lam1), 1e-3))

    gx_lab = np.diff(ext_lab, axis=1, prepend=ext_lab[:, :1, :])
    gy_lab = np.diff(ext_lab, axis=0, prepend=ext_lab[:1, :, :])
    grad_lab = np.sqrt(np.sum(gx_lab * gx_lab + gy_lab * gy_lab, axis=-1))

    if HAS_CV2 and cv2 is not None:
        l_med11 = cv2.medianBlur(np.clip(l_fg_safe * 2.55, 0, 255).astype(np.uint8), 11).astype(np.float32) / 2.55
    elif HAS_SCIPY and ndi is not None:
        l_med11 = ndi.median_filter(l_fg_safe, size=11)
    else:
        l_med11 = close9

    tau_grad = max(18.0, float(np.percentile(grad_lab[fg_peeled], 88))) if np.any(fg_peeled) else 24.0
    m_ink_raw = np.clip(
        0.65 * np.clip(b_hat / 20.0, 0.0, 1.0)
        + 0.35 * np.clip(h_ridge / 12.0, 0.0, 1.0),
        0.0,
        1.0,
    ).astype(np.float32)

    # Solid-dark-interior guard: L* < 28 & L*_med11 < 28
    solid_dark = (l_star < 28.0) & (l_med11 < 28.0)
    dark_stroke = (b_hat > 12.0) | (grad_lab > tau_grad)
    m_ink = np.where(solid_dark & (~dark_stroke), 0.0, m_ink_raw)

    # Outer boundary clamp: d_fg <= 1.5 px -> 0.0 (delegated to InvertedHullMaterial)
    m_ink = np.where(fg_peeled & (d_fg_peeled > 1.5), m_ink, 0.0).astype(np.float32)

    # Build per-part ID map
    part_id_map = np.zeros((h, w), dtype=np.int32)
    if part_masks:
        for pid, (_, pmask) in enumerate(sorted(part_masks.items()), start=1):
            pm = np.asarray(pmask, dtype=bool)
            if pm.shape == (h, w):
                part_id_map[pm & fg_peeled] = pid
    part_id_map[fg_peeled & (part_id_map == 0)] = 999

    # Step 3: Per-part EDT-seeded thick-stroke ink inpaint (M_ink > 0.35) + 2-pass N_7 bilateral
    ink_thick = fg_peeled & (m_ink > 0.35)
    non_ink = fg_peeled & (m_ink <= 0.35)
    i_tilde_lab = ext_lab.copy()

    if np.any(ink_thick) and np.any(non_ink):
        for pid in np.unique(part_id_map[ink_thick]):
            target_px = ink_thick & (part_id_map == pid)
            valid_part = non_ink & (part_id_map == pid)
            if int(valid_part.sum()) < 4:
                valid_part = non_ink
            _, p_inds = _edt_2d(~valid_part, return_indices=True)
            assert p_inds is not None
            py, px = p_inds
            i_tilde_lab[target_px] = ext_lab[py[target_px], px[target_px]]

    i_tilde_lab = _bilateral_n7_2pass(i_tilde_lab, fg_peeled)

    # Step 4: 3-iter separable L0 gradient minimization with DeltaE_76 > 8.0 edge stop
    delit_lab = _separable_l0_delight(i_tilde_lab, fg_peeled, delta_e_stop=8.0, iters=3)

    # High-pass grain ratio > 0.65 gated flat-value clamping
    l_delit = delit_lab[:, :, 0]
    l_blur5 = _box_blur_2d(l_delit, 5)
    if np.any(fg_peeled):
        e_hp = float(np.std((l_delit - l_blur5)[fg_peeled]))
        sigma_l = float(np.std(l_delit[fg_peeled]))
        grain_ratio = e_hp / max(sigma_l, 1.0)
        if grain_ratio > 0.65:
            l_flat = _box_blur_2d(l_delit, 9)
            flat_gate = fg_peeled & (grad_lab < 8.0)
            delit_lab[:, :, 0] = np.where(flat_gate, 0.45 * l_delit + 0.55 * l_flat, l_delit)

    # StyleDNA v2 CIE Lab centroid smooth snap (non-watercolor regions)
    if style_dna is None and pil_img is not None:
        style_dna = extract_style_dna(pil_img)
    if isinstance(style_dna, dict):
        v2 = style_dna.get("styleDnaV2", {})
        centroids = v2.get("centroids", []) if isinstance(v2, dict) else []
        style_tag = style_dna.get("styleTag", "ink-watercolor")
        if centroids and style_tag != "watercolor" and np.any(fg_peeled):
            c_labs = np.asarray([c["lab"] for c in centroids if "lab" in c], dtype=np.float32)
            if c_labs.ndim == 2 and c_labs.shape[0] > 0:
                fg_lab = delit_lab[fg_peeled]
                diffs = fg_lab[:, None, :] - c_labs[None, :, :]
                de = np.sqrt(np.sum(diffs * diffs, axis=-1))
                nearest_idx = np.argmin(de, axis=1)
                min_de = de[np.arange(fg_lab.shape[0]), nearest_idx]
                t = np.clip((14.0 - min_de) / (14.0 - 5.0), 0.0, 1.0)
                snap_w = (t * t * (3.0 - 2.0 * t)) * 0.45
                delit_lab[fg_peeled] = fg_lab + snap_w[:, None] * (c_labs[nearest_idx] - fg_lab)

    # 2-step directional shock filter sharpening M_ink > 0.20
    m_ink = _shock_filter_ink(m_ink, fg_peeled, steps=2)

    albedo_srgb = lab_to_rgb_uint8(delit_lab)
    albedo_lin = srgb_to_linear(albedo_srgb.astype(np.float64) / 255.0).astype(np.float32)

    # Bleed de-lighted albedo & ink outward cleanly for sampling
    ext_srgb = albedo_srgb[sy, sx]
    ext_lin = albedo_lin[sy, sx]
    d_ink_1, ink_inds = _edt_2d(~omega_seed, return_indices=True)
    assert ink_inds is not None
    iy1, ix1 = ink_inds
    ext_ink = np.where(omega_seed | (d_ink_1 <= 1.5), m_ink[iy1, ix1], 0.0).astype(np.float32)

    return DelightedImageResult(
        albedo_srgb=albedo_srgb,
        albedo_linear=albedo_lin,
        albedo_lab=delit_lab.astype(np.float32),
        m_ink=m_ink,
        fg_mask=fg_peeled,
        omega_seed=omega_seed,
        ext_srgb=ext_srgb,
        ext_linear=ext_lin,
        ext_ink=ext_ink,
        part_id_map=part_id_map,
        fringe_peeled_px=fringe_peeled_px,
    )


# ============================================================================
# 2. Disjoint TEXCOORD_0 UV Partition (`[0, 0.75]` xatlas/fallback + `[0.75, 1.0]` facial)
# ============================================================================

def _triangulate_faces(faces: Any) -> np.ndarray:
    f_arr = np.asarray(faces) if isinstance(faces, np.ndarray) else None
    if f_arr is not None and f_arr.ndim == 2:
        if f_arr.shape[1] == 3:
            return f_arr.astype(np.uint32)
        if f_arr.shape[1] == 4:
            out = np.empty((f_arr.shape[0] * 2, 3), dtype=np.uint32)
            out[0::2] = f_arr[:, [0, 1, 2]]
            out[1::2] = f_arr[:, [0, 2, 3]]
            return out
    tris: list[list[int]] = []
    for face in faces:
        if len(face) == 3:
            tris.append([int(face[0]), int(face[1]), int(face[2])])
        elif len(face) >= 4:
            for k in range(1, len(face) - 1):
                tris.append([int(face[0]), int(face[k]), int(face[k + 1])])
    return np.asarray(tris, dtype=np.uint32)


def _compute_vertex_normals(vertices: np.ndarray, tris: np.ndarray) -> np.ndarray:
    n_acc = np.zeros_like(vertices, dtype=np.float64)
    v0 = vertices[tris[:, 0]]
    v1 = vertices[tris[:, 1]]
    v2 = vertices[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for col in range(3):
        np.add.at(n_acc, tris[:, col], fn)
    norms = np.linalg.norm(n_acc, axis=1, keepdims=True)
    return np.where(norms > 1e-12, n_acc / np.maximum(norms, 1e-12), np.array([[0.0, 0.0, 1.0]])).astype(np.float32)


def _pack_pure_numpy_body_charts(
    v_temp: np.ndarray,
    tris_body: np.ndarray,
    normals: np.ndarray,
    head_mask_vert: np.ndarray,
    atlas_size: int = 1024,
    pad_px: int = MIN_UV_PAD_PX_AT_1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Deterministic pure-NumPy planar/cylindrical UV atlas fallback inside [0.00, 0.75] x [0.00, 1.00]
    preserving `xref` (split vertex -> V_weld) with 2.0x head-weighted area allocation.
    Returns (faces_split_local, uv0_body, xref_body).
    """
    f_cnt = tris_body.shape[0]
    if f_cnt == 0:
        return np.zeros((0, 3), dtype=np.uint32), np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int32)

    face_v_centers = v_temp[tris_body].mean(axis=1)
    face_normals = (normals[tris_body[:, 0]] + normals[tris_body[:, 1]] + normals[tris_body[:, 2]]) / 3.0
    fn_len = np.linalg.norm(face_normals, axis=1, keepdims=True)
    face_normals = np.where(fn_len > 1e-8, face_normals / np.maximum(fn_len, 1e-8), np.array([[0.0, 0.0, 1.0]]))

    is_head_face = np.any(head_mask_vert[tris_body], axis=1)

    # 6 directional charts: head gets top 52% of [0, 0.75] height (approx 2.0x linear scale / 4x texels)
    # Charts: 0=head_front, 1=head_back, 2=body_front, 3=body_back, 4=side_left, 5=side_right
    chart_ids = np.zeros(f_cnt, dtype=np.int32)
    for fi in range(f_cnt):
        nx, ny, nz = face_normals[fi]
        if is_head_face[fi]:
            chart_ids[fi] = 0 if nz >= 0.0 else 1
        else:
            if abs(nx) > max(abs(nz) * 1.15, 0.45):
                chart_ids[fi] = 4 if nx < 0.0 else 5
            else:
                chart_ids[fi] = 2 if nz >= 0.0 else 3

    # Disjoint padded slots inside [0.00, 0.75] x [0.00, 1.00]
    pad_u = float(pad_px) / float(atlas_size)
    pad_v = float(pad_px) / float(atlas_size)
    raw_rects: dict[int, tuple[float, float, float, float]] = {
        0: (0.00, 0.00, 0.375, 0.50),    # head_front (large 2x-weighted allocation)
        1: (0.375, 0.00, 0.75, 0.50),    # head_back
        2: (0.00, 0.50, 0.25, 1.00),     # body_front
        3: (0.25, 0.50, 0.50, 1.00),     # body_back
        4: (0.50, 0.50, 0.625, 1.00),    # side_left
        5: (0.625, 0.50, 0.75, 1.00),    # side_right
    }

    faces_out = np.zeros((f_cnt, 3), dtype=np.uint32)
    uv_list: list[np.ndarray] = []
    xref_list: list[np.ndarray] = []
    vert_cursor = 0

    for cid in range(6):
        f_idx = np.where(chart_ids == cid)[0]
        if f_idx.size == 0:
            continue
        sub_tris = tris_body[f_idx]
        uniq_v, inv = np.unique(sub_tris.reshape(-1), return_inverse=True)
        pts = v_temp[uniq_v]

        # Project chart orthogonally into local [0, 1]^2
        if cid in (0, 1, 2, 3):
            u_raw = pts[:, 0] if cid in (0, 2) else -pts[:, 0]
            v_raw = -pts[:, 1]  # flipY=false: top (+Y) maps to smaller v (row near 0)
        elif cid == 4:
            u_raw = pts[:, 2]
            v_raw = -pts[:, 1]
        else:
            u_raw = -pts[:, 2]
            v_raw = -pts[:, 1]

        u_min, u_max = float(u_raw.min()), float(u_raw.max())
        v_min, v_max = float(v_raw.min()), float(v_raw.max())
        span = max(u_max - u_min, v_max - v_min, 1e-5)
        # Preserve aspect ratio inside rect
        u_norm = (u_raw - u_min) / max(u_max - u_min, 1e-5) if (u_max - u_min) > 1e-5 else np.full_like(u_raw, 0.5)
        v_norm = (v_raw - v_min) / max(v_max - v_min, 1e-5) if (v_max - v_min) > 1e-5 else np.full_like(v_raw, 0.5)
        if span > 1e-5:
            u_norm = 0.5 + (u_raw - 0.5 * (u_min + u_max)) / span
            v_norm = 0.5 + (v_raw - 0.5 * (v_min + v_max)) / span

        ru0, rv0, ru1, rv1 = raw_rects[cid]
        pu0 = ru0 + pad_u * 0.5
        pu1 = ru1 - pad_u * 0.5
        pv0 = rv0 + pad_v * 0.5
        pv1 = rv1 - pad_v * 0.5
        if pu1 <= pu0:
            pu0, pu1 = ru0, ru1
        if pv1 <= pv0:
            pv0, pv1 = rv0, rv1

        u_packed = pu0 + np.clip(u_norm, 0.0, 1.0) * (pu1 - pu0)
        v_packed = pv0 + np.clip(v_norm, 0.0, 1.0) * (pv1 - pv0)

        uv_list.append(np.stack([u_packed, v_packed], axis=1).astype(np.float32))
        xref_list.append(uniq_v.astype(np.int32))
        faces_out[f_idx] = (inv.reshape(-1, 3) + vert_cursor).astype(np.uint32)
        vert_cursor += int(uniq_v.shape[0])

    return faces_out, np.concatenate(uv_list, axis=0), np.concatenate(xref_list, axis=0)


def _pack_facial_part_uvs(
    vertices: np.ndarray,
    tris_facial: np.ndarray,
    facial_part_per_face: list[str] | None,
    atlas_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Maps facial_eyes_mouth triangles strictly into [0.75, 1.00] x [0.00, 1.00]
    with Eye_L/Eye_R continuous radial cornea-disk parameterization and 16px gutters.
    """
    f_cnt = tris_facial.shape[0]
    if f_cnt == 0:
        return np.zeros((0, 3), dtype=np.uint32), np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int32)

    rect_map: dict[str, tuple[float, float, float, float]] = {
        "eye_l": EYE_UV_RECT_L,
        "eye_r": EYE_UV_RECT_R,
        "teeth_upper": TEETH_UPPER_UV_RECT,
        "teeth_lower": TEETH_LOWER_UV_RECT,
        "brows_l": BROWS_UV_RECT_L,
        "brows_r": BROWS_UV_RECT_R,
        "brow_l": BROWS_UV_RECT_L,
        "brow_r": BROWS_UV_RECT_R,
        "tongue": TONGUE_UV_RECT,
    }

    if facial_part_per_face is None or len(facial_part_per_face) != f_cnt:
        # Geometric fallback tagger for facial triangles
        cx = float(np.median(vertices[:, 0]))
        cy = float(np.median(vertices[tris_facial.reshape(-1), 1]))
        tags: list[str] = []
        for fi in range(f_cnt):
            fc = vertices[tris_facial[fi]].mean(axis=0)
            if fc[1] >= cy:
                tags.append("eye_l" if fc[0] >= cx else "eye_r")
            else:
                tags.append("teeth_upper" if fc[1] >= cy - 0.03 else "teeth_lower")
    else:
        tags = [str(t).lower() for t in facial_part_per_face]

    pad_uv = float(MIN_UV_PAD_PX_AT_1024) / float(atlas_size) * 0.5
    faces_out = np.zeros((f_cnt, 3), dtype=np.uint32)
    uv_list: list[np.ndarray] = []
    xref_list: list[np.ndarray] = []
    vert_cursor = 0

    for tag in sorted(set(tags)):
        f_idx = np.where(np.asarray([t == tag for t in tags], dtype=bool))[0]
        if f_idx.size == 0:
            continue
        sub_tris = tris_facial[f_idx]
        uniq_v, inv = np.unique(sub_tris.reshape(-1), return_inverse=True)
        pts = vertices[uniq_v]
        center = pts.mean(axis=0)
        rel = pts - center[None, :]

        if tag in ("eye_l", "eye_r"):
            # Continuous affine cornea-disk parameterization (front + posterior compression)
            rx = max(float(np.max(np.abs(rel[:, 0]))), 1e-4)
            ry = max(float(np.max(np.abs(rel[:, 1]))), 1e-4)
            rz = max(float(np.max(np.abs(rel[:, 2]))), 1e-4)
            nx = rel[:, 0] / rx
            ny = -rel[:, 1] / ry
            nz = rel[:, 2] / rz
            radial_comp = np.where(nz < 0.0, 1.0 + 0.18 * (1.0 - nz), 1.0)
            u_local = 0.5 + (nx * radial_comp) / 2.6
            v_local = 0.5 + (ny * radial_comp) / 2.6
        else:
            u_min, u_max = float(rel[:, 0].min()), float(rel[:, 0].max())
            v_min, v_max = float((-rel[:, 1]).min()), float((-rel[:, 1]).max())
            u_local = (rel[:, 0] - u_min) / max(u_max - u_min, 1e-5)
            v_local = (-rel[:, 1] - v_min) / max(v_max - v_min, 1e-5)

        rect = rect_map.get(tag, TONGUE_UV_RECT)
        ru0 = rect[0] + pad_uv
        ru1 = rect[2] - pad_uv
        rv0 = rect[1] + pad_uv
        rv1 = rect[3] - pad_uv
        u_packed = ru0 + np.clip(u_local, 0.0, 1.0) * max(1e-5, ru1 - ru0)
        v_packed = rv0 + np.clip(v_local, 0.0, 1.0) * max(1e-5, rv1 - rv0)

        uv_list.append(np.stack([u_packed, v_packed], axis=1).astype(np.float32))
        xref_list.append(uniq_v.astype(np.int32))
        faces_out[f_idx] = (inv.reshape(-1, 3) + vert_cursor).astype(np.uint32)
        vert_cursor += int(uniq_v.shape[0])

    return faces_out, np.concatenate(uv_list, axis=0), np.concatenate(xref_list, axis=0)


def unwrap_disjoint_uv_atlas(
    vertices: Any,
    faces: Any,
    normals: Any = None,
    head_mask: Any = None,
    facial_face_mask: Any = None,
    facial_part_per_face: list[str] | None = None,
    atlas_size: int = 1024,
) -> DisjointUvResult:
    """
    Builds the disjoint TEXCOORD_0 partition (`flipY = false`):
      - `[0.00, 0.75] x [0.00, 1.00]`: character_body + headgear_props via 2.0x head-weighted
        `xatlas.parametrize` (or pure-NumPy planar/cylindrical fallback preserving `xref`).
      - `[0.75, 1.00] x [0.00, 1.00]`: reserved exclusively for `facial_eyes_mouth`.
    """
    v_arr = np.asarray(vertices, dtype=np.float32)
    tris = _triangulate_faces(faces)
    v_cnt = v_arr.shape[0]
    f_cnt = tris.shape[0]

    n_arr = np.asarray(normals, dtype=np.float32) if normals is not None else _compute_vertex_normals(v_arr, tris)

    if head_mask is not None:
        h_mask = np.asarray(head_mask, dtype=bool)
    else:
        y_min, y_max = float(v_arr[:, 1].min()), float(v_arr[:, 1].max())
        h_thresh = y_min + 0.72 * max(1e-4, y_max - y_min)
        h_mask = v_arr[:, 1] >= h_thresh

    # Temporary 2.0x head-weighted geometry V_temp (discarded after UV packing!)
    v_temp = v_arr.copy()
    if np.any(h_mask):
        head_center = v_arr[h_mask].mean(axis=0)
        v_temp[h_mask] = head_center + 2.0 * (v_arr[h_mask] - head_center)

    if facial_face_mask is not None:
        f_facial = np.asarray(facial_face_mask, dtype=bool)
    else:
        f_facial = np.zeros(f_cnt, dtype=bool)
    f_body = ~f_facial

    body_idx = np.where(f_body)[0]
    facial_idx = np.where(f_facial)[0]
    tris_body = tris[body_idx]
    tris_facial = tris[facial_idx]

    backend = "numpy-planar-cylindrical-fallback"
    body_faces_split = np.zeros((0, 3), dtype=np.uint32)
    body_uv = np.zeros((0, 2), dtype=np.float32)
    body_xref = np.zeros((0,), dtype=np.int32)

    if tris_body.shape[0] > 0:
        used_xatlas = False
        if HAS_XATLAS and xatlas is not None:
            try:
                if hasattr(xatlas, "Atlas"):
                    atlas = xatlas.Atlas()
                    atlas.add_mesh(v_temp.astype(np.float32), tris_body.astype(np.uint32), n_arr.astype(np.float32))
                    chart_opts = xatlas.ChartOptions()
                    if hasattr(chart_opts, "max_cost"):
                        chart_opts.max_cost = 2.0
                    if hasattr(chart_opts, "normal_seam_weight"):
                        chart_opts.normal_seam_weight = 1.0
                    pack_opts = xatlas.PackOptions()
                    pack_opts.resolution = atlas_size
                    pack_opts.padding = MIN_UV_PAD_PX_AT_1024
                    atlas.generate(chart_options=chart_opts, pack_options=pack_opts)
                    vmapping, indices, uvs = atlas.get_mesh(0)
                else:
                    vmapping, indices, uvs = xatlas.parametrize(
                        v_temp.astype(np.float32),
                        tris_body.astype(np.uint32),
                        n_arr.astype(np.float32),
                    )
                pad_u = float(MIN_UV_PAD_PX_AT_1024) / float(atlas_size)
                uvs_f = np.asarray(uvs, dtype=np.float32)
                if uvs_f.shape[0] > 0:
                    u_max = float(uvs_f[:, 0].max())
                    v_max = float(uvs_f[:, 1].max())
                    if u_max > 1.0 or v_max > 1.0:
                        uvs_f[:, 0] /= max(u_max, float(atlas_size))
                        uvs_f[:, 1] /= max(v_max, float(atlas_size))
                    # Partition strictly into [0.00, 0.75] x [0.00, 1.00] with gutter
                    uvs_f[:, 0] = pad_u * 0.5 + np.clip(uvs_f[:, 0], 0.0, 1.0) * (0.75 - pad_u)
                    uvs_f[:, 1] = pad_u * 0.5 + np.clip(uvs_f[:, 1], 0.0, 1.0) * (1.00 - pad_u)
                    body_faces_split = np.asarray(indices, dtype=np.uint32).reshape(-1, 3)
                    body_uv = uvs_f
                    body_xref = np.asarray(vmapping, dtype=np.int32)
                    backend = "xatlas-2x-head"
                    used_xatlas = True
            except Exception:
                used_xatlas = False

        if not used_xatlas:
            body_faces_split, body_uv, body_xref = _pack_pure_numpy_body_charts(
                v_temp, tris_body, n_arr, h_mask, atlas_size=atlas_size, pad_px=MIN_UV_PAD_PX_AT_1024
            )

    facial_faces_split, facial_uv, facial_xref = _pack_facial_part_uvs(
        v_arr, tris_facial, facial_part_per_face, atlas_size=atlas_size
    )

    # Combine split meshes while preserving original face ordering
    body_v_cnt = int(body_xref.shape[0])
    if facial_xref.shape[0] > 0:
        xref_all = np.concatenate([body_xref, facial_xref], axis=0)
        uv_all = np.concatenate([body_uv, facial_uv], axis=0)
        faces_all = np.zeros((f_cnt, 3), dtype=np.uint32)
        if body_idx.size > 0:
            faces_all[body_idx] = body_faces_split
        if facial_idx.size > 0:
            faces_all[facial_idx] = facial_faces_split + body_v_cnt
    else:
        xref_all = body_xref
        uv_all = body_uv
        faces_all = body_faces_split

    vertices_split = v_arr[xref_all].astype(np.float32)

    uv_rects = {
        "bodyUvRect": list(BODY_UV_RECT),
        "faceUvRect": list(FACE_UV_RECT),
        "eyeUvRectL": list(EYE_UV_RECT_L),
        "eyeUvRectR": list(EYE_UV_RECT_R),
        "teethUvRect": list(TEETH_UV_RECT),
        "teethUpperUvRect": list(TEETH_UPPER_UV_RECT),
        "teethLowerUvRect": list(TEETH_LOWER_UV_RECT),
        "browsUvRectL": list(BROWS_UV_RECT_L),
        "browsUvRectR": list(BROWS_UV_RECT_R),
        "tongueUvRect": list(TONGUE_UV_RECT),
    }

    return DisjointUvResult(
        vertices_split=vertices_split,
        faces_split=faces_all,
        uv0=uv_all.astype(np.float32),
        xref=xref_all.astype(np.int32),
        body_face_mask=f_body,
        facial_face_mask=f_facial,
        facial_part_tags=list(facial_part_per_face) if facial_part_per_face else [],
        uv_rects=uv_rects,
        backend=backend,
    )


# ============================================================================
# 3. 2x SSAA UV Rasterizer (Numba + Pure-NumPy Fallback)
# ============================================================================

if HAS_NUMBA and njit is not None:
    @njit(cache=True)
    def _rasterize_uv_numba(
        uv0: np.ndarray,
        faces: np.ndarray,
        width: int,
        height: int,
        out_face_idx: np.ndarray,
        out_bary: np.ndarray,
    ) -> None:
        f_cnt = faces.shape[0]
        for fi in range(f_cnt):
            i0 = faces[fi, 0]
            i1 = faces[fi, 1]
            i2 = faces[fi, 2]
            x0 = uv0[i0, 0] * (width - 1)
            y0 = uv0[i0, 1] * (height - 1)
            x1 = uv0[i1, 0] * (width - 1)
            y1 = uv0[i1, 1] * (height - 1)
            x2 = uv0[i2, 0] * (width - 1)
            y2 = uv0[i2, 1] * (height - 1)

            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) < 1e-9:
                continue
            inv_denom = 1.0 / denom

            min_x = max(0, int(math.floor(min(x0, min(x1, x2)))))
            max_x = min(width - 1, int(math.ceil(max(x0, max(x1, x2)))))
            min_y = max(0, int(math.floor(min(y0, min(y1, y2)))))
            max_y = min(height - 1, int(math.ceil(max(y0, max(y1, y2)))))

            for py in range(min_y, max_y + 1):
                for px in range(min_x, max_x + 1):
                    w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) * inv_denom
                    w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) * inv_denom
                    w2 = 1.0 - w0 - w1
                    if w0 >= -1e-4 and w1 >= -1e-4 and w2 >= -1e-4:
                        out_face_idx[py, px] = fi
                        out_bary[py, px, 0] = w0
                        out_bary[py, px, 1] = w1
                        out_bary[py, px, 2] = w2


def rasterize_uv_attributes(
    uv0: np.ndarray,
    faces: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Rasterizes triangles in UV space (`flipY = false`, `row = v * (H - 1)`).
    Returns `(face_idx, bary)` where `face_idx == -1` indicates uncovered texels.
    """
    face_idx = np.full((height, width), -1, dtype=np.int32)
    bary = np.zeros((height, width, 3), dtype=np.float32)

    uv_f = np.ascontiguousarray(uv0, dtype=np.float64)
    f_u = np.ascontiguousarray(faces, dtype=np.int32)
    if f_u.shape[0] == 0:
        return face_idx, bary

    if HAS_NUMBA and njit is not None:
        _rasterize_uv_numba(uv_f, f_u, width, height, face_idx, bary)
        return face_idx, bary

    # Pure-NumPy per-triangle bounding-box fallback
    ux = uv_f[:, 0] * float(width - 1)
    vy = uv_f[:, 1] * float(height - 1)
    for fi in range(f_u.shape[0]):
        i0, i1, i2 = int(f_u[fi, 0]), int(f_u[fi, 1]), int(f_u[fi, 2])
        x0, y0 = float(ux[i0]), float(vy[i0])
        x1, y1 = float(ux[i1]), float(vy[i1])
        x2, y2 = float(ux[i2]), float(vy[i2])
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-9:
            continue
        inv_d = 1.0 / denom
        x_lo = max(0, int(math.floor(min(x0, x1, x2))))
        x_hi = min(width - 1, int(math.ceil(max(x0, x1, x2))))
        y_lo = max(0, int(math.floor(min(y0, y1, y2))))
        y_hi = min(height - 1, int(math.ceil(max(y0, y1, y2))))
        if x_hi < x_lo or y_hi < y_lo:
            continue
        gx = np.arange(x_lo, x_hi + 1, dtype=np.float64)[None, :]
        gy = np.arange(y_lo, y_hi + 1, dtype=np.float64)[:, None]
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) * inv_d
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if np.any(inside):
            sub_f = face_idx[y_lo : y_hi + 1, x_lo : x_hi + 1]
            sub_b = bary[y_lo : y_hi + 1, x_lo : x_hi + 1]
            sub_f[inside] = fi
            sub_b[inside, 0] = w0[inside].astype(np.float32)
            sub_b[inside, 1] = w1[inside].astype(np.float32)
            sub_b[inside, 2] = w2[inside].astype(np.float32)
    return face_idx, bary


# ============================================================================
# 4. 16/24-Ray BVH / Spatial-Grid Short-Range Cavity AO (r_AO = 45 mm)
# ============================================================================

def _cosine_hemisphere_dirs(n_rays: int) -> np.ndarray:
    """Deterministic stratified cosine-weighted hemisphere samples around +Z."""
    golden = math.pi * (3.0 - math.sqrt(5.0))
    dirs = np.zeros((n_rays, 3), dtype=np.float32)
    for k in range(n_rays):
        u = (k + 0.5) / float(n_rays)
        r = math.sqrt(u)
        phi = k * golden
        x = r * math.cos(phi)
        y = r * math.sin(phi)
        z = math.sqrt(max(0.0, 1.0 - u))
        dirs[k] = (x, y, z)
    return dirs


if HAS_NUMBA and njit is not None:
    @njit(parallel=True, cache=True)
    def _raycast_ao_grid_numba(
        origins: np.ndarray,
        normals: np.ndarray,
        tri_v0: np.ndarray,
        tri_e1: np.ndarray,
        tri_e2: np.ndarray,
        hemi_dirs: np.ndarray,
        cell_origin: np.ndarray,
        cell_size: float,
        grid_dims: np.ndarray,
        cell_starts: np.ndarray,
        cell_tri_ids: np.ndarray,
        r_ao: float,
        out_ao: np.ndarray,
    ) -> None:
        v_cnt = origins.shape[0]
        n_rays = hemi_dirs.shape[0]
        gx, gy, gz = grid_dims[0], grid_dims[1], grid_dims[2]

        for vi in prange(v_cnt):
            nx, ny, nz = normals[vi, 0], normals[vi, 1], normals[vi, 2]
            # Orthonormal basis around N
            if abs(nz) < 0.999:
                tx, ty, tz = -ny, nx, 0.0
            else:
                tx, ty, tz = 1.0, 0.0, 0.0
            t_len = math.sqrt(tx * tx + ty * ty + tz * tz)
            if t_len < 1e-8:
                out_ao[vi] = 1.0
                continue
            tx /= t_len
            ty /= t_len
            tz /= t_len
            bx = ny * tz - nz * ty
            by = nz * tx - nx * tz
            bz = nx * ty - ny * tx

            ox = origins[vi, 0] + nx * 1e-4
            oy = origins[vi, 1] + ny * 1e-4
            oz = origins[vi, 2] + nz * 1e-4

            cx = int(math.floor((ox - cell_origin[0]) / cell_size))
            cy = int(math.floor((oy - cell_origin[1]) / cell_size))
            cz = int(math.floor((oz - cell_origin[2]) / cell_size))

            occ = 0.0
            for ri in range(n_rays):
                lx, ly, lz = hemi_dirs[ri, 0], hemi_dirs[ri, 1], hemi_dirs[ri, 2]
                dx = tx * lx + bx * ly + nx * lz
                dy = ty * lx + by * ly + ny * lz
                dz = tz * lx + bz * ly + nz * lz

                hit_t = r_ao
                hit = False
                for dz_c in (-1, 0, 1):
                    zz = cz + dz_c
                    if zz < 0 or zz >= gz:
                        continue
                    for dy_c in (-1, 0, 1):
                        yy = cy + dy_c
                        if yy < 0 or yy >= gy:
                            continue
                        for dx_c in (-1, 0, 1):
                            xx = cx + dx_c
                            if xx < 0 or xx >= gx:
                                continue
                            c_idx = (zz * gy + yy) * gx + xx
                            s_ptr = cell_starts[c_idx]
                            e_ptr = cell_starts[c_idx + 1]
                            for p_idx in range(s_ptr, e_ptr):
                                ti = cell_tri_ids[p_idx]
                                e1x, e1y, e1z = tri_e1[ti, 0], tri_e1[ti, 1], tri_e1[ti, 2]
                                e2x, e2y, e2z = tri_e2[ti, 0], tri_e2[ti, 1], tri_e2[ti, 2]
                                px = dy * e2z - dz * e2y
                                py = dz * e2x - dx * e2z
                                pz = dx * e2y - dy * e2x
                                det = e1x * px + e1y * py + e1z * pz
                                if abs(det) < 1e-8:
                                    continue
                                inv_det = 1.0 / det
                                sx = ox - tri_v0[ti, 0]
                                sy = oy - tri_v0[ti, 1]
                                sz = oz - tri_v0[ti, 2]
                                u = (sx * px + sy * py + sz * pz) * inv_det
                                if u < 0.0 or u > 1.0:
                                    continue
                                qx = sy * e1z - sz * e1y
                                qy = sz * e1x - sx * e1z
                                qz = sx * e1y - sy * e1x
                                v = (dx * qx + dy * qy + dz * qz) * inv_det
                                if v < 0.0 or (u + v) > 1.0:
                                    continue
                                t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
                                if 1e-4 < t < hit_t:
                                    hit_t = t
                                    hit = True
                if hit:
                    occ += 1.0 - (hit_t / r_ao) * 0.45

            ao_val = 1.0 - occ / float(n_rays)
            # Clamp open flat surfaces cleanly to 1.000
            if ao_val > 0.92:
                ao_val = 1.0
            out_ao[vi] = max(0.25, min(1.0, ao_val))


def compute_cavity_ao_bvh(
    vertices: Any,
    faces: Any,
    normals: Any = None,
    n_rays: int = 16,
    radius_m: float = CAVITY_AO_RADIUS_M,
) -> np.ndarray:
    """
    Computes short-range (r_AO = 45 mm) cavity ambient occlusion via spatial-grid BVH
    raycasting (`16` rays standard, `24` rays ultra_99). Open surfaces clamp to `1.0`.
    """
    v_arr = np.asarray(vertices, dtype=np.float32)
    tris = _triangulate_faces(faces)
    v_cnt = v_arr.shape[0]
    if v_cnt == 0 or tris.shape[0] == 0:
        return np.ones((v_cnt,), dtype=np.float32)

    n_arr = np.asarray(normals, dtype=np.float32) if normals is not None else _compute_vertex_normals(v_arr, tris)
    hemi_dirs = _cosine_hemisphere_dirs(max(8, int(n_rays)))

    v0 = v_arr[tris[:, 0]]
    v1 = v_arr[tris[:, 1]]
    v2 = v_arr[tris[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0

    bmin = v_arr.min(axis=0) - radius_m
    bmax = v_arr.max(axis=0) + radius_m
    span = np.maximum(bmax - bmin, radius_m)
    cell_size = float(max(radius_m, float(np.max(span)) / 48.0))
    grid_dims = np.maximum(1, np.ceil(span / cell_size).astype(np.int32))
    gx, gy, gz = int(grid_dims[0]), int(grid_dims[1]), int(grid_dims[2])

    tri_min = np.minimum(np.minimum(v0, v1), v2)
    tri_max = np.maximum(np.maximum(v0, v1), v2)
    c_min = np.clip(np.floor((tri_min - bmin) / cell_size).astype(np.int32), 0, grid_dims - 1)
    c_max = np.clip(np.floor((tri_max - bmin) / cell_size).astype(np.int32), 0, grid_dims - 1)

    n_cells = gx * gy * gz
    cell_lists: list[list[int]] = [[] for _ in range(n_cells)]
    for ti in range(tris.shape[0]):
        x0, y0, z0 = int(c_min[ti, 0]), int(c_min[ti, 1]), int(c_min[ti, 2])
        x1, y1, z1 = int(c_max[ti, 0]), int(c_max[ti, 1]), int(c_max[ti, 2])
        for zz in range(z0, z1 + 1):
            for yy in range(y0, y1 + 1):
                base = (zz * gy + yy) * gx
                for xx in range(x0, x1 + 1):
                    cell_lists[base + xx].append(ti)

    cell_starts = np.zeros(n_cells + 1, dtype=np.int32)
    lengths = np.asarray([len(lst) for lst in cell_lists], dtype=np.int32)
    np.cumsum(lengths, out=cell_starts[1:])
    total_refs = int(cell_starts[-1])
    cell_tri_ids = np.empty(total_refs, dtype=np.int32)
    ptr = 0
    for lst in cell_lists:
        if lst:
            k = len(lst)
            cell_tri_ids[ptr : ptr + k] = lst
            ptr += k

    out_ao = np.ones((v_cnt,), dtype=np.float32)
    if HAS_NUMBA and njit is not None:
        _raycast_ao_grid_numba(
            v_arr,
            n_arr,
            v0,
            e1,
            e2,
            hemi_dirs,
            bmin.astype(np.float32),
            cell_size,
            grid_dims,
            cell_starts,
            cell_tri_ids,
            float(radius_m),
            out_ao,
        )
        return out_ao

    # Pure-NumPy fallback (local neighborhood occlusion approximation using nearby triangles)
    for vi in range(v_cnt):
        ox, oy, oz = v_arr[vi] + n_arr[vi] * 1e-4
        cx = int(np.clip(math.floor((ox - bmin[0]) / cell_size), 0, gx - 1))
        cy = int(np.clip(math.floor((oy - bmin[1]) / cell_size), 0, gy - 1))
        cz = int(np.clip(math.floor((oz - bmin[2]) / cell_size), 0, gz - 1))
        cand_tris: list[int] = []
        for zz in range(max(0, cz - 1), min(gz, cz + 2)):
            for yy in range(max(0, cy - 1), min(gy, cy + 2)):
                for xx in range(max(0, cx - 1), min(gx, cx + 2)):
                    c_idx = (zz * gy + yy) * gx + xx
                    s0, s1 = int(cell_starts[c_idx]), int(cell_starts[c_idx + 1])
                    if s1 > s0:
                        cand_tris.extend(cell_tri_ids[s0:s1].tolist())
        if not cand_tris:
            continue
        t_ids = np.unique(np.asarray(cand_tris, dtype=np.int32))
        nx, ny, nz = n_arr[vi]
        t_vec = np.array([-ny, nx, 0.0], dtype=np.float32) if abs(nz) < 0.999 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        t_vec /= max(1e-8, float(np.linalg.norm(t_vec)))
        b_vec = np.cross(n_arr[vi], t_vec)
        dirs_w = hemi_dirs[:, 0:1] * t_vec[None, :] + hemi_dirs[:, 1:2] * b_vec[None, :] + hemi_dirs[:, 2:3] * n_arr[vi][None, :]

        tv0 = v0[t_ids]
        te1 = e1[t_ids]
        te2 = e2[t_ids]
        orig = np.array([ox, oy, oz], dtype=np.float32)
        s_vec = orig[None, :] - tv0

        occ = 0.0
        for ri in range(dirs_w.shape[0]):
            d = dirs_w[ri]
            p = np.cross(d[None, :], te2)
            det = np.sum(te1 * p, axis=1)
            valid = np.abs(det) > 1e-8
            if not np.any(valid):
                continue
            inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
            u = np.sum(s_vec * p, axis=1) * inv_det
            q = np.cross(s_vec, te1)
            v = np.sum(d[None, :] * q, axis=1) * inv_det
            t = np.sum(te2 * q, axis=1) * inv_det
            hits = valid & (u >= 0.0) & (v >= 0.0) & ((u + v) <= 1.0) & (t > 1e-4) & (t < radius_m)
            if np.any(hits):
                min_t = float(np.min(t[hits]))
                occ += 1.0 - (min_t / radius_m) * 0.45
        ao_val = 1.0 - occ / float(dirs_w.shape[0])
        out_ao[vi] = 1.0 if ao_val > 0.92 else max(0.25, min(1.0, ao_val))
    return out_ao


# ============================================================================
# 5. 128x128 Super-Texel MRF Graph-Cut + Strictly 6px Seam-Band Poisson
# ============================================================================

def solve_mrf_128_graph_cut(
    data_costs: np.ndarray,
    view_colors_lin: np.ndarray,
    valid_mask: np.ndarray,
    seam_lambda: float = 0.45,
    n_sweeps: int = 2,
) -> np.ndarray:
    """
    Solves multi-view label selection on a 128x128 super-texel grid via iterative
    alpha-expansion s-t min-cut using `scipy.sparse.csgraph.maximum_flow` (BSD-3-Clause),
    with deterministic pure-NumPy ICM fallback when SciPy is absent.
    `data_costs`: (K, G, G) float32, `view_colors_lin`: (K, G, G, 3) float32, `valid_mask`: (G, G) bool.
    """
    k_views, g_h, g_w = data_costs.shape
    labels = np.argmin(data_costs, axis=0).astype(np.int32)
    if k_views <= 1 or not np.any(valid_mask):
        return labels

    n_nodes = g_h * g_w
    scale_int = 1000.0

    # Precompute neighbor pairs on grid
    yy, xx = np.mgrid[0:g_h, 0:g_w]
    idx_grid = (yy * g_w + xx).astype(np.int32)

    h_u = idx_grid[:, :-1].reshape(-1)
    h_v = idx_grid[:, 1:].reshape(-1)
    h_valid = (valid_mask[:, :-1] & valid_mask[:, 1:]).reshape(-1)
    h_u, h_v = h_u[h_valid], h_v[h_valid]

    v_u = idx_grid[:-1, :].reshape(-1)
    v_v = idx_grid[1:, :].reshape(-1)
    v_valid = (valid_mask[:-1, :] & valid_mask[1:, :]).reshape(-1)
    v_u, v_v = v_u[v_valid], v_v[v_valid]

    edge_u = np.concatenate([h_u, v_u])
    edge_v = np.concatenate([h_v, v_v])

    if HAS_SCIPY and sp is not None and maximum_flow is not None and breadth_first_order is not None:
        src = n_nodes
        snk = n_nodes + 1
        total_v = n_nodes + 2
        node_ids = np.arange(n_nodes, dtype=np.int32)
        valid_flat = valid_mask.reshape(-1)
        active_nodes = node_ids[valid_flat]

        for _ in range(n_sweeps):
            changed = False
            for alpha in range(k_views):
                cur_flat = labels.reshape(-1)
                c_cur = data_costs[cur_flat, yy.reshape(-1), xx.reshape(-1)]
                c_alp = data_costs[alpha].reshape(-1)

                # Binary cut: S = keep current label, T = switch to alpha
                # Wait: capacity(src -> p) = cost if p in T (switch to alpha) = c_alp[p]
                #       capacity(p -> snk) = cost if p in S (keep cur) = c_cur[p]
                cap_src = np.clip(np.round(c_alp[active_nodes] * scale_int), 1, 10_000_000).astype(np.int32)
                cap_snk = np.clip(np.round(c_cur[active_nodes] * scale_int), 1, 10_000_000).astype(np.int32)
                # Force nodes already == alpha to T or keep zero-diff
                already_a = cur_flat[active_nodes] == alpha
                cap_snk[already_a] = 10_000_000

                # Pairwise boundary seam penalty between differing labels
                eu_l = cur_flat[edge_u]
                ev_l = cur_flat[edge_v]
                col_a = view_colors_lin[alpha].reshape(-1, 3)
                col_u_cur = view_colors_lin[eu_l, edge_u // g_w, edge_u % g_w]
                col_v_cur = view_colors_lin[ev_l, edge_v // g_w, edge_v % g_w]

                diff_u = np.linalg.norm(col_a[edge_u] - col_v_cur, axis=1)
                diff_v = np.linalg.norm(col_u_cur - col_a[edge_v], axis=1)
                w_pair = np.clip(
                    np.round(seam_lambda * (0.25 + 0.5 * (diff_u + diff_v)) * scale_int),
                    1,
                    500_000,
                ).astype(np.int32)

                rows = np.concatenate([np.full(active_nodes.size, src, dtype=np.int32), active_nodes, edge_u, edge_v])
                cols = np.concatenate([active_nodes, np.full(active_nodes.size, snk, dtype=np.int32), edge_v, edge_u])
                caps = np.concatenate([cap_src, cap_snk, w_pair, w_pair])

                graph = sp.csr_matrix((caps, (rows, cols)), shape=(total_v, total_v), dtype=np.int32)
                res = maximum_flow(graph, src, snk)
                resid = graph - res.flow
                order, _ = breadth_first_order(resid > 0, src, directed=True, return_predecessors=True)
                s_mask = np.zeros(total_v, dtype=bool)
                s_mask[order] = True
                # Nodes NOT reachable from src are on sink (T) side -> adopt alpha
                switch = (~s_mask[active_nodes]) & (~already_a)
                if np.any(switch):
                    cur_flat[active_nodes[switch]] = alpha
                    labels = cur_flat.reshape(g_h, g_w)
                    changed = True
            if not changed:
                break
        return labels

    # Pure-NumPy ICM smoothness fallback
    for _ in range(4):
        for y in range(g_h):
            for x in range(g_w):
                if not valid_mask[y, x]:
                    continue
                best_l = int(labels[y, x])
                best_e = float(data_costs[best_l, y, x])
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < g_h and 0 <= nx < g_w and valid_mask[ny, nx]:
                        if labels[ny, nx] != best_l:
                            best_e += seam_lambda * 0.5
                for cand in range(k_views):
                    if cand == best_l:
                        continue
                    e = float(data_costs[cand, y, x])
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < g_h and 0 <= nx < g_w and valid_mask[ny, nx]:
                            if labels[ny, nx] != cand:
                                e += seam_lambda * 0.5
                    if e < best_e:
                        best_e = e
                        best_l = cand
                labels[y, x] = best_l
    return labels


def solve_seam_band_poisson_6px(
    composite_lin: np.ndarray,
    view_images_lin: np.ndarray,
    label_map: np.ndarray,
    valid_mask: np.ndarray,
    band_px: int = SEAM_POISSON_BAND_PX,
) -> np.ndarray:
    """
    Strictly 6 px seam-band Poisson gradient-domain blending (<= 35k unknowns, ~90 ms),
    NEVER solving a full-atlas 1024^2 spsolve (`12.45 s` banned!).
    """
    out = composite_lin.astype(np.float32).copy()
    h, w, _ = out.shape
    if view_images_lin.shape[0] <= 1 or not np.any(valid_mask):
        return out

    # Locate pixels right on a label seam
    seam = np.zeros((h, w), dtype=bool)
    seam[:, :-1] |= (label_map[:, :-1] != label_map[:, 1:]) & valid_mask[:, :-1] & valid_mask[:, 1:]
    seam[:, 1:] |= seam[:, :-1]
    seam[:-1, :] |= (label_map[:-1, :] != label_map[1:, :]) & valid_mask[:-1, :] & valid_mask[1:, :]
    seam[1:, :] |= seam[:-1, :]

    if not np.any(seam):
        return out

    d_seam, _ = _edt_2d(~seam)
    band_mask = valid_mask & (d_seam <= float(band_px))
    n_unknowns = int(band_mask.sum())
    if n_unknowns == 0:
        return out

    # Guidance divergence computed strictly within each pixel's selected source view
    # div(G)_p = sum_{q in N4(p)} (I_{L(p)}(p) - I_{L(p)}(q))
    selected_grad_sum = np.zeros((h, w, 3), dtype=np.float32)
    dirichlet_rhs = np.zeros((h, w, 3), dtype=np.float32)
    deg = np.zeros((h, w), dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w]
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny = np.clip(yy + dy, 0, h - 1)
        nx = np.clip(xx + dx, 0, w - 1)
        in_bounds = (yy + dy >= 0) & (yy + dy < h) & (xx + dx >= 0) & (xx + dx < w) & valid_mask[ny, nx]
        # Guidance from pixel's assigned view
        p_col = view_images_lin[label_map, yy, xx]
        q_col_same_view = view_images_lin[label_map, ny, nx]
        selected_grad_sum += np.where(in_bounds[:, :, None], p_col - q_col_same_view, 0.0)
        deg += in_bounds.astype(np.float32)
        # Fixed Dirichlet outside band_mask
        is_dir = in_bounds & (~band_mask[ny, nx])
        dirichlet_rhs += np.where(is_dir[:, :, None], out[ny, nx], 0.0)

    if HAS_SCIPY and sp is not None and spla is not None and n_unknowns <= 60_000:
        idx_map = np.full((h, w), -1, dtype=np.int32)
        by, bx = np.where(band_mask)
        idx_map[by, bx] = np.arange(n_unknowns, dtype=np.int32)

        # Tiny diagonal anchor (1e-3) guarantees strict diagonal dominance even on pure-Neumann UV islands
        diag_anchor = 1e-3
        rows: list[np.ndarray] = [np.arange(n_unknowns, dtype=np.int32)]
        cols: list[np.ndarray] = [np.arange(n_unknowns, dtype=np.int32)]
        vals: list[np.ndarray] = [(np.maximum(1.0, deg[by, bx]) + diag_anchor).astype(np.float64)]

        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny = by + dy
            nx = bx + dx
            ok = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            ny_ok = ny[ok]
            nx_ok = nx[ok]
            nbr_id = idx_map[ny_ok, nx_ok]
            in_band = nbr_id >= 0
            if np.any(in_band):
                rows.append(np.arange(n_unknowns, dtype=np.int32)[ok][in_band])
                cols.append(nbr_id[in_band])
                vals.append(np.full(int(in_band.sum()), -1.0, dtype=np.float64))

        a_mat = sp.csc_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_unknowns, n_unknowns),
        )
        try:
            lu = spla.splu(a_mat)
            rhs_all = (selected_grad_sum[by, bx] + dirichlet_rhs[by, bx] + diag_anchor * out[by, bx]).astype(np.float64)
            for ch in range(3):
                sol = lu.solve(rhs_all[:, ch])
                out[by, bx, ch] = np.clip(sol, 0.0, 1.0).astype(np.float32)
            return out
        except Exception:
            pass

    # Fast pure-NumPy Jacobi relaxation fallback on the 6px band
    rhs_band = selected_grad_sum + dirichlet_rhs
    deg_safe = np.maximum(1.0, deg)[:, :, None]
    for _ in range(14):
        nbr_sum = np.zeros_like(out)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny = np.clip(yy + dy, 0, h - 1)
            nx = np.clip(xx + dx, 0, w - 1)
            in_b = (yy + dy >= 0) & (yy + dy < h) & (xx + dx >= 0) & (xx + dx < w) & valid_mask[ny, nx] & band_mask[ny, nx]
            nbr_sum += np.where(in_b[:, :, None], out[ny, nx], 0.0)
        upd = np.clip((rhs_band + nbr_sum) / deg_safe, 0.0, 1.0)
        out = np.where(band_mask[:, :, None], upd, out)
    return out


# ============================================================================
# 6. Multi-View Projection, Material Control Encoding & 3-Texture Split
# ============================================================================

def _sample_image_bilinear(img: np.ndarray, u_norm: np.ndarray, v_norm: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(u_norm, 0.0, 1.0) * float(w - 1)
    y = np.clip(v_norm, 0.0, 1.0) * float(h - 1)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (x - x0)[..., None] if img.ndim == 3 else (x - x0)
    wy = (y - y0)[..., None] if img.ndim == 3 else (y - y0)
    v00 = img[y0, x0]
    v01 = img[y0, x1]
    v10 = img[y1, x0]
    v11 = img[y1, x1]
    return ((1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11)).astype(np.float32)


def _compute_part_back_colors(
    delighted: DelightedImageResult,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes vertical-band representative back-side colors excluding ink, face box,
    and central shirt/tie V-neck box (`|x - cx| < 0.25 * w` for `y_norm > 0.65` in up-axis).
    """
    h, w, _ = delighted.ext_linear.shape
    n_bands = 16
    band_colors = np.zeros((n_bands, 3), dtype=np.float32)

    fg = delighted.omega_seed
    ys, xs = np.where(fg)
    if xs.size == 0:
        return band_colors, np.zeros(3, dtype=np.float32)

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    bw = max(1.0, float(x_max - x_min))
    bh = max(1.0, float(y_max - y_min))
    cx = 0.5 * (x_min + x_max)

    yy, xx = np.mgrid[0:h, 0:w]
    # y_norm in [0=bottom, 1=top]
    y_norm_up = 1.0 - (yy - y_min) / bh
    # Exclude central shirt/tie V-neck box + upper facial center
    shirt_tie_exclude = (np.abs(xx - cx) < 0.25 * bw) & (y_norm_up > 0.48)
    valid = fg & (delighted.m_ink < 0.25) & (~shirt_tie_exclude)
    if int(valid.sum()) < 16:
        valid = fg & (~shirt_tie_exclude)
    if int(valid.sum()) < 8:
        valid = fg

    global_med = np.median(delighted.albedo_linear[valid], axis=0).astype(np.float32)
    for b in range(n_bands):
        y_lo = y_min + (b / float(n_bands)) * bh
        y_hi = y_min + ((b + 1) / float(n_bands)) * bh
        b_mask = valid & (yy >= y_lo) & (yy < y_hi)
        if int(b_mask.sum()) >= 4:
            band_colors[b] = np.median(delighted.albedo_linear[b_mask], axis=0).astype(np.float32)
        else:
            band_colors[b] = global_med
    return band_colors, global_med


def _build_ortho_projection_coords(
    pos_3d: np.ndarray,
    v_min: np.ndarray,
    v_max: np.ndarray,
    angle_deg: float,
    fg_bbox: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Projects 3D positions onto view plane at `angle_deg` (`0, 90, 180, 270`)."""
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    # Camera looks along d_v = (sin(a), 0, cos(a)); horizontal axis right = (cos(a), 0, -sin(a))
    cx3 = 0.5 * (v_min[0] + v_max[0])
    cz3 = 0.5 * (v_min[2] + v_max[2])
    rx = pos_3d[..., 0] - cx3
    rz = pos_3d[..., 2] - cz3
    u_proj_world = rx * ca - rz * sa
    depth_world = rx * sa + rz * ca

    span_x = max(1e-4, float(v_max[0] - v_min[0]))
    span_z = max(1e-4, float(v_max[2] - v_min[2]))
    span_h = span_x * abs(ca) + span_z * abs(sa)
    span_y = max(1e-4, float(v_max[1] - v_min[1]))

    u0_img, v0_img, u1_img, v1_img = fg_bbox
    u_img = u0_img + (0.5 + u_proj_world / span_h) * (u1_img - u0_img)
    # Y-up in 3D maps to row=0 at top (v_img small)
    y_norm_down = 1.0 - (pos_3d[..., 1] - v_min[1]) / span_y
    v_img = v0_img + np.clip(y_norm_down, 0.0, 1.0) * (v1_img - v0_img)
    return u_img.astype(np.float32), v_img.astype(np.float32), depth_world.astype(np.float32)


def _derive_material_controls(
    albedo_lin: np.ndarray,
    is_head_mask: np.ndarray,
    is_eye_sclera: np.ndarray,
    is_teeth: np.ndarray,
    is_brows: np.ndarray,
    is_tongue: np.ndarray,
    valid_uv: np.ndarray,
    m_ink: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes:
      - `ink_tint_weight` (0.0 on pupils/mouth/tie/dark fills L*<28; 0.75 Iro-Tore skin/folds)
      - `region_flags` (0.05 orbital/buccal floor, 0.50 default, 0.95 trim)
      - `material_ctrl` (shadowWarmthShift, shadowDepth, terminatorBias, specSssSigned)
    """
    h, w, _ = albedo_lin.shape
    albedo_srgb_u8 = np.clip(np.round(linear_to_srgb(albedo_lin) * 255.0), 0, 255).astype(np.uint8)
    lab = rgb_uint8_to_lab(albedo_srgb_u8)
    l_star = lab[:, :, 0]
    a_star = lab[:, :, 1]
    b_star = lab[:, :, 2]

    # Material semantic heuristics in CIE Lab
    is_dark = l_star < 28.0
    is_white = (l_star > 80.0) & ((a_star * a_star + b_star * b_star) < 120.0)
    is_skin = is_head_mask & (~is_dark) & (~is_white) & (a_star > 2.0) & (b_star > 4.0) & (l_star > 42.0)

    # Ink tint weight: 0.0 on dark fills / eyes / teeth / tongue / brows; 0.75 on skin/folds
    ink_tint = np.where(is_dark | is_eye_sclera | is_teeth | is_brows | is_tongue, 0.0, 0.65)
    ink_tint = np.where(is_skin, 0.75, ink_tint).astype(np.float32)

    # Region flags: 0.05 orbital/buccal floor, 0.50 default, 0.95 trim
    region_flags = np.full((h, w), 0.50, dtype=np.float32)
    region_flags[is_eye_sclera | is_teeth | is_tongue] = 0.05

    # uMaterialCtrlTex: R=shadowWarmthShift, G=shadowDepth, B=terminatorBias (0.5 neutral), A=specSssSigned
    shadow_warmth = np.full((h, w), 0.65, dtype=np.float32)
    shadow_warmth[is_skin] = 0.92
    shadow_warmth[is_white | is_eye_sclera | is_teeth] = 0.20
    shadow_warmth[is_dark] = 0.68
    shadow_warmth[is_tongue] = 0.88

    shadow_depth = np.full((h, w), 0.66, dtype=np.float32)
    shadow_depth[is_skin] = 0.44
    shadow_depth[is_white | is_eye_sclera | is_teeth] = 0.23
    shadow_depth[is_dark] = 0.72
    shadow_depth[is_tongue] = 0.48

    terminator_bias = np.full((h, w), 0.50, dtype=np.float32)

    # specSssSigned: [0..0.45) SSS (skin/tongue), 0.50 matte (cloth/teeth), (0.55..1.0] spec (hair/hat/dark/cornea)
    spec_sss = np.full((h, w), 0.50, dtype=np.float32)
    spec_sss[is_skin | is_tongue] = 0.30
    spec_sss[is_eye_sclera] = 0.78
    spec_sss[is_dark] = 0.68

    ctrl = np.stack([shadow_warmth, shadow_depth, terminator_bias, spec_sss], axis=-1).astype(np.float32)
    ctrl = np.where(valid_uv[:, :, None], ctrl, np.array([0.65, 0.50, 0.50, 0.50], dtype=np.float32))
    return ink_tint, region_flags, ctrl


def _hex_to_linear_rgb(hex_str: Any, fallback: tuple[float, float, float]) -> list[float]:
    """Converts `#RRGGBB` sRGB hex string to linear [r, g, b] float list in [0..1]."""
    if isinstance(hex_str, str):
        clean = hex_str.strip().lstrip("#")
        if len(clean) == 6:
            try:
                r = int(clean[0:2], 16) / 255.0
                g = int(clean[2:4], 16) / 255.0
                b = int(clean[4:6], 16) / 255.0
                lin = srgb_to_linear(np.array([r, g, b], dtype=np.float64))
                return [round(float(lin[0]), 6), round(float(lin[1]), 6), round(float(lin[2]), 6)]
            except ValueError:
                pass
    return [float(fallback[0]), float(fallback[1]), float(fallback[2])]


def _compute_patch_ncc(patch_a: np.ndarray, patch_b: np.ndarray) -> float:
    """Zero-mean normalized cross-correlation (checking unflipped and horizontally mirrored)."""
    a = patch_a.astype(np.float32)
    b = patch_b.astype(np.float32)
    if a.size == 0 or b.size == 0:
        return 0.0
    a_zm = a - float(np.mean(a))
    a_norm = float(np.sqrt(np.sum(a_zm * a_zm)))
    if a_norm < 1e-5:
        return 0.0
    best = -1.0
    for b_cand in (b, b[:, ::-1]):
        b_zm = b_cand - float(np.mean(b_cand))
        b_norm = float(np.sqrt(np.sum(b_zm * b_zm)))
        if b_norm < 1e-5:
            continue
        ncc = float(np.sum(a_zm * b_zm)) / (a_norm * b_norm)
        if ncc > best:
            best = ncc
    return max(0.0, best)


def _paint_pure_sclera_and_facial_rects(
    albedo_lin: np.ndarray,
    ink_mask: np.ndarray,
    valid_uv: np.ndarray,
    sclera_color_lin: np.ndarray,
    teeth_color_lin: np.ndarray,
    tongue_color_lin: np.ndarray,
    brow_color_lin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Paints Eye_L [0.75, 0.00, 0.875, 0.125] and Eye_R [0.875, 0.00, 1.00, 0.125]
    strictly pure sclera free of any baked 0° dark iris/pupil, plus Teeth/Brows/Tongue rects.
    Returns distinct masks: `(out_alb, out_ink, out_valid, eye_all, teeth_all, brows_all, tongue_all)`.
    """
    h, w, _ = albedo_lin.shape
    uu = (np.arange(w, dtype=np.float32) + 0.5) / float(w)
    vv = (np.arange(h, dtype=np.float32) + 0.5) / float(h)
    ug, vg = np.meshgrid(uu, vv)

    def _in_rect(r: tuple[float, float, float, float]) -> np.ndarray:
        return (ug >= r[0]) & (ug <= r[2]) & (vg >= r[1]) & (vg <= r[3])

    eye_l = _in_rect(EYE_UV_RECT_L)
    eye_r = _in_rect(EYE_UV_RECT_R)
    eye_all = eye_l | eye_r
    teeth_all = _in_rect(TEETH_UV_RECT)
    brows_all = _in_rect(BROWS_UV_RECT_L) | _in_rect(BROWS_UV_RECT_R)
    tongue_all = _in_rect(TONGUE_UV_RECT)

    out_alb = albedo_lin.copy()
    out_ink = ink_mask.copy()
    out_valid = valid_uv.copy()

    # Pure sclera everywhere inside Eye_L and Eye_R (0 baked iris!)
    out_alb[eye_all] = sclera_color_lin
    out_ink[eye_all] = 0.0
    out_valid[eye_all] = True

    # Fill uncovered facial rects cleanly so Teeth/Brows/Tongue always have valid linear texels
    teeth_fill = teeth_all & (~valid_uv)
    if np.any(teeth_fill):
        out_alb[teeth_fill] = teeth_color_lin
        out_ink[teeth_fill] = 0.0
        out_valid[teeth_fill] = True

    brows_fill = brows_all & (~valid_uv)
    if np.any(brows_fill):
        out_alb[brows_fill] = brow_color_lin
        out_ink[brows_fill] = 0.0
        out_valid[brows_fill] = True

    tongue_fill = tongue_all & (~valid_uv)
    if np.any(tongue_fill):
        out_alb[tongue_fill] = tongue_color_lin
        out_ink[tongue_fill] = 0.0
        out_valid[tongue_fill] = True

    return out_alb, out_ink, out_valid, eye_all, teeth_all, brows_all, tongue_all


def _resolve_tier_sizes(tier: str) -> tuple[int, int, int, int]:
    """Returns `(albedo_sz, ink_ao_sz, mat_ctrl_sz, ao_rays)`."""
    t = tier.strip().lower()
    if t in ("ultra_99", "ultra"):
        return 1024, 1024, 512, 24
    if t in ("hero_3d", "hero"):
        return 1024, 1024, 512, 16
    if t in ("fast_draft", "draft"):
        return 1024, 512, 256, 16
    if t in ("route_a", "route_a_stick_line"):
        return 256, 256, 256, 8
    return 1024, 1024, 512, 16


def _build_precomputed_uv_result(
    v_arr: np.ndarray,
    tris: np.ndarray,
    texcoord_0: np.ndarray,
    facial_face_mask: np.ndarray | None = None,
    facial_part_per_face: list[str] | None = None,
) -> DisjointUvResult:
    """Preserves precomputed disjoint UVs (e.g. `route_a_sdf.py` `[0,0.75]` body + `[0.75,1.0]` facial)."""
    uv_arr = np.asarray(texcoord_0, dtype=np.float32)
    if uv_arr.shape != (v_arr.shape[0], 2):
        raise ValueError(f"texcoord_0 shape {uv_arr.shape} != ({v_arr.shape[0]}, 2)")

    f_cnt = tris.shape[0]
    if facial_face_mask is not None:
        f_facial = np.asarray(facial_face_mask, dtype=bool)
    else:
        # Detect faces already mapped into [0.75, 1.00] facial_eyes_mouth UV partition
        tri_u = uv_arr[tris, 0]
        f_facial = np.all(tri_u >= (0.75 - 1e-4), axis=1) if f_cnt > 0 else np.zeros((0,), dtype=bool)

    uv_rects = {
        "bodyUvRect": list(BODY_UV_RECT),
        "faceUvRect": list(FACE_UV_RECT),
        "eyeUvRectL": list(EYE_UV_RECT_L),
        "eyeUvRectR": list(EYE_UV_RECT_R),
        "teethUvRect": list(TEETH_UV_RECT),
        "teethUpperUvRect": list(TEETH_UPPER_UV_RECT),
        "teethLowerUvRect": list(TEETH_LOWER_UV_RECT),
        "browsUvRectL": list(BROWS_UV_RECT_L),
        "browsUvRectR": list(BROWS_UV_RECT_R),
        "tongueUvRect": list(TONGUE_UV_RECT),
    }

    return DisjointUvResult(
        vertices_split=v_arr.astype(np.float32),
        faces_split=tris.astype(np.uint32),
        uv0=uv_arr,
        xref=np.arange(v_arr.shape[0], dtype=np.int32),
        body_face_mask=~f_facial,
        facial_face_mask=f_facial,
        facial_part_tags=list(facial_part_per_face) if facial_part_per_face else [],
        uv_rects=uv_rects,
        backend="precomputed-disjoint-uv",
    )


def project_albedo_and_control_maps(
    vertices: Any,
    faces: Any,
    front_image: Any,
    normals: Any = None,
    head_mask: Any = None,
    facial_face_mask: Any = None,
    facial_part_per_face: list[str] | None = None,
    multiview_images: dict[int, Any] | None = None,
    part_masks: dict[str, np.ndarray] | None = None,
    style_dna: dict[str, Any] | None = None,
    tier: str = "hero_3d",
    route: str = "route_b_cartoon",
    uv_result: DisjointUvResult | None = None,
    guided_back_override: bool = False,
    texcoord_0: Any = None,
) -> AlbedoProjectionResult:
    """
    Full E4 painting, de-lighting, xatlas/fallback UV, 360° fusion & 3-texture split pipeline.
    Supports Mode 1 (single-view front + 90° perimeter wrap + deep-back band) and
    Mode 2 (multi-view 128² MRF graph-cut + 6px seam-band Poisson + posterior veto).
    """
    t0 = time.perf_counter()
    timings_ms: dict[str, float] = {}

    albedo_sz, ink_ao_sz, ctrl_sz, ao_rays = _resolve_tier_sizes(tier)
    v_arr = np.asarray(vertices, dtype=np.float32)
    tris = _triangulate_faces(faces)
    n_arr = np.asarray(normals, dtype=np.float32) if normals is not None else _compute_vertex_normals(v_arr, tris)

    # Expand quad-level facial masks/tags to triangulated faces if needed
    raw_f_len = len(faces) if hasattr(faces, "__len__") else tris.shape[0]
    if facial_face_mask is not None:
        ff_arr = np.asarray(facial_face_mask, dtype=bool)
        if ff_arr.shape[0] == raw_f_len and tris.shape[0] == 2 * raw_f_len:
            facial_face_mask = np.repeat(ff_arr, 2)
    if facial_part_per_face is not None and len(facial_part_per_face) == raw_f_len and tris.shape[0] == 2 * raw_f_len:
        facial_part_per_face = [tag for tag in facial_part_per_face for _ in range(2)]

    # 1. Intrinsic De-lighting & Ink Extraction on front view (and any multi-views)
    t_delight = time.perf_counter()
    front_for_delight = front_image
    if route == "route_a_stick_line" and front_image is not None:
        arr_f = np.asarray(front_image, dtype=np.uint8)
        if arr_f.ndim == 3 and arr_f.shape[2] == 4:
            fg_alpha = arr_f[:, :, 3] > 16
            if HAS_SCIPY and ndi is not None and np.any(fg_alpha):
                filled_fg = ndi.binary_fill_holes(fg_alpha)
                hollow_interior = filled_fg & (~fg_alpha)
                if np.any(hollow_interior):
                    arr_f = arr_f.copy()
                    arr_f[hollow_interior] = np.array([250, 246, 236, 255], dtype=np.uint8)
                    front_for_delight = arr_f
    delight_front = delight_and_extract_ink(front_for_delight, part_masks=part_masks, style_dna=style_dna)
    timings_ms["delight_ms"] = round((time.perf_counter() - t_delight) * 1000.0, 2)

    # 2. Disjoint TEXCOORD_0 UV Partition (preserve precomputed Route A / facial UVs if supplied)
    t_uv = time.perf_counter()
    if uv_result is None:
        if texcoord_0 is not None:
            uv_result = _build_precomputed_uv_result(
                v_arr,
                tris,
                texcoord_0=np.asarray(texcoord_0, dtype=np.float32),
                facial_face_mask=np.asarray(facial_face_mask, dtype=bool) if facial_face_mask is not None else None,
                facial_part_per_face=facial_part_per_face,
            )
        else:
            uv_result = unwrap_disjoint_uv_atlas(
                v_arr,
                tris,
                normals=n_arr,
                head_mask=head_mask,
                facial_face_mask=facial_face_mask,
                facial_part_per_face=facial_part_per_face,
                atlas_size=albedo_sz,
            )
    timings_ms["uv_unwrap_ms"] = round((time.perf_counter() - t_uv) * 1000.0, 2)

    # 3. 16/24-Ray BVH Cavity AO on welded vertices, scattered via xref
    t_ao = time.perf_counter()
    ao_weld = compute_cavity_ao_bvh(v_arr, tris, normals=n_arr, n_rays=ao_rays, radius_m=CAVITY_AO_RADIUS_M)
    ao_split = ao_weld[uv_result.xref]
    n_split = n_arr[uv_result.xref]
    if head_mask is not None:
        h_mask_weld = np.asarray(head_mask, dtype=bool)
    else:
        y_min, y_max = float(v_arr[:, 1].min()), float(v_arr[:, 1].max())
        h_mask_weld = v_arr[:, 1] >= (y_min + 0.72 * max(1e-4, y_max - y_min))
    head_split = h_mask_weld[uv_result.xref].astype(np.float32)
    timings_ms["cavity_ao_ms"] = round((time.perf_counter() - t_ao) * 1000.0, 2)

    # 4. 2x SSAA UV Rasterization (or 1x for fast small tiers; always 2x for Hero/Draft)
    t_rast = time.perf_counter()
    ssaa_sz = min(2048, albedo_sz * 2) if albedo_sz >= 512 else albedo_sz * 2
    f_idx_ssaa, bary_ssaa = rasterize_uv_attributes(uv_result.uv0, uv_result.faces_split, ssaa_sz, ssaa_sz)
    valid_ssaa = f_idx_ssaa >= 0
    timings_ms["uv_raster_ms"] = round((time.perf_counter() - t_rast) * 1000.0, 2)

    # Interpolate 3D position, normal, AO, head flag at covered UV pixels
    pos_ssaa = np.zeros((ssaa_sz, ssaa_sz, 3), dtype=np.float32)
    norm_ssaa = np.zeros((ssaa_sz, ssaa_sz, 3), dtype=np.float32)
    ao_ssaa = np.ones((ssaa_sz, ssaa_sz), dtype=np.float32)
    head_ssaa = np.zeros((ssaa_sz, ssaa_sz), dtype=np.float32)

    if np.any(valid_ssaa):
        vf = f_idx_ssaa[valid_ssaa]
        vb = bary_ssaa[valid_ssaa]
        tri_v = uv_result.faces_split[vf]
        p_interp = (
            vb[:, 0:1] * uv_result.vertices_split[tri_v[:, 0]]
            + vb[:, 1:2] * uv_result.vertices_split[tri_v[:, 1]]
            + vb[:, 2:3] * uv_result.vertices_split[tri_v[:, 2]]
        )
        n_interp = (
            vb[:, 0:1] * n_split[tri_v[:, 0]]
            + vb[:, 1:2] * n_split[tri_v[:, 1]]
            + vb[:, 2:3] * n_split[tri_v[:, 2]]
        )
        nl = np.linalg.norm(n_interp, axis=1, keepdims=True)
        n_interp = np.where(nl > 1e-8, n_interp / np.maximum(nl, 1e-8), np.array([[0.0, 0.0, 1.0]]))
        ao_interp = (
            vb[:, 0] * ao_split[tri_v[:, 0]]
            + vb[:, 1] * ao_split[tri_v[:, 1]]
            + vb[:, 2] * ao_split[tri_v[:, 2]]
        )
        h_interp = (
            vb[:, 0] * head_split[tri_v[:, 0]]
            + vb[:, 1] * head_split[tri_v[:, 1]]
            + vb[:, 2] * head_split[tri_v[:, 2]]
        )
        pos_ssaa[valid_ssaa] = p_interp
        norm_ssaa[valid_ssaa] = n_interp
        ao_ssaa[valid_ssaa] = ao_interp
        head_ssaa[valid_ssaa] = h_interp

    # Foreground bounding box inside delighted front image
    ys_f, xs_f = np.where(delight_front.fg_mask)
    fh_img, fw_img = delight_front.ext_linear.shape[:2]
    if xs_f.size > 0:
        fg_bbox = (
            float(xs_f.min()) / float(max(1, fw_img - 1)),
            float(ys_f.min()) / float(max(1, fh_img - 1)),
            float(xs_f.max()) / float(max(1, fw_img - 1)),
            float(ys_f.max()) / float(max(1, fh_img - 1)),
        )
    else:
        fg_bbox = (0.0, 0.0, 1.0, 1.0)

    v_min3 = v_arr.min(axis=0)
    v_max3 = v_arr.max(axis=0)
    cx3 = 0.5 * float(v_min3[0] + v_max3[0])
    cz3 = 0.5 * float(v_min3[2] + v_max3[2])

    # Build row-wise silhouette perimeter edge lookup for 90° wrap (Mode 1)
    row_edge_left = np.zeros((fh_img, 3), dtype=np.float32)
    row_edge_right = np.zeros((fh_img, 3), dtype=np.float32)
    global_med_col = np.median(delight_front.albedo_linear[delight_front.fg_mask], axis=0) if np.any(delight_front.fg_mask) else np.array([0.2, 0.2, 0.2], dtype=np.float32)
    for ry in range(fh_img):
        row_fg = np.where(delight_front.omega_seed[ry])[0]
        if row_fg.size > 0:
            il = int(min(row_fg[-1], row_fg[0] + 1))
            ir = int(max(row_fg[0], row_fg[-1] - 1))
            row_edge_left[ry] = delight_front.albedo_linear[ry, il]
            row_edge_right[ry] = delight_front.albedo_linear[ry, ir]
        else:
            row_edge_left[ry] = global_med_col
            row_edge_right[ry] = global_med_col

    band_colors, back_global_col = _compute_part_back_colors(delight_front)

    t_fuse = time.perf_counter()
    # 5. Mode 1 (Single-View) vs Mode 2 (Multi-View MRF + 6px Seam-Band Poisson)
    is_multiview = bool(multiview_images and len(multiview_images) >= 2)
    albedo_ssaa_lin = np.zeros((ssaa_sz, ssaa_sz, 3), dtype=np.float32)
    ink_ssaa = np.zeros((ssaa_sz, ssaa_sz), dtype=np.float32)

    u0, v0_img, z0 = _build_ortho_projection_coords(pos_ssaa, v_min3, v_max3, 0.0, fg_bbox)
    front_samp_lin = _sample_image_bilinear(delight_front.ext_linear, u0, v0_img)
    front_samp_ink = _sample_image_bilinear(delight_front.ext_ink, u0, v0_img)

    veto_telemetry: dict[str, Any] = {
        "nccBack": 0.0,
        "headEyeVetoApplied": False,
        "torsoShirtVetoApplied": False,
    }

    if not is_multiview:
        # Mode 1: Front (Nz > 0.25) + 90° cylindrical-perimeter edge-color wrap (Nz in [-0.20, 0.25]) + deep-back band (Nz < -0.20)
        nz = norm_ssaa[:, :, 2]
        nx = norm_ssaa[:, :, 0]
        row_idx = np.clip(np.round(v0_img * float(fh_img - 1)).astype(np.int32), 0, fh_img - 1)
        side_col = np.where((nx < 0.0)[:, :, None], row_edge_left[row_idx], row_edge_right[row_idx])

        # Deep-back vertical band color excluding shirt/tie center box
        y_norm_down = np.clip(1.0 - (pos_ssaa[:, :, 1] - v_min3[1]) / max(1e-4, float(v_max3[1] - v_min3[1])), 0.0, 1.0)
        b_idx = np.clip(np.floor(y_norm_down * band_colors.shape[0]).astype(np.int32), 0, band_colors.shape[0] - 1)
        back_col = band_colors[b_idx]

        # Route A stick-figure: keep hollow circle head interior, sides & back paper-white (#FAF6EC)
        # instead of flooding the cranium with dilated black outline ink!
        if route == "route_a_stick_line":
            paper_lin = srgb_to_linear(np.array([250.0, 246.0, 236.0]) / 255.0).astype(np.float32)
            if HAS_PIL and Image is not None and isinstance(front_image, Image.Image):
                raw_rgba_arr = np.asarray(front_image.convert("RGBA"), dtype=np.uint8)
            else:
                raw_rgba_arr = np.asarray(front_image, dtype=np.uint8)
                if raw_rgba_arr.ndim == 3 and raw_rgba_arr.shape[2] == 3:
                    raw_rgba_arr = np.concatenate(
                        [raw_rgba_arr, np.full((raw_rgba_arr.shape[0], raw_rgba_arr.shape[1], 1), 255, dtype=np.uint8)],
                        axis=-1,
                    )
            raw_alpha = _sample_image_bilinear(
                (raw_rgba_arr[:, :, 3:4].astype(np.float32) / 255.0), u0, v0_img
            )[:, :, 0]
            raw_rgb_lin = _sample_image_bilinear(
                srgb_to_linear(raw_rgba_arr[:, :, :3].astype(np.float32) / 255.0), u0, v0_img
            )
            is_head_ssaa = head_ssaa > 0.5
            # On head: only keep actual drawn ink strokes (opaque + dark), fill hollow interior with paper_lin
            is_drawn_ink_head = is_head_ssaa & (raw_alpha > 0.45) & (np.mean(raw_rgb_lin, axis=2) < 0.35)
            front_samp_lin = np.where(
                is_head_ssaa[:, :, None],
                np.where(is_drawn_ink_head[:, :, None], raw_rgb_lin, paper_lin[None, None, :]),
                front_samp_lin,
            )
            front_samp_ink = np.where(
                is_head_ssaa,
                np.where(is_drawn_ink_head, 1.0, 0.0),
                front_samp_ink,
            ).astype(np.float32)
            side_col = np.where(is_head_ssaa[:, :, None], paper_lin[None, None, :], side_col)
            back_col = np.where(is_head_ssaa[:, :, None], paper_lin[None, None, :], back_col)

        # Smooth angular blend across zones
        w_front = np.clip((nz - 0.15) / 0.15, 0.0, 1.0)
        w_back = np.clip((-0.15 - nz) / 0.15, 0.0, 1.0)
        w_side = np.clip(1.0 - w_front - w_back, 0.0, 1.0)

        albedo_ssaa_lin = (
            w_front[:, :, None] * front_samp_lin
            + w_side[:, :, None] * side_col
            + w_back[:, :, None] * back_col
        ).astype(np.float32)
        ink_ssaa = np.where(nz > 0.20, front_samp_ink, 0.0).astype(np.float32)
    else:
        # Mode 2: Multi-view fusion via 128² MRF graph-cut + strictly 6 px seam-band Poisson
        assert multiview_images is not None
        angles = sorted(multiview_images.keys())
        k_views = len(angles)

        # Downsample coverage & geometry to working atlas size (`albedo_sz`, e.g. 1024²) for 6px Poisson,
        # and to `128²` for MRF graph-cut
        work_sz = albedo_sz
        f_idx_w, bary_w = (f_idx_ssaa, bary_ssaa) if ssaa_sz == work_sz else rasterize_uv_attributes(uv_result.uv0, uv_result.faces_split, work_sz, work_sz)
        valid_w = f_idx_w >= 0
        pos_w = np.zeros((work_sz, work_sz, 3), dtype=np.float32)
        norm_w = np.zeros((work_sz, work_sz, 3), dtype=np.float32)
        head_w = np.zeros((work_sz, work_sz), dtype=np.float32)
        if np.any(valid_w):
            vf_w = f_idx_w[valid_w]
            vb_w = bary_w[valid_w]
            tv_w = uv_result.faces_split[vf_w]
            pos_w[valid_w] = (
                vb_w[:, 0:1] * uv_result.vertices_split[tv_w[:, 0]]
                + vb_w[:, 1:2] * uv_result.vertices_split[tv_w[:, 1]]
                + vb_w[:, 2:3] * uv_result.vertices_split[tv_w[:, 2]]
            )
            nw_i = (
                vb_w[:, 0:1] * n_split[tv_w[:, 0]]
                + vb_w[:, 1:2] * n_split[tv_w[:, 1]]
                + vb_w[:, 2:3] * n_split[tv_w[:, 2]]
            )
            nwl = np.linalg.norm(nw_i, axis=1, keepdims=True)
            norm_w[valid_w] = np.where(nwl > 1e-8, nw_i / np.maximum(nwl, 1e-8), np.array([[0.0, 0.0, 1.0]]))
            head_w[valid_w] = (
                vb_w[:, 0] * head_split[tv_w[:, 0]]
                + vb_w[:, 1] * head_split[tv_w[:, 1]]
                + vb_w[:, 2] * head_split[tv_w[:, 2]]
            )

        view_imgs_w = np.zeros((k_views, work_sz, work_sz, 3), dtype=np.float32)
        view_inks_w = np.zeros((k_views, work_sz, work_sz), dtype=np.float32)
        view_weights_w = np.zeros((k_views, work_sz, work_sz), dtype=np.float32)

        # Outer coat darkness check (L* < 32 strictly on outer coat, NOT whole foreground!)
        fh_d, fw_d = delight_front.fg_mask.shape
        fys, fxs = np.where(delight_front.fg_mask)
        if fxs.size > 0:
            fy0, fy1 = int(fys.min()), int(fys.max())
            fx0, fx1 = int(fxs.min()), int(fxs.max())
        else:
            fy0, fy1, fx0, fx1 = 0, fh_d - 1, 0, fw_d - 1
        f_h_span = max(1.0, float(fy1 - fy0))
        f_w_span = max(1.0, float(fx1 - fx0))
        f_cx = 0.5 * float(fx0 + fx1)
        fyy, fxx = np.mgrid[0:fh_d, 0:fw_d]

        outer_coat_mask = (
            delight_front.fg_mask
            & (fyy >= int(fy0 + 0.34 * f_h_span))
            & (fyy <= int(fy0 + 0.80 * f_h_span))
            & (np.abs(fxx - f_cx) >= 0.22 * f_w_span)
        )
        if part_masks:
            coat_part = np.zeros((fh_d, fw_d), dtype=bool)
            for pname in ("coat_skirt", "torso"):
                if pname in part_masks and part_masks[pname].shape == (fh_d, fw_d):
                    coat_part |= np.asarray(part_masks[pname], dtype=bool)
            if int(coat_part.sum()) >= 16:
                outer_coat_mask = coat_part & delight_front.fg_mask & (np.abs(fxx - f_cx) >= 0.18 * f_w_span)

        if int(outer_coat_mask.sum()) >= 8:
            outer_coat_l = float(np.mean(delight_front.albedo_lab[outer_coat_mask, 0]))
            coat_non_ink = outer_coat_mask & (delight_front.m_ink < 0.35)
            back_torso_coat_col = np.median(
                delight_front.albedo_linear[coat_non_ink if int(coat_non_ink.sum()) >= 4 else outer_coat_mask],
                axis=0,
            ).astype(np.float32)
        else:
            outer_coat_l = float(np.mean(delight_front.albedo_lab[delight_front.fg_mask, 0])) if np.any(delight_front.fg_mask) else 50.0
            back_torso_coat_col = back_global_col

        front_dark_coat = outer_coat_l < 32.0

        # Front 0° upper head luminance patch for 180° NCC_back eye veto
        f_hy0, f_hy1 = int(fy0 + 0.04 * f_h_span), max(int(fy0 + 0.04 * f_h_span) + 4, int(fy0 + 0.32 * f_h_span))
        f_hx0, f_hx1 = int(fx0 + 0.22 * f_w_span), max(int(fx0 + 0.22 * f_w_span) + 4, int(fx1 - 0.22 * f_w_span))
        front_head_patch_32 = _resize_array(
            delight_front.albedo_lab[f_hy0:f_hy1, f_hx0:f_hx1, 0], 32, 32, linear=True
        )
        front_crown_mask = (
            delight_front.fg_mask
            & (fyy >= fy0)
            & (fyy <= int(fy0 + 0.16 * f_h_span))
            & (delight_front.m_ink <= 0.25)
        )
        front_crown_col = (
            np.median(delight_front.albedo_linear[front_crown_mask], axis=0).astype(np.float32)
            if int(front_crown_mask.sum()) >= 4
            else band_colors[1]
        )

        for vi_idx, ang in enumerate(angles):
            v_img = front_image if ang == 0 else multiview_images[ang]
            del_v = delight_front if ang == 0 else delight_and_extract_ink(v_img, style_dna=style_dna)

            # Posterior 180° head NCC + dark-ring eye veto AND torso-only shirt/tie veto
            if ang == 180 and not guided_back_override:
                vh, vw, _ = del_v.albedo_lab.shape
                bys, bxs = np.where(del_v.fg_mask)
                if bxs.size > 0:
                    vy0, vy1 = int(bys.min()), int(bys.max())
                    vx0, vx1 = int(bxs.min()), int(bxs.max())
                else:
                    vy0, vy1, vx0, vx1 = 0, vh - 1, 0, vw - 1
                vfh = max(1.0, float(vy1 - vy0))
                vfw = max(1.0, float(vx1 - vx0))
                v_cx = 0.5 * float(vx0 + vx1)
                byy, bxx = np.mgrid[0:vh, 0:vw]

                # 1. 180° Head NCC + dark-ring eye veto (NCC_back <= 0.08)
                b_hy0, b_hy1 = int(vy0 + 0.04 * vfh), max(int(vy0 + 0.04 * vfh) + 4, int(vy0 + 0.32 * vfh))
                b_hx0, b_hx1 = int(vx0 + 0.22 * vfw), max(int(vx0 + 0.22 * vfw) + 4, int(vx1 - 0.22 * vfw))
                back_head_patch_32 = _resize_array(
                    del_v.albedo_lab[b_hy0:b_hy1, b_hx0:b_hx1, 0], 32, 32, linear=True
                )
                ncc_back = _compute_patch_ncc(front_head_patch_32, back_head_patch_32)
                veto_telemetry["nccBack"] = round(float(ncc_back), 4)

                head_center_zone = (
                    (byy >= int(vy0 + 0.06 * vfh))
                    & (byy <= int(vy0 + 0.30 * vfh))
                    & (np.abs(bxx - v_cx) <= 0.26 * vfw)
                )
                hc_fg = head_center_zone & del_v.fg_mask
                sclera_face_px = int((hc_fg & (del_v.albedo_lab[:, :, 0] > 65.0)).sum())
                dark_ring_px = int((hc_fg & ((del_v.albedo_lab[:, :, 0] < 30.0) | (del_v.m_ink > 0.30))).sum())
                has_dark_ring_eyes = (dark_ring_px >= 6) and (sclera_face_px >= 12)

                if ncc_back > 0.08 or has_dark_ring_eyes:
                    # Sample solid hair/cranium fill from upper crown/side perimeter outside central eye box
                    hair_ring = (
                        del_v.fg_mask
                        & (byy >= vy0)
                        & (byy <= int(vy0 + 0.30 * vfh))
                        & (~head_center_zone)
                        & (del_v.m_ink <= 0.25)
                    )
                    head_cranium_col = (
                        np.median(del_v.albedo_linear[hair_ring], axis=0).astype(np.float32)
                        if int(hair_ring.sum()) >= 8
                        else front_crown_col
                    )
                    del_v.ext_linear[head_center_zone] = head_cranium_col
                    del_v.ext_ink[head_center_zone] = 0.0
                    veto_telemetry["headEyeVetoApplied"] = True

                # 2. 180° Torso-only shirt/tie veto (NEVER overwrite full image [:, :]!)
                cy0, cy1 = int(vy0 + 0.35 * vfh), max(int(vy0 + 0.35 * vfh) + 2, int(vy0 + 0.68 * vfh))
                cx0, cx1 = int(vx0 + 0.35 * vfw), max(int(vx0 + 0.35 * vfw) + 2, int(vx0 + 0.65 * vfw))
                t_center_fg = del_v.fg_mask[cy0:cy1, cx0:cx1]
                if int(t_center_fg.sum()) >= 8:
                    center_l = float(np.mean(del_v.albedo_lab[cy0:cy1, cx0:cx1, 0][t_center_fg]))
                else:
                    center_l = float(np.mean(del_v.albedo_lab[cy0:cy1, cx0:cx1, 0]))

                if front_dark_coat and center_l > 65.0:
                    # Overwrite ONLY torso pixels (preserving back hair, crown, headgear, and legs!)
                    torso_veto_mask = (
                        (byy >= int(vy0 + 0.33 * vfh))
                        & (byy <= int(vy0 + 0.78 * vfh))
                        & (np.abs(bxx - v_cx) <= 0.34 * vfw)
                    )
                    del_v.ext_linear[torso_veto_mask] = back_torso_coat_col
                    del_v.ext_ink[torso_veto_mask] = 0.0
                    veto_telemetry["torsoShirtVetoApplied"] = True

            # Per-view foreground bounding box fg_bbox_v (never reuse 0° fg_bbox on 90°/180°/270°)
            bys_v, bxs_v = np.where(del_v.fg_mask)
            if bxs_v.size > 0 and bys_v.size > 0:
                vh_v, vw_v = del_v.fg_mask.shape[:2]
                fg_bbox_v = (
                    float(bxs_v.min()) / float(max(1, vw_v)),
                    float(bys_v.min()) / float(max(1, vh_v)),
                    float(bxs_v.max() + 1) / float(max(1, vw_v)),
                    float(bys_v.max() + 1) / float(max(1, vh_v)),
                )
            else:
                fg_bbox_v = (0.0, 0.0, 1.0, 1.0)

            uv_v, vv_v, depth_v = _build_ortho_projection_coords(pos_w, v_min3, v_max3, float(ang), fg_bbox_v)
            samp_col = _sample_image_bilinear(del_v.ext_linear, uv_v, vv_v)
            samp_ink = _sample_image_bilinear(del_v.ext_ink, uv_v, vv_v)

            rad = math.radians(float(ang))
            dv = np.array([math.sin(rad), 0.0, math.cos(rad)], dtype=np.float32)
            ndot = norm_w[:, :, 0] * dv[0] + norm_w[:, :, 1] * dv[1] + norm_w[:, :, 2] * dv[2]
            wv = np.where(ndot >= 0.35, (np.maximum(0.0, ndot - 0.35) ** 4.0), 0.0).astype(np.float32)

            # Orthographic depth_buf_v occlusion masking
            buf_res = work_sz
            ix_v = np.clip(np.round(uv_v * float(buf_res - 1)).astype(np.int32), 0, buf_res - 1)
            iy_v = np.clip(np.round(vv_v * float(buf_res - 1)).astype(np.int32), 0, buf_res - 1)
            vis_mask = valid_w & (ndot >= 0.35)
            if np.any(vis_mask):
                depth_buf_v = np.full((buf_res, buf_res), -1e9, dtype=np.float32)
                np.maximum.at(depth_buf_v, (iy_v[vis_mask], ix_v[vis_mask]), depth_v[vis_mask])
                span_xz = max(1e-4, float(max(v_max3[0] - v_min3[0], v_max3[2] - v_min3[2])))
                occ_eps = 0.03 * span_xz
                unoccluded = depth_v >= (depth_buf_v[iy_v, ix_v] - occ_eps)
                wv = np.where(unoccluded, wv, 0.0).astype(np.float32)

            # Front face priority: w_{90,180,270} = 0 inside front head face when N·d0 > 0.30
            if ang != 0:
                front_face_prio = (head_w > 0.5) & (norm_w[:, :, 2] > 0.30)
                wv = np.where(front_face_prio, 0.0, wv)

            view_imgs_w[vi_idx] = samp_col
            view_inks_w[vi_idx] = samp_ink
            view_weights_w[vi_idx] = np.where(valid_w, wv, 0.0)

        # Downsample weights & colors to 128² super-texels for fast MRF graph-cut
        g = MRF_GRID_SIZE
        valid_128 = _resize_array(valid_w.astype(np.float32), g, g, linear=False) > 0.5
        data_costs_128 = np.zeros((k_views, g, g), dtype=np.float32)
        cols_128 = np.zeros((k_views, g, g, 3), dtype=np.float32)
        for vi_idx in range(k_views):
            w_128 = _resize_array(view_weights_w[vi_idx], g, g, linear=True)
            data_costs_128[vi_idx] = -np.log(np.clip(w_128, 1e-4, 1.0))
            cols_128[vi_idx] = _resize_array(view_imgs_w[vi_idx], g, g, linear=True)

        labels_128 = solve_mrf_128_graph_cut(data_costs_128, cols_128, valid_128)
        labels_w = _resize_array(labels_128.astype(np.float32), work_sz, work_sz, linear=False).astype(np.int32)
        labels_w = np.clip(labels_w, 0, k_views - 1)
        # Hard-lock 0° front user drawing on front-facing head/face/horns so side/back views never bleed muddy artifacts
        if 0 in angles:
            front_idx = angles.index(0)
            front_head_lock = (head_w > 0.5) & (norm_w[:, :, 2] > 0.25)
            labels_w = np.where(front_head_lock, front_idx, labels_w)

        yy_w, xx_w = np.mgrid[0:work_sz, 0:work_sz]
        comp_w = view_imgs_w[labels_w, yy_w, xx_w]
        ink_w = view_inks_w[labels_w, yy_w, xx_w]

        # Strictly 6 px seam-band Poisson solve
        albedo_work_lin = solve_seam_band_poisson_6px(comp_w, view_imgs_w, labels_w, valid_w, band_px=SEAM_POISSON_BAND_PX)
        # Keep SSAA ink if same size, else resize
        albedo_ssaa_lin = albedo_work_lin if ssaa_sz == work_sz else _resize_array(albedo_work_lin, ssaa_sz, ssaa_sz, linear=True)
        ink_ssaa = ink_w if ssaa_sz == work_sz else _resize_array(ink_w, ssaa_sz, ssaa_sz, linear=True)
        valid_ssaa = valid_w if ssaa_sz == work_sz else valid_ssaa
    timings_ms["fusion_poisson_ms"] = round((time.perf_counter() - t_fuse) * 1000.0, 2)

    # 6. Downsample 2x SSAA -> target atlas size BEFORE 16px EDT gutter dilation
    t_pack = time.perf_counter()
    if ssaa_sz == albedo_sz * 2:
        albedo_base = _downsample_2x_box(albedo_ssaa_lin)
        ink_base = _downsample_2x_maxpool(ink_ssaa)
        ao_base = _downsample_2x_box(ao_ssaa)
        head_base = _downsample_2x_box(head_ssaa) > 0.5
        valid_base = _downsample_2x_maxpool(valid_ssaa.astype(np.float32)) > 0.25
    else:
        albedo_base = _resize_array(albedo_ssaa_lin, albedo_sz, albedo_sz, linear=True)
        ink_base = _resize_array(ink_ssaa, albedo_sz, albedo_sz, linear=True)
        ao_base = _resize_array(ao_ssaa, albedo_sz, albedo_sz, linear=True)
        head_base = _resize_array(head_ssaa, albedo_sz, albedo_sz, linear=False) > 0.5
        valid_base = _resize_array(valid_ssaa.astype(np.float32), albedo_sz, albedo_sz, linear=False) > 0.25

    # Paint pure sclera into Eye_L/R + fallback facial rects
    sclera_lin = srgb_to_linear(np.array([250.0, 246.0, 236.0]) / 255.0).astype(np.float32)
    teeth_lin = srgb_to_linear(np.array([248.0, 247.0, 242.0]) / 255.0).astype(np.float32)
    tongue_lin = srgb_to_linear(np.array([205.0, 108.0, 114.0]) / 255.0).astype(np.float32)
    brow_lin = srgb_to_linear(np.array([34.0, 32.0, 36.0]) / 255.0).astype(np.float32)

    albedo_base, ink_base, valid_base, is_eye_b, is_teeth_b, is_brows_b, is_tongue_b = _paint_pure_sclera_and_facial_rects(
        albedo_base, ink_base, valid_base, sclera_lin, teeth_lin, tongue_lin, brow_lin
    )

    # 16 px EDT gutter dilation on Albedo and Cavity AO (1 px gutter on InkMask)
    albedo_dilated = _dilate_gutter_edt(albedo_base, valid_base, radius_px=GUTTER_DILATION_PX)
    ao_dilated = _dilate_gutter_edt(ao_base, valid_base, radius_px=GUTTER_DILATION_PX, fill_default=1.0)
    ink_dilated = _dilate_gutter_edt(ink_base, valid_base, radius_px=1, fill_default=0.0)

    # Compute InkTintWeight, RegionFlags, MaterialCtrl with distinct is_brows & is_tongue masks
    ink_tint_b, reg_flags_b, ctrl_base = _derive_material_controls(
        albedo_dilated, head_base, is_eye_b, is_teeth_b, is_brows_b, is_tongue_b, valid_base, ink_dilated
    )
    if route == "route_a_stick_line":
        # Keep stick-figure paper & ink matte (no glossy specular sheen on ball head)
        ctrl_base[:, :, 3] = np.where(is_eye_b, ctrl_base[:, :, 3], 0.50).astype(np.float32)

    # Texture 0: albedoTex (sRGB RGBA, A=255 OPAQUE)
    albedo_srgb_rgb = np.clip(np.round(linear_to_srgb(albedo_dilated) * 255.0), 0, 255).astype(np.uint8)
    albedo_rgba = np.concatenate(
        [albedo_srgb_rgb, np.full((albedo_sz, albedo_sz, 1), 255, dtype=np.uint8)],
        axis=-1,
    )

    # Texture 1: uInkAoTex (linear RGBA: R=inkMask, G=cavityAO, B=inkTintWeight, A=regionFlags)
    ink_ao_f = np.stack([ink_dilated, ao_dilated, ink_tint_b, reg_flags_b], axis=-1)
    if ink_ao_sz != albedo_sz:
        # Preserve thin ink lines with max-pool if downsampling 1024 -> 512/256
        ink_r = _downsample_2x_maxpool(ink_dilated) if ink_ao_sz * 2 == albedo_sz else _resize_array(ink_dilated, ink_ao_sz, ink_ao_sz, linear=True)
        ao_g = _resize_array(ao_dilated, ink_ao_sz, ink_ao_sz, linear=True)
        tint_b = _resize_array(ink_tint_b, ink_ao_sz, ink_ao_sz, linear=False)
        reg_a = _resize_array(reg_flags_b, ink_ao_sz, ink_ao_sz, linear=False)
        ink_ao_f = np.stack([ink_r, ao_g, tint_b, reg_a], axis=-1)
    ink_ao_rgba = np.clip(np.round(ink_ao_f * 255.0), 0, 255).astype(np.uint8)

    # Texture 2: uMaterialCtrlTex (linear RGBA: R=shadowWarmthShift, G=shadowDepth, B=terminatorBias, A=specSssSigned)
    ctrl_resized = ctrl_base if ctrl_sz == albedo_sz else _resize_array(ctrl_base, ctrl_sz, ctrl_sz, linear=True)
    material_ctrl_rgba = np.clip(np.round(ctrl_resized * 255.0), 0, 255).astype(np.uint8)

    albedo_png = _encode_rgba_png(albedo_rgba, allow_jpeg_over_bytes=350_000)
    ink_ao_png = _encode_rgba_png(ink_ao_rgba)
    material_ctrl_png = _encode_rgba_png(material_ctrl_rgba)
    timings_ms["pack_png_ms"] = round((time.perf_counter() - t_pack) * 1000.0, 2)
    timings_ms["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    if style_dna is None and HAS_PIL and Image is not None:
        style_dna = extract_style_dna(Image.fromarray(delight_front.albedo_srgb, mode="RGB"))

    iris_hex = str((style_dna or {}).get("accentColor", "#2A2A2B"))
    limbus_hex = str((style_dna or {}).get("inkColor", "#111116"))
    iris_color_lin = _hex_to_linear_rgb(iris_hex, (0.18, 0.22, 0.30))
    limbus_color_lin = _hex_to_linear_rgb(limbus_hex, (0.04, 0.04, 0.06))

    eye_aspect = 1.0
    eye_depth_ratio = 1.0
    if facial_part_per_face and facial_face_mask is not None:
        f_fac_idx = np.where(np.asarray(facial_face_mask, dtype=bool))[0]
        if len(f_fac_idx) == len(facial_part_per_face):
            eye_face_ids = [f_fac_idx[i] for i, t in enumerate(facial_part_per_face) if str(t).lower() in ("eye_l", "eye_r")]
            if eye_face_ids:
                eye_pts = v_arr[np.unique(tris[eye_face_ids].reshape(-1))]
                e_span = eye_pts.max(axis=0) - eye_pts.min(axis=0)
                rx_e = max(1e-4, float(e_span[0]) * 0.5)
                ry_e = max(1e-4, float(e_span[1]) * 0.5)
                rz_e = max(1e-4, float(e_span[2]) * 0.5)
                eye_aspect = round(float(np.clip(ry_e / rx_e, 0.5, 2.5)), 4)
                eye_depth_ratio = round(float(np.clip(rz_e / ry_e, 0.4, 1.5)), 4)

    # Detect dark vertical slit pupils in front face/eye band when present
    pupil_shape = "round"
    pupil_radius_xy = [0.12, 0.16]
    try:
        fh, fw = delight_front.fg_mask.shape[:2]
        fy0, fy1 = int(0.10 * fh), max(int(0.10 * fh) + 4, int(0.45 * fh))
        fx0, fx1 = int(0.25 * fw), max(int(0.25 * fw) + 4, int(0.75 * fw))
        eye_band_dark = (
            delight_front.fg_mask[fy0:fy1, fx0:fx1]
            & (delight_front.albedo_lab[fy0:fy1, fx0:fx1, 0] < 28.0)
        )
        if int(eye_band_dark.sum()) >= 6:
            eys, exs = np.where(eye_band_dark)
            eh = float(eys.max() - eys.min() + 1)
            ew = float(exs.max() - exs.min() + 1)
            if eh >= 1.8 * max(1.0, ew):
                pupil_shape = "slit"
                pupil_radius_xy = [0.04, 0.22]
    except Exception:
        pass

    material_control_meta = {
        "inkAoTextureIndex": 1,
        "materialCtrlTextureIndex": 2,
        "flipY": False,
        "tier": tier,
        "route": route,
        "uvBackend": uv_result.backend,
        "backViewVeto": veto_telemetry,
        "textureSizes": {
            "albedo": [albedo_sz, albedo_sz],
            "inkAo": [ink_ao_sz, ink_ao_sz],
            "materialCtrl": [ctrl_sz, ctrl_sz],
        },
        **uv_result.uv_rects,
        "irisSpec": {
            "irisRadiusXY": [0.28, 0.34],
            "pupilRadiusXY": pupil_radius_xy,
            "pupilScaleRange": [-0.4, 0.4],
            "irisColor": iris_color_lin,
            "limbusColor": limbus_color_lin,
            "eyeAspectRatio": eye_aspect,
            "eyeDepthRatio": eye_depth_ratio,
            "aspectRatio": eye_aspect,
            "pupilShape": pupil_shape,
            "irisColorHex": iris_hex,
            "limbusColorHex": limbus_hex,
        },
    }

    return AlbedoProjectionResult(
        albedo_rgba=albedo_rgba,
        ink_ao_rgba=ink_ao_rgba,
        material_ctrl_rgba=material_ctrl_rgba,
        albedo_png=albedo_png,
        ink_ao_png=ink_ao_png,
        material_ctrl_png=material_ctrl_png,
        uv_result=uv_result,
        material_control_meta=material_control_meta,
        timings_ms=timings_ms,
    )


def project_route_a_albedo(
    vertices: Any,
    faces: Any,
    front_image: Any,
    normals: Any = None,
    head_mask: Any = None,
    style_dna: dict[str, Any] | None = None,
    facial_face_mask: Any = None,
    facial_part_per_face: list[str] | None = None,
    texcoord_0: Any = None,
    uv_result: DisjointUvResult | None = None,
) -> AlbedoProjectionResult:
    """Fast < 0.30 s CPU Route A 256x256 canonical 3-texture generator preserving [0.75, 1.00] facial UVs."""
    return project_albedo_and_control_maps(
        vertices=vertices,
        faces=faces,
        front_image=front_image,
        normals=normals,
        head_mask=head_mask,
        facial_face_mask=facial_face_mask,
        facial_part_per_face=facial_part_per_face,
        style_dna=style_dna,
        tier="route_a",
        route="route_a_stick_line",
        uv_result=uv_result,
        texcoord_0=texcoord_0,
    )

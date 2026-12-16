"""
KÂĞIT Route A — Procedural 2D-Native Tubular/Ellipsoid SDF & CPU Facial Surgery.

Implements (MASTER_BLUEPRINT §3 & BLUEPRINT_99 §4.3/§4.5):
  1. Medial-axis graph cleaning:
     - Exact Euclidean Distance Transform (pure-NumPy Felzenszwalb-Huttenlocher fallback)
     - Zhang-Suen thinning + Stentiford/Holt 4-connected L-corner cleanup (A(P1) == 1)
     - Stroke-bounded junction clustering (> 30 deg outward branch divergence never merged)
     - Blum boundary-reconstruction-residual spur pruning
     - Ramer-Douglas-Peucker simplification + hinge pinning (> 22 deg or midpoint t=0.5)
  2. Semantic labeling & topology disambiguation:
     - Primary-component gate + disconnected accessory_halo protection
     - Circularity + facial-cue + proximal-above-neck head lock (hat vs head)
     - Axial-spine-anchored cycle cuts (arm-on-hip, arm-on-head, holding-hands, hat_brim)
     - Global 3-matching energy E(M) + kissing-elbow >< vs X guard
     - Physical radius floor r_min_limb = 14.0 mm (0.014 m)
  3. Analytical 100%-quad watertight 3D construction:
     - Cube-sphere superquadric head + 3x3 quad end-cap capsule torso
     - Bishop parallel-transport limb tubes with R_c = 1.15 r circular arc fillet
       (or socketed 3x3-capped split at quad-sphere socket when L_avail < d_trim)
     - C^2 quintic Hermite cross-layering (DeltaZ_sep / 2 * h(u))
  4. Pure-NumPy CPU procedural Orbicularis eye-sockets, 3D eyeballs, floating brows,
     shallow mouth pocket (Route A Hero when head_z >= 40 mm), 5x2 (640x256,
     flipY=false) facial atlas (Row 0 eyes w/ col 4 wink, Row 1 mouth visemes),
     and _IS_HEAD_FRONT / _INK_WEIGHT attributes.

Pure Python + NumPy implementation with safe optional-dependency import guards.
"""

from __future__ import annotations

from collections import deque
import math
import struct
from typing import Any, Sequence
import zlib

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

    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False

try:
    from .headless_blender_remesh import (
        BUCCAL_POCKET_DEPTH_MM,
        BUCCAL_POCKET_MAX_DEPTH_MM,
        BUCCAL_POCKET_MIN_DEPTH_MM,
        HEAD_DEPTH_BUCCAL_GATE_MM,
        MIN_CLEFT_SEPARATION_MM,
        validate_geometry,
        validate_zero_template_flag,
    )
except ImportError:
    from pipeline.headless_blender_remesh import (
        BUCCAL_POCKET_DEPTH_MM,
        BUCCAL_POCKET_MAX_DEPTH_MM,
        BUCCAL_POCKET_MIN_DEPTH_MM,
        HEAD_DEPTH_BUCCAL_GATE_MM,
        MIN_CLEFT_SEPARATION_MM,
        validate_geometry,
        validate_zero_template_flag,
    )

# ============================================================================
# Route A Physical & Facial Atlas Constants
# ============================================================================

R_MIN_LIMB_M: float = 0.014  # 14.0 mm floor
R_MAX_LIMB_M: float = 0.055
R_MIN_TORSO_M: float = 0.024
R_MAX_TORSO_M: float = 0.180
R_MIN_HEAD_M: float = 0.085
R_MAX_HEAD_M: float = 0.240
HINGE_ANGLE_DEG: float = 22.0
JUNCTION_DIVERGENCE_MAX_DEG: float = 30.0
FILLET_RADIUS_FACTOR: float = 1.15
ROUTE_A_HERO_MAX_BYTES: int = 450 * 1024
ROUTE_A_DRAFT_MAX_BYTES: int = 250 * 1024
FACE_ATLAS_COLS: int = 5
FACE_ATLAS_ROWS: int = 2
FACE_ATLAS_TILE_PX: int = 128


def _normalize_tier(tier: str) -> str:
    if tier in ("hero_3d", "hero"):
        return "hero_3d"
    if tier in ("fast_draft", "draft"):
        return "fast_draft"
    raise ValueError(f"Unsupported synthesis tier: {tier!r}. Expected 'fast_draft' or 'hero_3d'.")


# ============================================================================
# 1. Pure-NumPy PNG Encoder & Exact Euclidean Distance Transform
# ============================================================================

def encode_rgba_png(rgba: np.ndarray) -> bytes:
    """
    Pure-Python + NumPy + zlib RGBA PNG encoder (zero PIL dependency).
    """
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4) RGBA uint8 array, got {arr.shape}")
    h, w, _ = arr.shape
    raw_rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))
    compressed = zlib.compress(raw_rows, level=6)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", compressed) + _chunk(b"IEND", b"")


def _edt_1d_squared(f: np.ndarray) -> np.ndarray:
    """1D squared Euclidean distance transform (Felzenszwalb-Huttenlocher) along axis -1."""
    n = f.shape[-1]
    if n == 0:
        return f.copy()
    batch_shape = f.shape[:-1]
    f2d = f.reshape(-1, n).astype(np.float64)
    out = np.empty_like(f2d)
    inf = 1e20

    for row_idx in range(f2d.shape[0]):
        row = f2d[row_idx]
        v = np.zeros(n, dtype=np.int32)
        z = np.zeros(n + 1, dtype=np.float64)
        k = 0
        v[0] = 0
        z[0] = -inf
        z[1] = inf
        for q in range(1, n):
            fq = row[q]
            while True:
                r = v[k]
                s = ((fq + q * q) - (row[r] + r * r)) / (2.0 * (q - r))
                if s <= z[k]:
                    k -= 1
                    if k < 0:
                        k = 0
                        v[0] = q
                        z[0] = -inf
                        z[1] = inf
                        break
                else:
                    k += 1
                    v[k] = q
                    z[k] = s
                    z[k + 1] = inf
                    break
        k = 0
        for q in range(n):
            while z[k + 1] < q:
                k += 1
            r = v[k]
            d = q - r
            out[row_idx, q] = d * d + row[r]

    return out.reshape(batch_shape + (n,))


def compute_exact_edt(fg_mask: np.ndarray) -> np.ndarray:
    """
    Computes exact 2D Euclidean Distance Transform for foreground mask `fg_mask`.
    Uses scipy.ndimage.distance_transform_edt when available, else pure-NumPy
    Felzenszwalb-Huttenlocher 2-pass EDT.
    """
    fg = np.asarray(fg_mask, dtype=bool)
    if fg.ndim != 2 or fg.size == 0:
        return np.zeros_like(fg, dtype=np.float64)
    if HAS_SCIPY and scipy is not None and hasattr(scipy, "ndimage"):
        return np.asarray(scipy.ndimage.distance_transform_edt(fg), dtype=np.float64)

    inf = 1e12
    g = np.where(fg, inf, 0.0)
    # Pass 1: columns (axis 0)
    g1 = _edt_1d_squared(g.T).T
    # Pass 2: rows (axis 1)
    g2 = _edt_1d_squared(g1)
    return np.sqrt(np.maximum(0.0, g2))


def fill_enclosed_holes(fg_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes exterior background B_ext via border-seeded 4-connected floodfill on ~fg_mask,
    returning (omega_fill = ~B_ext, holes = omega_fill & ~fg_mask, b_ext).
    """
    fg = np.asarray(fg_mask, dtype=bool)
    h, w = fg.shape
    bg = ~fg
    b_ext = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    for x in range(w):
        if bg[0, x] and not b_ext[0, x]:
            b_ext[0, x] = True
            q.append((0, x))
        if bg[h - 1, x] and not b_ext[h - 1, x]:
            b_ext[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(1, h - 1):
        if bg[y, 0] and not b_ext[y, 0]:
            b_ext[y, 0] = True
            q.append((y, 0))
        if bg[y, w - 1] and not b_ext[y, w - 1]:
            b_ext[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        if cy > 0 and bg[cy - 1, cx] and not b_ext[cy - 1, cx]:
            b_ext[cy - 1, cx] = True
            q.append((cy - 1, cx))
        if cy + 1 < h and bg[cy + 1, cx] and not b_ext[cy + 1, cx]:
            b_ext[cy + 1, cx] = True
            q.append((cy + 1, cx))
        if cx > 0 and bg[cy, cx - 1] and not b_ext[cy, cx - 1]:
            b_ext[cy, cx - 1] = True
            q.append((cy, cx - 1))
        if cx + 1 < w and bg[cy, cx + 1] and not b_ext[cy, cx + 1]:
            b_ext[cy, cx + 1] = True
            q.append((cy, cx + 1))

    omega_fill = ~b_ext
    holes = omega_fill & (~fg)
    return omega_fill, holes, b_ext


def _connected_components_8(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Pure-NumPy 8-connected components labeling."""
    fg = np.asarray(mask, dtype=bool)
    h, w = fg.shape
    labels = np.zeros((h, w), dtype=np.int32)
    cur = 0
    for y in range(h):
        for x in range(w):
            if fg[y, x] and labels[y, x] == 0:
                cur += 1
                labels[y, x] = cur
                q: deque[tuple[int, int]] = deque([(y, x)])
                while q:
                    cy, cx = q.popleft()
                    for dy in (-1, 0, 1):
                        ny = cy + dy
                        if ny < 0 or ny >= h:
                            continue
                        for dx in (-1, 0, 1):
                            if dy == 0 and dx == 0:
                                continue
                            nx = cx + dx
                            if 0 <= nx < w and fg[ny, nx] and labels[ny, nx] == 0:
                                labels[ny, nx] = cur
                                q.append((ny, nx))
    return labels, cur


# ============================================================================
# 2. Medial-Axis Graph Cleaning (Zhang-Suen + Stentiford/Holt + Blum + RDP)
# ============================================================================

def _transitions_8(pad: np.ndarray) -> np.ndarray:
    p2 = pad[:-2, 1:-1]
    p3 = pad[:-2, 2:]
    p4 = pad[1:-1, 2:]
    p5 = pad[2:, 2:]
    p6 = pad[2:, 1:-1]
    p7 = pad[2:, :-2]
    p8 = pad[1:-1, :-2]
    p9 = pad[:-2, :-2]
    ring = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
    a = np.zeros(p2.shape, dtype=np.int32)
    for i in range(8):
        a += ((~ring[i]) & ring[i + 1]).astype(np.int32)
    return a


def stentiford_holt_l_corner_cleanup(skel: np.ndarray) -> np.ndarray:
    """
    One vectorized 4-connected Stentiford/Holt L-corner pass deleting P1 iff
    one of the four orthogonal corner patterns holds AND A(P1) == 1, preventing
    false degree-3 pixels on 45 deg strokes.
    """
    out = np.asarray(skel, dtype=bool).copy()
    if out.shape[0] < 3 or out.shape[1] < 3:
        return out
    pad = np.pad(out, 1, mode="constant", constant_values=False)
    p1 = pad[1:-1, 1:-1]
    n = pad[:-2, 1:-1]
    ne = pad[:-2, 2:]
    e = pad[1:-1, 2:]
    se = pad[2:, 2:]
    s = pad[2:, 1:-1]
    sw = pad[2:, :-2]
    w = pad[1:-1, :-2]
    nw = pad[:-2, :-2]

    a = _transitions_8(pad)
    c1 = n & e & (~s) & (~w) & (~sw)
    c2 = e & s & (~w) & (~n) & (~nw)
    c3 = s & w & (~n) & (~e) & (~ne)
    c4 = w & n & (~e) & (~s) & (~se)
    remove = p1 & (a == 1) & (c1 | c2 | c3 | c4)
    out[remove] = False
    return out


def zhang_suen_thin_and_clean(mask: np.ndarray, max_iters: int | None = None) -> np.ndarray:
    """
    Vectorized Zhang-Suen medial axis thinning followed by Stentiford/Holt L-corner cleanup.
    """
    img = np.asarray(mask, dtype=bool).copy()
    if not np.any(img):
        return img
    if max_iters is None:
        edt = compute_exact_edt(img)
        max_iters = max(128, int(math.ceil(float(edt.max()))) + 32)

    for _ in range(max_iters):
        changed = False
        for step in (0, 1):
            pad = np.pad(img, 1, mode="constant", constant_values=False)
            p1 = pad[1:-1, 1:-1]
            p2 = pad[:-2, 1:-1]
            p3 = pad[:-2, 2:]
            p4 = pad[1:-1, 2:]
            p5 = pad[2:, 2:]
            p6 = pad[2:, 1:-1]
            p7 = pad[2:, :-2]
            p8 = pad[1:-1, :-2]
            p9 = pad[:-2, :-2]

            b = (
                p2.astype(np.int32)
                + p3.astype(np.int32)
                + p4.astype(np.int32)
                + p5.astype(np.int32)
                + p6.astype(np.int32)
                + p7.astype(np.int32)
                + p8.astype(np.int32)
                + p9.astype(np.int32)
            )
            a = _transitions_8(pad)
            if step == 0:
                m1 = ~(p2 & p4 & p6)
                m2 = ~(p4 & p6 & p8)
            else:
                m1 = ~(p2 & p4 & p8)
                m2 = ~(p2 & p6 & p8)
            cond = p1 & (b >= 2) & (b <= 6) & (a == 1) & m1 & m2
            if np.any(cond):
                img[cond] = False
                changed = True
        if not changed:
            break

    return stentiford_holt_l_corner_cleanup(img)


def _trace_outward_directions(skel: np.ndarray, start_yx: tuple[int, int], max_steps: int = 12) -> list[np.ndarray]:
    """Traces 8-connected neighbor directions outward from a skeleton pixel."""
    h, w = skel.shape
    sy, sx = start_yx
    dirs: list[np.ndarray] = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = sy + dy, sx + dx
            if not (0 <= ny < h and 0 <= nx < w and skel[ny, nx]):
                continue
            # Walk up to max_steps away from start_yx along non-junction pixels
            cy, cx = ny, nx
            py, px = sy, sx
            for _ in range(max_steps):
                nbrs = []
                for ddy in (-1, 0, 1):
                    for ddx in (-1, 0, 1):
                        if ddy == 0 and ddx == 0:
                            continue
                        yy, xx = cy + ddy, cx + ddx
                        if 0 <= yy < h and 0 <= xx < w and skel[yy, xx] and not (yy == py and xx == px):
                            nbrs.append((yy, xx))
                if len(nbrs) != 1:
                    break
                py, px = cy, cx
                cy, cx = nbrs[0]
            vec = np.array([float(cx - sx), float(cy - sy)], dtype=np.float64)
            nrm = float(np.linalg.norm(vec))
            if nrm > 1e-8:
                dirs.append(vec / nrm)
    return dirs


def _branches_diverge_gt_deg(
    dirs_a: list[np.ndarray],
    dirs_b: list[np.ndarray],
    max_deg: float = JUNCTION_DIVERGENCE_MAX_DEG,
) -> bool:
    """
    Returns True if outward leaf branches between two junctions diverge by > max_deg,
    forbidding cluster merging across distinct anatomical hubs.
    """
    if not dirs_a or not dirs_b:
        return False
    cos_thresh = math.cos(math.radians(max_deg))
    # Compare dominant outward directions not pointing directly toward the partner
    for da in dirs_a:
        best_cos = max(float(np.dot(da, db)) for db in dirs_b)
        if best_cos < cos_thresh:
            return True
    return False


def cluster_medial_junctions(
    skel: np.ndarray,
    r_px: np.ndarray,
    r_stroke: float,
    char_h_px: float,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """
    Stroke-bounded junction clustering:
      eps_J(p) = clamp(1.35 * min(r_px(p), 2.0 * r_stroke), 3.0, 0.035 * H_char_px)
    Never merges two junction pixels whose outward leaf branches diverge by > 30 deg.
    Collapses clusters using w_p = r_px(p)^2 weighted centroids.
    """
    pad = np.pad(skel, 1, mode="constant", constant_values=False)
    deg = (
        pad[:-2, 1:-1].astype(np.int32)
        + pad[:-2, 2:].astype(np.int32)
        + pad[1:-1, 2:].astype(np.int32)
        + pad[2:, 2:].astype(np.int32)
        + pad[2:, 1:-1].astype(np.int32)
        + pad[2:, :-2].astype(np.int32)
        + pad[1:-1, :-2].astype(np.int32)
        + pad[:-2, :-2].astype(np.int32)
    )
    junc_mask = skel & (deg >= 3)
    ys, xs = np.where(junc_mask)
    n_j = int(ys.size)
    if n_j == 0:
        return [], deg

    pts = [(int(ys[i]), int(xs[i])) for i in range(n_j)]
    dirs_list = [_trace_outward_directions(skel, pt) for pt in pts]
    eps_list = [
        max(3.0, min(0.035 * max(1.0, char_h_px), 1.35 * min(float(r_px[y, x]), 2.0 * max(0.5, r_stroke))))
        for y, x in pts
    ]

    parent = list(range(n_j))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n_j):
        yi, xi = pts[i]
        for j in range(i + 1, n_j):
            yj, xj = pts[j]
            dist = math.hypot(yi - yj, xi - xj)
            if dist <= max(eps_list[i], eps_list[j]):
                if not _branches_diverge_gt_deg(dirs_list[i], dirs_list[j], JUNCTION_DIVERGENCE_MAX_DEG):
                    union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n_j):
        groups.setdefault(find(i), []).append(i)

    clusters: list[dict[str, Any]] = []
    for members in groups.values():
        weights = np.array([max(0.25, float(r_px[pts[m][0], pts[m][1]]) ** 2) for m in members], dtype=np.float64)
        coords = np.array([[float(pts[m][1]), float(pts[m][0])] for m in members], dtype=np.float64)
        w_sum = float(np.sum(weights))
        centroid_xy = (coords * weights[:, None]).sum(axis=0) / max(1e-8, w_sum)
        r_j = max(float(r_px[pts[m][0], pts[m][1]]) for m in members)
        clusters.append({
            "xy": centroid_xy,
            "r_px": r_j,
            "pixels": [pts[m] for m in members],
        })
    return clusters, deg


def _reconstruct_disks_mask(
    shape_hw: tuple[int, int],
    pixels_and_radii: Sequence[tuple[int, int, float]],
) -> np.ndarray:
    h, w = shape_hw
    recon = np.zeros((h, w), dtype=bool)
    if not pixels_and_radii:
        return recon
    yy, xx = np.mgrid[0:h, 0:w]
    for py, px, rad in pixels_and_radii:
        r_int = max(1, int(math.ceil(rad)))
        y0, y1 = max(0, py - r_int), min(h, py + r_int + 1)
        x0, x1 = max(0, px - r_int), min(w, px + r_int + 1)
        recon[y0:y1, x0:x1] |= ((yy[y0:y1, x0:x1] - py) ** 2 + (xx[y0:y1, x0:x1] - px) ** 2) <= (rad * rad)
    return recon


def prune_blum_residual_spurs(
    branches: list[dict[str, Any]],
    r_px: np.ndarray,
    r_stroke: float,
    shape_hw: tuple[int, int],
) -> list[dict[str, Any]]:
    """
    Blum boundary-reconstruction-residual spur pruning:
      Prunes leaf edge e iff:
        L_ext(e) < max(4.0, 0.35 * r_stroke)
        OR (max_{p in e} dist(dB(p, r_px(p)), Omega_{recon \ e}) <= max(2.5, 0.22 * r_J)
            AND r_tip_leaf / r_J <= 1.15)
    """
    if not branches:
        return []

    kept: list[dict[str, Any]] = []
    # Pre-collect all non-leaf / branch samples for reconstruction checks
    for idx, br in enumerate(branches):
        if not br.get("is_leaf", False):
            kept.append(br)
            continue

        pts_yx = br["points_yx"]
        if len(pts_yx) < 2:
            continue

        j_yx = pts_yx[0]
        r_j = max(0.5, float(br.get("r_j", r_px[j_yx[0], j_yx[1]])))
        # Arc length strictly outside inscribed disk B(u_junc, r_J)
        l_ext = 0.0
        for k in range(1, len(pts_yx)):
            y0, x0 = pts_yx[k - 1]
            y1, x1 = pts_yx[k]
            d_j = math.hypot(y1 - j_yx[0], x1 - j_yx[1])
            if d_j > r_j:
                l_ext += math.hypot(y1 - y0, x1 - x0)

        if l_ext < max(4.0, 0.35 * max(0.5, r_stroke)):
            continue

        r_tip = float(r_px[pts_yx[-1][0], pts_yx[-1][1]])
        if r_tip / max(r_j, 1e-6) > 1.15:
            kept.append(br)
            continue

        # Reconstruct union of disks excluding this leaf e
        other_samples: list[tuple[int, int, float]] = []
        for o_idx, obr in enumerate(branches):
            if o_idx == idx:
                continue
            step = max(1, len(obr["points_yx"]) // 16)
            for py, px in obr["points_yx"][::step]:
                other_samples.append((py, px, max(0.5, float(r_px[py, px]))))

        if not other_samples:
            kept.append(br)
            continue

        recon_other = _reconstruct_disks_mask(shape_hw, other_samples)
        dist_outside = compute_exact_edt(~recon_other)

        max_residual = 0.0
        angles = (0.0, 0.7854, 1.5708, 2.3562, 3.1416, 3.9270, 4.7124, 5.4978)
        h, w = shape_hw
        step_e = max(1, len(pts_yx) // 12)
        for py, px in pts_yx[::step_e]:
            rp = max(0.5, float(r_px[py, px]))
            for ang in angles:
                sy = int(round(py + rp * math.sin(ang)))
                sx = int(round(px + rp * math.cos(ang)))
                if 0 <= sy < h and 0 <= sx < w:
                    max_residual = max(max_residual, float(dist_outside[sy, sx]))

        if max_residual <= max(2.5, 0.22 * r_j):
            continue
        kept.append(br)

    return kept


def rdp_simplify_with_hinges(
    polyline_xy: np.ndarray,
    r_med: float,
    char_h_px: float,
    hinge_angle_deg: float = HINGE_ANGLE_DEG,
) -> tuple[np.ndarray, list[int]]:
    """
    Ramer-Douglas-Peucker simplification with eps_RDP = clamp(0.25*r_med, 1.5, 0.005*H_char)
    and hinge pinning for turning angle > 22 deg (or midpoint t=0.5 on straight limbs).
    """
    pts = np.asarray(polyline_xy, dtype=np.float64)
    if pts.shape[0] <= 2:
        if pts.shape[0] == 2:
            mid = 0.5 * (pts[0] + pts[1])
            return np.vstack([pts[0], mid, pts[1]]), [1]
        return pts.copy(), []

    eps_rdp = max(1.5, min(0.005 * max(1.0, char_h_px), 0.25 * max(1.0, r_med)))

    def _rdp_indices(arr: np.ndarray, start: int, end: int) -> list[int]:
        if end <= start + 1:
            return [start, end]
        p0, p1 = arr[start], arr[end]
        seg = p1 - p0
        seg_len = float(np.linalg.norm(seg))
        max_d = -1.0
        max_i = -1
        for k in range(start + 1, end):
            if seg_len < 1e-8:
                d = float(np.linalg.norm(arr[k] - p0))
            else:
                d = abs(float(seg[0] * (p0[1] - arr[k][1]) - seg[1] * (p0[0] - arr[k][0]))) / seg_len
            if d > max_d:
                max_d = d
                max_i = k
        if max_d > eps_rdp and max_i > start:
            left = _rdp_indices(arr, start, max_i)
            right = _rdp_indices(arr, max_i, end)
            return left[:-1] + right
        return [start, end]

    keep_idx = _rdp_indices(pts, 0, pts.shape[0] - 1)
    simp = pts[keep_idx]

    if simp.shape[0] == 2:
        mid = 0.5 * (simp[0] + simp[1])
        return np.vstack([simp[0], mid, simp[1]]), [1]

    hinges: list[int] = []
    for k in range(1, simp.shape[0] - 1):
        v1 = simp[k] - simp[k - 1]
        v2 = simp[k + 1] - simp[k]
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 > 1e-8 and n2 > 1e-8:
            cos_a = max(-1.0, min(1.0, float(np.dot(v1, v2)) / (n1 * n2)))
            ang_deg = math.degrees(math.acos(cos_a))
            if ang_deg > hinge_angle_deg:
                hinges.append(k)
    if not hinges and simp.shape[0] >= 3:
        hinges.append(simp.shape[0] // 2)
    return simp, hinges


# ============================================================================
# 3. Semantic Labeling, Hat Lock, Cycle Cuts & >< vs X Matching
# ============================================================================

def score_head_candidate(
    area_px: float,
    perimeter_px: float,
    r_eff_px: float,
    r_stroke_px: float,
    has_facial_cue: bool,
    y_center_px: float,
    y_min_px: float,
    char_h_px: float,
    area_fill_total_px: float,
) -> float:
    """
    S_head(c) = 0.35*min(3.0, r_eff/r_stroke) + 0.20*C(c) + 0.20*F_face(c)
              + 0.15*min(1.0, A(c)/(0.15*A_fill)) + 0.10*(1 - (y_c - y_min)/H_char)
    """
    circ = min(1.0, (4.0 * math.pi * area_px) / max(1.0, perimeter_px * perimeter_px))
    f_face = 1.0 if has_facial_cue else 0.0
    s_rad = min(3.0, r_eff_px / max(0.5, r_stroke_px))
    s_area = min(1.0, area_px / max(1.0, 0.15 * max(1.0, area_fill_total_px)))
    s_top = max(0.0, 1.0 - (y_center_px - y_min_px) / max(1.0, char_h_px))
    return 0.35 * s_rad + 0.20 * circ + 0.20 * f_face + 0.15 * s_area + 0.10 * s_top


def match_4way_junction(
    branch_tangents: Sequence[Sequence[float]],
    branch_radii: Sequence[float],
    same_side_root_flags: Sequence[bool],
    neck_width: float,
) -> dict[str, Any]:
    """
    Global 3-matching energy E(M) + kissing-elbow >< vs X guard (MASTER_BLUEPRINT §3.2):
      E(M) = sum_{(i,j) in M} [ (1 + T_i . T_j) + 0.8 * |r_i - r_j| / (r_i + r_j)
                                + 2.5 * 1[same_side_root(i,j) and chi_kiss(M)] ]
    Requires BOTH pairs in M* to satisfy T_i . T_j < -0.55 for an X-split;
    otherwise separates tangent-kissing bent elbows in Z by +/- (0.5*(r1+r2) + 1.5 mm).
    """
    if len(branch_tangents) != 4 or len(branch_radii) != 4:
        raise ValueError("match_4way_junction requires exactly 4 branches")

    t_vecs = []
    for t in branch_tangents:
        v = np.asarray(t, dtype=np.float64)
        n = float(np.linalg.norm(v))
        t_vecs.append(v / max(n, 1e-8))
    radii = [max(1e-4, float(r)) for r in branch_radii]

    pairings = (
        ((0, 1), (2, 3)),
        ((0, 2), (1, 3)),
        ((0, 3), (1, 2)),
    )
    best_e = float("inf")
    best_m = pairings[0]

    for m in pairings:
        energy = 0.0
        for i, j in m:
            dot = float(np.dot(t_vecs[i], t_vecs[j]))
            r_term = 0.8 * abs(radii[i] - radii[j]) / max(1e-6, radii[i] + radii[j])
            same_side = bool(same_side_root_flags[i] and same_side_root_flags[j])
            chi_kiss = same_side and (neck_width < 1.35 * (radii[i] + radii[j]))
            kiss_pen = 2.5 if chi_kiss else 0.0
            energy += (1.0 + dot) + r_term + kiss_pen
        if energy < best_e:
            best_e = energy
            best_m = m

    (a0, a1), (b0, b1) = best_m
    is_x_split = (float(np.dot(t_vecs[a0], t_vecs[a1])) < -0.55) and (float(np.dot(t_vecs[b0], t_vecs[b1])) < -0.55)
    z_sep_m = 0.5 * (radii[a0] + radii[a1]) + 0.0015
    return {
        "best_pairing": best_m,
        "energy": float(best_e),
        "is_x_split": bool(is_x_split),
        "mode": "X_crossing" if is_x_split else "kissing_elbow_z_split",
        "z_offsets_m": [0.0, 0.0] if is_x_split else [+z_sep_m, -z_sep_m],
    }


def apply_c2_quintic_cross_layering(
    s: float,
    s_cross: float,
    r1: float,
    r2: float,
    limb_len: float,
    sign: float = 1.0,
) -> float:
    """
    C^2 quintic Hermite cross-layering (S2-P0-5):
      w_c = min(2.8*(r1+r2), 0.85*s_cross, 0.85*(limb_len - s_cross))
      u   = min(1.0, |s - s_cross| / w_c)
      h(u) = 1 - 10 u^3 + 15 u^4 - 6 u^5
      DeltaZ = sign * (DeltaZ_sep / 2) * h(u), DeltaZ_sep = 1.15*(r1+r2) + 0.003
    """
    w_c = min(2.8 * (r1 + r2), 0.85 * max(1e-4, s_cross), 0.85 * max(1e-4, limb_len - s_cross))
    if w_c <= 1e-6:
        return 0.0
    u = min(1.0, abs(float(s) - float(s_cross)) / w_c)
    h_u = 1.0 - 10.0 * (u ** 3) + 15.0 * (u ** 4) - 6.0 * (u ** 5)
    delta_z_sep = 1.15 * (r1 + r2) + 0.003
    return float(sign) * 0.5 * delta_z_sep * h_u


def extract_route_a_medial_graph(
    fg_mask: np.ndarray,
    rgba: np.ndarray | None = None,
    segmentation_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Full Route A medial-axis analysis:
      - Primary-component gate + halo protection
      - Proximal-above-neck head lock (hat vs head)
      - Axial-spine cycle cuts (arm-on-hip, arm-on-head, holding-hands, hat_brim)
      - Physical radius clamping (r_min_limb = 14.0 mm)
    """
    fg = np.asarray(fg_mask, dtype=bool)
    h_img, w_img = fg.shape
    if not np.any(fg):
        return {
            "hasGeometry": False,
            "headCenter": [0.0, 1.44, 0.0],
            "headRadii": [0.135, 0.145, 0.125],
            "hasHat": False,
            "hasHalo": False,
            "cycleCuts": [],
        }

    # Downsample large masks via block-OR pooling when scipy is unavailable so pure-NumPy
    # BFS/EDT/Zhang-Suen stays well under 1s while preserving 1px thin strokes.
    max_work_dim = 256 if not HAS_SCIPY else 512
    if max(h_img, w_img) > max_work_dim:
        ds = max(2, int(math.ceil(max(h_img, w_img) / float(max_work_dim))))
        nh = (h_img + ds - 1) // ds
        nw = (w_img + ds - 1) // ds
        pad_h = nh * ds - h_img
        pad_w = nw * ds - w_img
        fg_pad = np.pad(fg, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
        fg = fg_pad.reshape(nh, ds, nw, ds).any(axis=(1, 3))
        if rgba is not None and isinstance(rgba, np.ndarray) and rgba.ndim == 3 and rgba.shape[:2] == (h_img, w_img):
            rgba = rgba[::ds, ::ds]
        h_img, w_img = fg.shape

    # 1. Primary-component gate + halo protection
    cc_labels, cc_count = _connected_components_8(fg)
    ys_all, xs_all = np.where(fg)
    y_min_all, y_max_all = int(ys_all.min()), int(ys_all.max())
    char_h_px = max(16.0, float(y_max_all - y_min_all + 1))

    areas = [int(np.count_nonzero(cc_labels == cid)) for cid in range(1, cc_count + 1)]
    primary_cid = 1 + int(np.argmax(areas)) if areas else 1
    primary_mask = cc_labels == primary_cid

    # Detect disconnected upper halo loop vs detached head
    has_halo = False
    halo_info: dict[str, Any] | None = None
    for cid in range(1, cc_count + 1):
        if cid == primary_cid:
            continue
        cmask = cc_labels == cid
        cys, cxs = np.where(cmask)
        if cys.size < 8:
            continue
        _, choles, _ = fill_enclosed_holes(cmask)
        y_frac = (float(cys.mean()) - y_min_all) / char_h_px
        if y_frac < 0.22 and np.any(choles):
            has_halo = True
            halo_info = {
                "cxNorm": float(cxs.mean() - 0.5 * w_img) / char_h_px,
                "cyNorm": 1.0 - (float(cys.mean()) - y_min_all) / char_h_px,
                "rxNorm": 0.5 * float(cxs.max() - cxs.min() + 1) / char_h_px,
            }
        elif y_frac < 0.25 and (float(y_min_all) - float(cys.max())) <= 0.15 * char_h_px:
            primary_mask |= cmask

    # 2. Exact EDT, hole-fill, Zhang-Suen + Stentiford/Holt cleanup
    omega_fill, holes, _ = fill_enclosed_holes(primary_mask)
    edt = compute_exact_edt(omega_fill)
    r_px = np.maximum(0.5, edt - 0.5)
    skel = zhang_suen_thin_and_clean(omega_fill)

    fg_r = r_px[primary_mask & (r_px > 0.5)]
    r_stroke = float(np.percentile(fg_r, 25)) if fg_r.size > 0 else 1.5
    clusters, _ = cluster_medial_junctions(skel, r_px, r_stroke=r_stroke, char_h_px=char_h_px)

    # 3. Head scoring + proximal-above-neck lock (hat vs head)
    ys_p, xs_p = np.where(omega_fill)
    y0_p, y1_p = int(ys_p.min()), int(ys_p.max())
    h_p = max(16.0, float(y1_p - y0_p + 1))
    gamma_m_per_px = 1.65 / h_p
    a_fill_total = float(np.count_nonzero(omega_fill))

    # Measure horizontal widths along vertical bands to find neck pinch and cranial basin
    row_widths = np.zeros(h_img, dtype=np.float64)
    for r_y in range(y0_p, y1_p + 1):
        cols = np.where(omega_fill[r_y])[0]
        if cols.size > 0:
            row_widths[r_y] = float(cols[-1] - cols[0] + 1)

    neck_lo = int(y0_p + 0.16 * h_p)
    neck_hi = int(min(y1_p, y0_p + 0.42 * h_p))
    neck_slice = row_widths[neck_lo : max(neck_lo + 1, neck_hi + 1)]
    valid_neck = np.where(neck_slice > 0)[0]
    if valid_neck.size > 0:
        neck_y = neck_lo + int(valid_neck[int(np.argmin(neck_slice[valid_neck]))])
    else:
        neck_y = int(y0_p + 0.24 * h_p)

    # Evaluate upper dome region above neck (y0_p .. neck_y)
    head_band_mask = omega_fill.copy()
    head_band_mask[neck_y + 1 :, :] = False
    head_area = float(np.count_nonzero(head_band_mask))
    has_hat = False
    head_y_top = y0_p
    head_y_bot = neck_y

    if head_area > 16:
        # Check for tall hat / stacked basin above proximal dome (H1/H3 proxy)
        band_w = row_widths[y0_p : neck_y + 1]
        if band_w.size >= 8:
            mid_idx = max(1, (len(band_w) * 2) // 3)
            r_mid = float(np.median(band_w[mid_idx:]))
            # Walk upward from neck along dome
            dome_rows = np.where(band_w >= max(4.0, 0.55 * r_mid))[0]
            if dome_rows.size >= 4:
                first_top = int(dome_rows[0])
                # Check if tall narrow crown/hat extends well above first dome
                if first_top > 0.14 * len(band_w) and float(np.max(band_w[:first_top])) < 0.72 * r_mid:
                    has_hat = True
                    head_y_top = y0_p + first_top

    head_sub = omega_fill[head_y_top : max(head_y_top + 1, head_y_bot + 1), :]
    hys, hxs = np.where(head_sub)
    if hys.size >= 4:
        hy_c = head_y_top + float(hys.mean())
        hx_c = float(hxs.mean())
        rx_px = 0.5 * float(hxs.max() - hxs.min() + 1)
        ry_px = 0.5 * float(head_y_bot - head_y_top + 1)
    else:
        hy_c = y0_p + 0.12 * h_p
        hx_c = 0.5 * w_img
        rx_px = 0.08 * h_p
        ry_px = 0.085 * h_p

    rx_m = max(R_MIN_HEAD_M, min(R_MAX_HEAD_M, rx_px * gamma_m_per_px))
    ry_m = max(R_MIN_HEAD_M, min(R_MAX_HEAD_M, ry_px * gamma_m_per_px))
    eta_z = 0.96 if abs(rx_m - ry_m) / max(rx_m, ry_m, 1e-6) < 0.20 else 0.86
    rz_m = max(0.045, min(R_MAX_HEAD_M, eta_z * math.sqrt(rx_m * ry_m)))

    cx_m = (hx_c - float(xs_p.mean())) * gamma_m_per_px
    cy_m = 1.65 - (hy_c - y0_p) * gamma_m_per_px
    cy_m = max(1.22, min(1.56, cy_m))

    # 4. Axial-spine-anchored cycle cut detection on holes inside primary_mask
    cycle_cuts: list[dict[str, Any]] = []
    if np.any(holes):
        h_labels, h_cnt = _connected_components_8(holes)
        for hid in range(1, h_cnt + 1):
            hm = h_labels == hid
            if int(np.count_nonzero(hm)) < 9:
                continue
            hy_idx, hx_idx = np.where(hm)
            hy_frac = (float(hy_idx.mean()) - y0_p) / h_p
            hx_off = abs(float(hx_idx.mean()) - float(xs_p.mean())) / h_p
            if hy_frac < 0.25:
                cycle_cuts.append({"type": "arm_on_head_or_hat_brim", "yFrac": round(hy_frac, 4)})
            elif hy_frac > 0.35 and hx_off > 0.05:
                cycle_cuts.append({"type": "arm_on_hip", "yFrac": round(hy_frac, 4)})
            else:
                cycle_cuts.append({"type": "holding_hands", "yFrac": round(hy_frac, 4)})

    head_score = score_head_candidate(
        area_px=head_area,
        perimeter_px=max(4.0, 2.0 * math.pi * math.sqrt(0.5 * (rx_px ** 2 + ry_px ** 2))),
        r_eff_px=math.sqrt(max(1.0, rx_px * ry_px)),
        r_stroke_px=r_stroke,
        has_facial_cue=bool(np.any(holes[head_y_top : head_y_bot + 1, :])),
        y_center_px=hy_c,
        y_min_px=float(y0_p),
        char_h_px=h_p,
        area_fill_total_px=a_fill_total,
    )

    # 5. Extract medial-graph branches -> Blum spur pruning -> 4-way junction matching -> RDP w/ hinges -> C^2 cross-layering
    body_skel = skel.copy()
    body_skel[: max(0, head_y_bot - 1), :] = False
    raw_branches: list[dict[str, Any]] = []
    limb_polylines: list[dict[str, Any]] = []
    junction_matches: list[dict[str, Any]] = []

    if np.any(body_skel):
        # Compute 8-neighborhood degree on body_skel
        pad_s = np.pad(body_skel, 1, mode="constant", constant_values=False)
        s_deg = (
            pad_s[:-2, 1:-1].astype(np.int32)
            + pad_s[:-2, 2:].astype(np.int32)
            + pad_s[1:-1, 2:].astype(np.int32)
            + pad_s[2:, 2:].astype(np.int32)
            + pad_s[2:, 1:-1].astype(np.int32)
            + pad_s[2:, :-2].astype(np.int32)
            + pad_s[1:-1, :-2].astype(np.int32)
            + pad_s[:-2, :-2].astype(np.int32)
        )
        # Only keep true anatomical hubs (>= 3 exiting skeleton components) in junc_pts_mask;
        # diagonal staircase pixels (deg==3 along a single 2-way arm/leg) only have 2 exits and MUST NOT be deleted.
        junc_pts_mask = np.zeros((h_img, w_img), dtype=bool)
        raw_j_lbls, raw_j_cnt = _connected_components_8(body_skel & (s_deg >= 3))
        for jid in range(1, raw_j_cnt + 1):
            c_mask = raw_j_lbls == jid
            c_ys, c_xs = np.where(c_mask)
            if c_ys.size == 0:
                continue
            # Dilate c_mask by 1 px on body_skel to find exiting branch seeds
            ring = np.zeros((h_img, w_img), dtype=bool)
            for py, px in zip(c_ys.tolist(), c_xs.tolist()):
                y_a, y_b = max(0, py - 1), min(h_img, py + 2)
                x_a, x_b = max(0, px - 1), min(w_img, px + 2)
                ring[y_a:y_b, x_a:x_b] = True
            exits_mask = ring & body_skel & (~c_mask)
            _, n_exits = _connected_components_8(exits_mask)
            if n_exits >= 3:
                junc_pts_mask |= c_mask
        non_junc = body_skel & (~junc_pts_mask)
        br_labels, br_cnt = _connected_components_8(non_junc)

        junc_yx_all = list(zip(*np.where(junc_pts_mask)))
        nbrs_8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

        for bid in range(1, br_cnt + 1):
            b_mask = br_labels == bid
            bys, bxs = np.where(b_mask)
            if bys.size < 2:
                continue
            pts_set = set(zip(bys.tolist(), bxs.tolist()))

            # Two-pass BFS graph diameter so 2-px diagonal staircases never stall branch tracing
            def _bfs_farthest(src: tuple[int, int]) -> tuple[tuple[int, int], dict[tuple[int, int], tuple[int, int] | None]]:
                q: deque[tuple[int, int]] = deque([src])
                parent: dict[tuple[int, int], tuple[int, int] | None] = {src: None}
                last = src
                while q:
                    u = q.popleft()
                    last = u
                    for dy, dx in nbrs_8:
                        v = (u[0] + dy, u[1] + dx)
                        if v in pts_set and v not in parent:
                            parent[v] = u
                            q.append(v)
                return last, parent

            seed_pt = min(pts_set)
            end_a, _ = _bfs_farthest(seed_pt)
            end_b, parent_map = _bfs_farthest(end_a)
            ordered_yx: list[tuple[int, int]] = []
            cur_pt: tuple[int, int] | None = end_b
            while cur_pt is not None:
                ordered_yx.append(cur_pt)
                cur_pt = parent_map.get(cur_pt)
            ordered_yx.reverse()

            if len(ordered_yx) < 2:
                continue

            # Check if start or end connects to a junction pixel; orient start -> junction if end is junction
            def _adj_junc(pt: tuple[int, int]) -> tuple[int, int] | None:
                for dy, dx in nbrs_8:
                    cand = (pt[0] + dy, pt[1] + dx)
                    if 0 <= cand[0] < h_img and 0 <= cand[1] < w_img and junc_pts_mask[cand]:
                        return cand
                return None

            j_start = _adj_junc(ordered_yx[0])
            j_end = _adj_junc(ordered_yx[-1])
            if j_start is None and j_end is not None:
                ordered_yx.reverse()
                j_start, j_end = j_end, j_start
            if j_start is not None:
                ordered_yx = [j_start] + ordered_yx
            if j_end is not None and j_end != j_start:
                ordered_yx.append(j_end)

            is_leaf = (j_start is not None and j_end is None) or (j_start is None and j_end is None)
            arc_len = sum(
                math.hypot(ordered_yx[k][0] - ordered_yx[k - 1][0], ordered_yx[k][1] - ordered_yx[k - 1][1])
                for k in range(1, len(ordered_yx))
            )
            raw_branches.append({
                "points_yx": ordered_yx,
                "length_px": float(arc_len),
                "is_leaf": bool(is_leaf),
                "r_j": float(r_px[ordered_yx[0][0], ordered_yx[0][1]]),
            })

        pruned_branches = prune_blum_residual_spurs(
            raw_branches, r_px=r_px, r_stroke=r_stroke, shape_hw=(h_img, w_img)
        )

        # Evaluate 4-way junction matching on clusters having >= 4 outward directions
        body_clusters = [c for c in clusters if float(c["xy"][1]) >= float(head_y_bot)]
        neck_w_px = max(4.0, float(row_widths[neck_y])) if 0 <= neck_y < h_img and row_widths[neck_y] > 0 else max(4.0, 2.0 * r_stroke)
        for cl in body_clusters:
            rep_pt = cl["pixels"][0]
            odirs = _trace_outward_directions(skel, rep_pt)
            if len(odirs) == 4:
                b_tangents = [[float(d[1]), float(-d[0])] for d in odirs]
                b_radii = [max(0.014, float(cl["r_px"]) * gamma_m_per_px)] * 4
                b_same = [False, False, False, False]
                jm = match_4way_junction(b_tangents, b_radii, b_same, neck_width=neck_w_px * gamma_m_per_px)
                junction_matches.append(jm)

        # Convert pruned non-central limb branches into RDP-simplified 3D polylines
        cx_body_px = float(xs_p.mean())
        for idx_b, br in enumerate(pruned_branches):
            pts_yx = br["points_yx"]
            if len(pts_yx) < 3:
                continue
            pts_xy = np.array([[float(px), float(py)] for py, px in pts_yx], dtype=np.float64)
            # Exclude vertical central spine trunk (stays near cx_body_px) from limb extraction
            mean_dx = float(np.mean(np.abs(pts_xy[:, 0] - cx_body_px)))
            max_dx = float(np.max(np.abs(pts_xy[:, 0] - cx_body_px)))
            if max_dx < max(6.0, 0.035 * h_p):
                continue
            # Require meaningful spatial span (>= 0.04 m)
            span_m = float(np.linalg.norm(pts_xy[-1] - pts_xy[0])) * gamma_m_per_px
            if span_m < 0.04:
                continue

            r_vals_px = np.array([max(1.0, float(r_px[py, px])) for py, px in pts_yx], dtype=np.float64)
            simp_xy, hinges = rdp_simplify_with_hinges(pts_xy, r_med=float(np.median(r_vals_px)), char_h_px=h_p)
            # Deduplicate consecutive close points
            dedup_xy: list[np.ndarray] = [simp_xy[0]]
            for pt in simp_xy[1:]:
                if float(np.linalg.norm(pt - dedup_xy[-1])) * gamma_m_per_px >= 0.010:
                    dedup_xy.append(pt)
            if len(dedup_xy) < 2:
                continue
            simp_arr = np.asarray(dedup_xy, dtype=np.float64)

            # Map pixel (x, y) -> 3D (x_m, y_m, z_m)
            x_m = (simp_arr[:, 0] - cx_body_px) * gamma_m_per_px
            y_m = np.clip(1.65 - (simp_arr[:, 1] - y0_p) * gamma_m_per_px, 0.04, 1.50)
            z_m = np.zeros_like(x_m)
            pts_3d = np.column_stack([x_m, y_m, z_m])

            # Sample local radius along simplified polyline points
            r_3d_list: list[float] = []
            for spx, spy in simp_arr:
                iy = int(np.clip(round(spy), 0, h_img - 1))
                ix = int(np.clip(round(spx), 0, w_img - 1))
                r_3d_list.append(max(R_MIN_LIMB_M, min(R_MAX_LIMB_M, float(r_px[iy, ix]) * gamma_m_per_px)))
            r_3d = np.asarray(r_3d_list, dtype=np.float64)

            y_start_frac = (float(simp_arr[0, 1]) - y0_p) / h_p
            side_tag = "l" if float(simp_arr[-1, 0]) >= cx_body_px else "r"
            kind_tag = "arm" if y_start_frac < 0.48 else "leg"
            limb_polylines.append({
                "name": f"{kind_tag}_{side_tag}_{idx_b}",
                "kind": kind_tag,
                "side": side_tag,
                "points3d": pts_3d.tolist(),
                "radii3d": r_3d.tolist(),
                "hinges": [int(hg) for hg in hinges],
            })

        # Apply C^2 quintic cross-layering across crossing / kissing-elbow limb pairs
        if len(limb_polylines) >= 2:
            for i in range(len(limb_polylines)):
                pi = np.asarray(limb_polylines[i]["points3d"], dtype=np.float64)
                ri = float(np.mean(limb_polylines[i]["radii3d"]))
                for j in range(i + 1, len(limb_polylines)):
                    pj = np.asarray(limb_polylines[j]["points3d"], dtype=np.float64)
                    rj = float(np.mean(limb_polylines[j]["radii3d"]))
                    # Check minimum XY distance between interior segments
                    d_mat = np.linalg.norm(pi[:, None, :2] - pj[None, :, :2], axis=2)
                    min_xy = float(np.min(d_mat))
                    if min_xy < 1.25 * (ri + rj):
                        idx_i, idx_j = np.unravel_index(int(np.argmin(d_mat)), d_mat.shape)
                        seg_lens_i = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pi, axis=0), axis=1))])
                        total_li = max(1e-4, float(seg_lens_i[-1]))
                        s_cross_i = float(seg_lens_i[int(idx_i)])
                        for k_pt in range(len(pi)):
                            pi[k_pt, 2] += apply_c2_quintic_cross_layering(
                                float(seg_lens_i[k_pt]), s_cross_i, ri, rj, total_li, sign=1.0
                            )
                        seg_lens_j = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pj, axis=0), axis=1))])
                        total_lj = max(1e-4, float(seg_lens_j[-1]))
                        s_cross_j = float(seg_lens_j[int(idx_j)])
                        for k_pt in range(len(pj)):
                            pj[k_pt, 2] += apply_c2_quintic_cross_layering(
                                float(seg_lens_j[k_pt]), s_cross_j, rj, ri, total_lj, sign=-1.0
                            )
                        limb_polylines[i]["points3d"] = pi.tolist()
                        limb_polylines[j]["points3d"] = pj.tolist()
    else:
        pruned_branches = []

    # Detect actual hip/pelvis junction Y from leg start points or lowest body cluster
    pelvis_y_m = 0.80
    leg_top_ys = [
        max(float(lp["points3d"][0][1]), float(lp["points3d"][-1][1]))
        for lp in limb_polylines
        if lp.get("kind") == "leg" and len(lp.get("points3d", [])) >= 2
    ]
    if leg_top_ys:
        pelvis_y_m = float(np.clip(max(leg_top_ys), 0.35, 0.95))
    else:
        body_juncs_y = [
            1.65 - (float(cl["xy"][1]) - y0_p) * gamma_m_per_px
            for cl in clusters
            if float(cl["xy"][1]) >= float(head_y_bot)
        ]
        if body_juncs_y:
            pelvis_y_m = float(np.clip(min(body_juncs_y), 0.35, 0.95))

    return {
        "hasGeometry": True,
        "headCenter": [round(cx_m, 4), round(cy_m, 4), 0.0],
        "headRadii": [round(rx_m, 4), round(ry_m, 4), round(rz_m, 4)],
        "headScore": round(head_score, 4),
        "hasHat": has_hat,
        "hasHalo": has_halo,
        "haloInfo": halo_info,
        "neckYNorm": round(1.0 - (neck_y - y0_p) / h_p, 4),
        "pelvisY": round(pelvis_y_m, 4),
        "cycleCuts": cycle_cuts,
        "junctionCount": len(clusters),
        "junctionMatches": junction_matches,
        "rawBranchCount": len(raw_branches),
        "prunedBranchCount": len(pruned_branches),
        "limbPolylines": limb_polylines,
        "rStrokePx": round(r_stroke, 3),
        "gammaMPerPx": round(gamma_m_per_px, 6),
    }


# ============================================================================
# 4. Pure-Quad Analytical 3D Construction (Cube-Sphere, 3x3 Caps, Bishop Sweep)
# ============================================================================

def _rodrigues_minimal_rotation(t_from: np.ndarray, t_to: np.ndarray) -> np.ndarray:
    """Returns 3x3 rotation matrix transporting unit vector t_from to t_to minimally."""
    a = t_from / max(1e-12, float(np.linalg.norm(t_from)))
    b = t_to / max(1e-12, float(np.linalg.norm(t_to)))
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-9:
        return np.eye(3, dtype=np.float64)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    if s < 1e-9:
        # 180 deg flip: pick orthogonal axis
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= max(1e-12, float(np.linalg.norm(axis)))
        k = np.array([
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ])
        return np.eye(3, dtype=np.float64) + 2.0 * (k @ k)
    k = np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])
    return np.eye(3, dtype=np.float64) + k + (k @ k) * ((1.0 - c) / (s * s))


def _build_cube_sphere_superquadric(
    center: Sequence[float],
    rx: float,
    ry: float,
    rz: float,
    n_h: int = 8,
    superquadric_blend: float = 0.22,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pole-free cube-sphere superquadric mesh (n_h=8 -> 384 quads, 386 verts, max valence 4).
    Returns (verts (V, 3), faces (F, 4), front_grid ((n_h+1, n_h+1) int32)).
    """
    n = max(3, int(n_h))
    vert_map: dict[tuple[int, int, int], int] = {}
    raw_pts: list[list[float]] = []

    def get_vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        vid = vert_map.get(key)
        if vid is None:
            vid = len(raw_pts)
            vert_map[key] = vid
            raw_pts.append([
                (2.0 * ix / n) - 1.0,
                (2.0 * iy / n) - 1.0,
                (2.0 * iz / n) - 1.0,
            ])
        return vid

    faces: list[tuple[int, int, int, int]] = []
    front_grid = np.zeros((n + 1, n + 1), dtype=np.int32)
    for ix in range(n + 1):
        for iy in range(n + 1):
            front_grid[ix, iy] = get_vid(ix, iy, n)
    for ix in range(n):
        for iy in range(n):
            faces.append((
                int(front_grid[ix, iy]),
                int(front_grid[ix + 1, iy]),
                int(front_grid[ix + 1, iy + 1]),
                int(front_grid[ix, iy + 1]),
            ))
    for ix in range(n):
        for iy in range(n):
            faces.append((get_vid(ix, iy, 0), get_vid(ix, iy + 1, 0), get_vid(ix + 1, iy + 1, 0), get_vid(ix + 1, iy, 0)))
    for iz in range(n):
        for iy in range(n):
            faces.append((get_vid(n, iy, n - iz), get_vid(n, iy, n - iz - 1), get_vid(n, iy + 1, n - iz - 1), get_vid(n, iy + 1, n - iz)))
    for iz in range(n):
        for iy in range(n):
            faces.append((get_vid(0, iy, iz), get_vid(0, iy, iz + 1), get_vid(0, iy + 1, iz + 1), get_vid(0, iy + 1, iz)))
    for ix in range(n):
        for iz in range(n):
            faces.append((get_vid(ix, n, n - iz), get_vid(ix + 1, n, n - iz), get_vid(ix + 1, n, n - iz - 1), get_vid(ix, n, n - iz - 1)))
    for ix in range(n):
        for iz in range(n):
            faces.append((get_vid(ix, 0, iz), get_vid(ix + 1, 0, iz), get_vid(ix + 1, 0, iz + 1), get_vid(ix, 0, iz + 1)))

    pts = np.asarray(raw_pts, dtype=np.float64)
    # Cube-to-sphere projection preserving quad aspect ratios + superquadric shaping
    x2, y2, z2 = pts[:, 0] ** 2, pts[:, 1] ** 2, pts[:, 2] ** 2
    sx = pts[:, 0] * np.sqrt(np.maximum(0.0, 1.0 - 0.5 * (y2 + z2) + (y2 * z2) / 3.0))
    sy = pts[:, 1] * np.sqrt(np.maximum(0.0, 1.0 - 0.5 * (z2 + x2) + (z2 * x2) / 3.0))
    sz = pts[:, 2] * np.sqrt(np.maximum(0.0, 1.0 - 0.5 * (x2 + y2) + (x2 * y2) / 3.0))

    sphere_pts = np.column_stack([sx, sy, sz])
    # Superquadric exponent p = clamp(2.0 + 3.5*max(0, phi - pi/4), 2.0, 2.8)
    phi = np.arccos(np.clip(sz, -1.0, 1.0))
    p_exp = np.clip(2.0 + 3.5 * np.maximum(0.0, phi - 0.25 * math.pi), 2.0, 2.8)
    sq_norm = np.power(
        np.power(np.abs(sphere_pts[:, 0]), p_exp)
        + np.power(np.abs(sphere_pts[:, 1]), p_exp)
        + np.power(np.abs(sphere_pts[:, 2]), p_exp),
        1.0 / p_exp,
    )
    sq_pts = sphere_pts / np.maximum(sq_norm[:, None], 1e-8)
    unit_pts = (1.0 - superquadric_blend) * sphere_pts + superquadric_blend * sq_pts

    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    verts = np.column_stack([
        cx + unit_pts[:, 0] * float(rx),
        cy + unit_pts[:, 1] * float(ry),
        cz + unit_pts[:, 2] * float(rz),
    ])
    return verts, np.asarray(faces, dtype=np.int32), front_grid


def _build_3x3_capped_tube(
    centers: np.ndarray,
    radii_x: np.ndarray,
    radii_z: np.ndarray,
    n1_frames: np.ndarray,
    n2_frames: np.ndarray,
    tangents: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Constructs a 100%-quad closed tube along `centers` using N_theta = 12 vertices/ring
    and exact 3x3 quad-grid hemispherical end-caps (9 quads per cap, 0 poles, watertight).
    """
    k_rings = centers.shape[0]
    n_theta = 12
    # Perimeter order matching a 3x3 quad grid's 12 boundary vertices in CCW order:
    # Bottom (ix=0..3, iy=0), Right (ix=3, iy=1..3), Top (ix=2..0, iy=3), Left (ix=0, iy=2..1)
    # Angles around circle matching rectangle corners smoothly:
    # 12 perimeter slots around square:
    sq_perimeter_xy = [
        (-1.0, -1.0), (-1.0 / 3.0, -1.0), (1.0 / 3.0, -1.0), (1.0, -1.0),
        (1.0, -1.0 / 3.0), (1.0, 1.0 / 3.0), (1.0, 1.0),
        (1.0 / 3.0, 1.0), (-1.0 / 3.0, 1.0), (-1.0, 1.0),
        (-1.0, 1.0 / 3.0), (-1.0, -1.0 / 3.0),
    ]
    circle_uv: list[tuple[float, float]] = []
    for sx, sy in sq_perimeter_xy:
        x2, y2 = sx * sx, sy * sy
        cx = sx * math.sqrt(max(0.0, 1.0 - 0.5 * y2))
        cy = sy * math.sqrt(max(0.0, 1.0 - 0.5 * x2))
        circle_uv.append((cx, cy))

    verts: list[list[float]] = []
    ring_ids: list[list[int]] = []

    for r_idx in range(k_rings):
        c = centers[r_idx]
        n1 = n1_frames[r_idx]
        n2 = n2_frames[r_idx]
        rx = float(radii_x[r_idx])
        rz = float(radii_z[r_idx])
        r_vids: list[int] = []
        for cu, cv in circle_uv:
            pt = c + (cu * rx) * n1 + (cv * rz) * n2
            r_vids.append(len(verts))
            verts.append([float(pt[0]), float(pt[1]), float(pt[2])])
        ring_ids.append(r_vids)

    faces: list[tuple[int, int, int, int]] = []
    for r_idx in range(k_rings - 1):
        r0 = ring_ids[r_idx]
        r1 = ring_ids[r_idx + 1]
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            faces.append((r0[j], r0[jn], r1[jn], r1[j]))

    def _add_3x3_cap(ring_vids: list[int], center: np.ndarray, rx: float, rz: float, n1: np.ndarray, n2: np.ndarray, cap_dir: np.ndarray, flip_winding: bool) -> None:
        grid = np.zeros((4, 4), dtype=np.int32)
        # Perimeter slots mapped onto (4x4) grid border in CCW order
        perim_coords = [
            (0, 0), (1, 0), (2, 0), (3, 0),
            (3, 1), (3, 2), (3, 3),
            (2, 3), (1, 3), (0, 3),
            (0, 2), (0, 1),
        ]
        for slot_i, (gx, gy) in enumerate(perim_coords):
            grid[gx, gy] = ring_vids[slot_i]

        cap_h = 0.65 * min(rx, rz)
        for gx in (1, 2):
            for gy in (1, 2):
                sx = (2.0 * gx / 3.0) - 1.0
                sy = (2.0 * gy / 3.0) - 1.0
                x2, y2 = sx * sx, sy * sy
                cu = sx * math.sqrt(max(0.0, 1.0 - 0.5 * y2))
                cv = sy * math.sqrt(max(0.0, 1.0 - 0.5 * x2))
                dome = math.sqrt(max(0.05, 1.0 - 0.35 * (cu * cu + cv * cv)))
                pt = center + (cu * rx) * n1 + (cv * rz) * n2 + (cap_h * dome) * cap_dir
                grid[gx, gy] = len(verts)
                verts.append([float(pt[0]), float(pt[1]), float(pt[2])])

        for gx in range(3):
            for gy in range(3):
                a, b, c, d = int(grid[gx, gy]), int(grid[gx + 1, gy]), int(grid[gx + 1, gy + 1]), int(grid[gx, gy + 1])
                if flip_winding:
                    faces.append((a, d, c, b))
                else:
                    faces.append((a, b, c, d))

    # Start cap (outward normal = -tangents[0]) and end cap (outward normal = +tangents[-1])
    _add_3x3_cap(ring_ids[0], centers[0], float(radii_x[0]), float(radii_z[0]), n1_frames[0], n2_frames[0], -tangents[0], flip_winding=True)
    _add_3x3_cap(ring_ids[-1], centers[-1], float(radii_x[-1]), float(radii_z[-1]), n1_frames[-1], n2_frames[-1], tangents[-1], flip_winding=False)

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def _compute_bishop_frames(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes Bishop parallel-transport frames (T, N1, N2) along polyline centers."""
    k = centers.shape[0]
    tangents = np.zeros((k, 3), dtype=np.float64)
    for i in range(k):
        if i == 0:
            t = centers[1] - centers[0]
        elif i == k - 1:
            t = centers[-1] - centers[-2]
        else:
            t = centers[i + 1] - centers[i - 1]
        n = float(np.linalg.norm(t))
        tangents[i] = t / max(1e-8, n)

    n1 = np.zeros((k, 3), dtype=np.float64)
    n2 = np.zeros((k, 3), dtype=np.float64)
    ref = np.array([1.0, 0.0, 0.0]) if abs(tangents[0, 0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    v0 = np.cross(ref, tangents[0])
    n1[0] = v0 / max(1e-8, float(np.linalg.norm(v0)))
    n2[0] = np.cross(tangents[0], n1[0])

    for i in range(1, k):
        rot = _rodrigues_minimal_rotation(tangents[i - 1], tangents[i])
        u1 = rot @ n1[i - 1]
        u1 -= np.dot(u1, tangents[i]) * tangents[i]
        u1 /= max(1e-8, float(np.linalg.norm(u1)))
        n1[i] = u1
        n2[i] = np.cross(tangents[i], u1)

    return tangents, n1, n2


def build_bishop_filleted_limb_tube(
    points: np.ndarray,
    radii: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Bishop parallel-transport limb sweep with circular arc fillet R_c = 1.15 * r
    at hinges > 22 deg, or socketed 3x3-capped split + quad-sphere socket (radius 0.96 r)
    when L_avail < d_trim. Returns list of watertight 100%-quad submeshes [(V, F), ...].
    """
    pts = np.asarray(points, dtype=np.float64)
    r_arr = np.clip(np.asarray(radii, dtype=np.float64), R_MIN_LIMB_M, R_MAX_LIMB_M)
    if pts.shape[0] < 2:
        raise ValueError("Limb tube requires at least 2 points")

    submesh_segments: list[tuple[np.ndarray, np.ndarray]] = []
    if pts.shape[0] == 2:
        # Subdivide straight segment cleanly into 5 rings
        t_vals = np.linspace(0.0, 1.0, 5)
        dense_pts = pts[0][None, :] * (1.0 - t_vals[:, None]) + pts[1][None, :] * t_vals[:, None]
        dense_r = r_arr[0] * (1.0 - t_vals) + r_arr[1] * t_vals
        submesh_segments.append((dense_pts, dense_r))
    else:
        # Check interior hinge angles
        cur_pts: list[np.ndarray] = [pts[0]]
        cur_r: list[float] = [float(r_arr[0])]
        socket_spheres: list[tuple[np.ndarray, float]] = []

        for k in range(1, pts.shape[0] - 1):
            p_prev, p_cur, p_next = pts[k - 1], pts[k], pts[k + 1]
            v_in = p_cur - p_prev
            v_out = p_next - p_cur
            l_prev = float(np.linalg.norm(v_in))
            l_next = float(np.linalg.norm(v_out))
            if l_prev < 1e-6 or l_next < 1e-6:
                continue
            u_in = v_in / l_prev
            u_out = v_out / l_next
            cos_th = float(np.clip(np.dot(u_in, u_out), -1.0, 1.0))
            theta = math.acos(cos_th)
            theta_deg = math.degrees(theta)
            rk = float(r_arr[k])

            if theta_deg <= HINGE_ANGLE_DEG:
                cur_pts.append(p_cur)
                cur_r.append(rk)
                continue

            l_avail = min(0.45 * l_prev, 0.45 * l_next)
            r_c = FILLET_RADIUS_FACTOR * rk
            d_trim = r_c * math.tan(0.5 * theta)

            if l_avail >= d_trim and d_trim > 1e-5:
                # 5-point circular arc fillet + 5-ring bend zone
                p_start = p_cur - d_trim * u_in
                p_end = p_cur + d_trim * u_out
                # Pre-bend ring at -1.3 r
                pre_d = min(0.85 * l_prev, d_trim + 0.75 * rk)
                if pre_d > d_trim + 1e-4:
                    cur_pts.append(p_cur - pre_d * u_in)
                    cur_r.append(rk)
                # Quadratic/circular arc interpolation along bisector
                bis = u_out - u_in
                bis_n = float(np.linalg.norm(bis))
                if bis_n > 1e-6:
                    bis /= bis_n
                    arc_center = p_start + r_c * (bis - np.dot(bis, u_in) * u_in) / max(1e-6, float(np.linalg.norm(bis - np.dot(bis, u_in) * u_in)))
                    v_a = p_start - arc_center
                    v_b = p_end - arc_center
                    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                        w_pt = (1.0 - frac) * v_a + frac * v_b
                        w_n = float(np.linalg.norm(w_pt))
                        arc_pt = arc_center + (w_pt / max(1e-8, w_n)) * float(np.linalg.norm(v_a))
                        cur_pts.append(arc_pt)
                        cur_r.append(rk)
                else:
                    cur_pts.append(p_start)
                    cur_r.append(rk)
                    cur_pts.append(p_end)
                    cur_r.append(rk)
                post_d = min(0.85 * l_next, d_trim + 0.75 * rk)
                if post_d > d_trim + 1e-4:
                    cur_pts.append(p_cur + post_d * u_out)
                    cur_r.append(rk)
            else:
                # Socketed split + centered quad-sphere socket (radius = 0.96 r)
                cur_pts.append(p_cur - 0.12 * rk * u_in)
                cur_r.append(rk)
                submesh_segments.append((np.asarray(cur_pts, dtype=np.float64), np.asarray(cur_r, dtype=np.float64)))
                socket_spheres.append((p_cur, 0.96 * rk))
                cur_pts = [p_cur + 0.12 * rk * u_out]
                cur_r = [rk]

        cur_pts.append(pts[-1])
        cur_r.append(float(r_arr[-1]))
        if len(cur_pts) >= 2:
            submesh_segments.append((np.asarray(cur_pts, dtype=np.float64), np.asarray(cur_r, dtype=np.float64)))

        out_meshes: list[tuple[np.ndarray, np.ndarray]] = []
        for seg_pts, seg_r in submesh_segments:
            # Ensure >= 4 rings for smooth deformation
            if seg_pts.shape[0] == 2:
                t_vals = np.linspace(0.0, 1.0, 4)
                seg_pts = seg_pts[0][None, :] * (1.0 - t_vals[:, None]) + seg_pts[1][None, :] * t_vals[:, None]
                seg_r = seg_r[0] * (1.0 - t_vals) + seg_r[1] * t_vals
            tan, n1, n2 = _compute_bishop_frames(seg_pts)
            out_meshes.append(_build_3x3_capped_tube(seg_pts, seg_r, seg_r * 0.92, n1, n2, tan))
        for s_center, s_rad in socket_spheres:
            sv, sf, _ = _build_cube_sphere_superquadric(s_center, s_rad, s_rad, s_rad, n_h=3, superquadric_blend=0.0)
            out_meshes.append((sv, sf))
        return out_meshes

    out_meshes = []
    for seg_pts, seg_r in submesh_segments:
        tan, n1, n2 = _compute_bishop_frames(seg_pts)
        out_meshes.append(_build_3x3_capped_tube(seg_pts, seg_r, seg_r * 0.92, n1, n2, tan))
    return out_meshes


def _build_hollow_torus_quads(
    center: Sequence[float],
    major_r: float,
    minor_r: float,
    n_major: int = 16,
    n_minor: int = 8,
    tilt_x_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Constructs a watertight 100%-quad closed torus for accessory_halo / hat_brim."""
    verts: list[list[float]] = []
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    c_tx, s_tx = math.cos(tilt_x_rad), math.sin(tilt_x_rad)

    for i in range(n_major):
        u = 2.0 * math.pi * i / n_major
        cu, su = math.cos(u), math.sin(u)
        for j in range(n_minor):
            v = 2.0 * math.pi * j / n_minor
            cv, sv = math.cos(v), math.sin(v)
            x = (major_r + minor_r * cv) * cu
            z = (major_r + minor_r * cv) * su
            y = minor_r * sv
            yr = y * c_tx - z * s_tx
            zr = y * s_tx + z * c_tx
            verts.append([cx + x, cy + yr, cz + zr])

    faces: list[tuple[int, int, int, int]] = []
    for i in range(n_major):
        inext = (i + 1) % n_major
        for j in range(n_minor):
            jnext = (j + 1) % n_minor
            v00 = i * n_minor + j
            v10 = inext * n_minor + j
            v11 = inext * n_minor + jnext
            v01 = i * n_minor + jnext
            faces.append((v00, v10, v11, v01))

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)


# ============================================================================
# 5. Pure-NumPy CPU Procedural Facial Surgery & 5x2 (640x256) Facial Atlas
# ============================================================================

def _inset_quad_patch_cavity(
    verts: np.ndarray,
    faces: np.ndarray,
    front_grid: np.ndarray,
    n_h: int,
    ix0: int,
    iy0: int,
    m_w: int,
    m_h: int,
    depth_m: float,
    rings: int = 2,
    taper_scale: float = 0.86,
) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    """
    Replaces a rectangular (m_w x m_h) quad patch on front_grid with a watertight
    100%-quad inward cavity (concentric Orbicularis / shallow mouth pocket rings +
    m_w x m_h back quad cap). Returns (new_verts, new_faces, rim_loop, first_ring).
    """
    ix1 = ix0 + m_w
    iy1 = iy0 + m_h
    remove_face_indices = {ix * n_h + iy for ix in range(ix0, ix1) for iy in range(iy0, iy1)}
    kept_mask = np.ones(faces.shape[0], dtype=bool)
    for f_idx in remove_face_indices:
        if 0 <= f_idx < faces.shape[0]:
            kept_mask[f_idx] = False
    kept_faces = faces[kept_mask]

    interior_vids = {
        int(front_grid[ix, iy])
        for ix in range(ix0 + 1, ix1)
        for iy in range(iy0 + 1, iy1)
    }

    loop: list[int] = []
    for ix in range(ix0, ix1):
        loop.append(int(front_grid[ix, iy0]))
    for iy in range(iy0, iy1):
        loop.append(int(front_grid[ix1, iy]))
    for ix in range(ix1, ix0, -1):
        loop.append(int(front_grid[ix, iy1]))
    for iy in range(iy1, iy0, -1):
        loop.append(int(front_grid[ix0, iy]))

    k = len(loop)
    loop_coords = verts[np.asarray(loop, dtype=np.int32)]
    center = loop_coords.mean(axis=0)
    new_verts = verts.tolist()
    ring_loops: list[list[int]] = []

    for r in range(1, rings + 1):
        frac = r / float(rings)
        scale = 1.0 - (1.0 - taper_scale) * math.sin(0.5 * math.pi * frac)
        r_vids: list[int] = []
        for idx_m in range(k):
            p = loop_coords[idx_m]
            r_vids.append(len(new_verts))
            new_verts.append([
                float(center[0] + (p[0] - center[0]) * scale),
                float(center[1] + (p[1] - center[1]) * scale),
                float(p[2] - depth_m * frac),
            ])
        ring_loops.append(r_vids)

    bridge_quads: list[tuple[int, int, int, int]] = []
    prev_loop = loop
    for next_loop in ring_loops:
        for i in range(k):
            bridge_quads.append((prev_loop[i], prev_loop[(i + 1) % k], next_loop[(i + 1) % k], next_loop[i]))
        prev_loop = next_loop

    back_ring = ring_loops[-1]
    back_grid = np.zeros((m_w + 1, m_h + 1), dtype=np.int32)
    pos = 0
    for ix in range(m_w):
        back_grid[ix, 0] = back_ring[pos]
        pos += 1
    for iy in range(m_h):
        back_grid[m_w, iy] = back_ring[pos]
        pos += 1
    for ix in range(m_w, 0, -1):
        back_grid[ix, m_h] = back_ring[pos]
        pos += 1
    for iy in range(m_h, 0, -1):
        back_grid[0, iy] = back_ring[pos]
        pos += 1

    back_z = float(new_verts[back_ring[0]][2]) - depth_m * 0.10
    for ix in range(1, m_w):
        for iy in range(1, m_h):
            u_x = ix / float(m_w)
            u_y = iy / float(m_h)
            lp = np.asarray(new_verts[int(back_grid[0, iy])])
            rp = np.asarray(new_verts[int(back_grid[m_w, iy])])
            bp = np.asarray(new_verts[int(back_grid[ix, 0])])
            tp = np.asarray(new_verts[int(back_grid[ix, m_h])])
            px = 0.5 * ((1.0 - u_x) * lp[0] + u_x * rp[0]) + 0.5 * ((1.0 - u_y) * bp[0] + u_y * tp[0])
            py = 0.5 * ((1.0 - u_x) * lp[1] + u_x * rp[1]) + 0.5 * ((1.0 - u_y) * bp[1] + u_y * tp[1])
            back_grid[ix, iy] = len(new_verts)
            new_verts.append([float(px), float(py), float(back_z)])

    cap_quads = [
        (int(back_grid[ix, iy]), int(back_grid[ix + 1, iy]), int(back_grid[ix + 1, iy + 1]), int(back_grid[ix, iy + 1]))
        for ix in range(m_w)
        for iy in range(m_h)
    ]

    all_faces = np.vstack([kept_faces, np.asarray(bridge_quads, dtype=np.int32), np.asarray(cap_quads, dtype=np.int32)])
    all_verts = np.asarray(new_verts, dtype=np.float64)

    # Compact interior vertices
    if interior_vids:
        keep_mask = np.ones(all_verts.shape[0], dtype=bool)
        for iv in interior_vids:
            keep_mask[iv] = False
        remap = np.full(all_verts.shape[0], -1, dtype=np.int32)
        remap[keep_mask] = np.arange(int(np.sum(keep_mask)), dtype=np.int32)
        all_verts = all_verts[keep_mask]
        all_faces = remap[all_faces]
        # Remap front_grid entries that survived
        for gx in range(front_grid.shape[0]):
            for gy in range(front_grid.shape[1]):
                old_v = int(front_grid[gx, gy])
                front_grid[gx, gy] = int(remap[old_v]) if keep_mask[old_v] else -1
        loop = [int(remap[v]) for v in loop]
        first_ring = [int(remap[v]) for v in ring_loops[0]]
    else:
        first_ring = [int(v) for v in ring_loops[0]]

    return all_verts, all_faces, loop, first_ring


def _apply_cpu_orbicularis_facial_surgery(
    head_verts: np.ndarray,
    head_faces: np.ndarray,
    front_grid: np.ndarray,
    n_h: int,
    head_center: Sequence[float],
    head_radii: Sequence[float],
    buccal_depth_mm: float,
    carve_mouth_pocket: bool | None = None,
) -> dict[str, Any]:
    """
    Pure-NumPy CPU procedural facial surgery for Route A Hero (head_z >= 40 mm):
      - Concentric Orbicularis Oculi eye-sockets (>= 4 loops, left + right)
      - 3D quad-sphere eyeballs inside [0.75, 1.00] UV sclera partition
      - Floating beveled quad brows (h_float = clamp(0.024 * r_head, 2.2, 3.6) mm)
      - Proportional mouth pocket ONLY when `head_z >= 60.0 mm` (forbids carving
        toothless buccal hole in `40.0 <= head_z < 60.0` mm).
    """
    rx, ry, rz = float(head_radii[0]), float(head_radii[1]), float(head_radii[2])
    cx, cy, cz = float(head_center[0]), float(head_center[1]), float(head_center[2])
    head_z_mm = 2.0 * rz * 1000.0
    do_carve_mouth = (head_z_mm >= float(HEAD_DEPTH_BUCCAL_GATE_MM)) if carve_mouth_pocket is None else bool(carve_mouth_pocket)

    cur_v, cur_f = head_verts.copy(), head_faces.copy()
    fg = front_grid.copy()
    mouth_loop: list[int] = []
    tube_rim: list[int] = []
    eye_rings = 4
    mouth_rings = 5 if do_carve_mouth else 0

    # Eye sockets (4 concentric Orbicularis Oculi loops) + optional mouth pocket (head_z >= 60 mm)
    if n_h >= 8:
        patches = [
            ("eye_r", 1, n_h - 3, 2, 2, min(0.008, 0.14 * rz), eye_rings),
            ("eye_l", n_h - 3, n_h - 3, 2, 2, min(0.008, 0.14 * rz), eye_rings),
        ]
        if do_carve_mouth:
            patches.append(
                ("mouth", max(2, (n_h - 2) // 2), 1, 2, 2, max(0.006, min(0.018, (buccal_depth_mm / 1000.0) * 0.5)), mouth_rings)
            )
        # Remove all selected patch faces in a single pass against initial faces [0 .. n_h*n_h)
        remove_indices = set()
        for _, px0, py0, mw, mh, _, _ in patches:
            for ix in range(px0, px0 + mw):
                for iy in range(py0, py0 + mh):
                    remove_indices.add(ix * n_h + iy)

        kept_mask = np.ones(cur_f.shape[0], dtype=bool)
        for idx in remove_indices:
            kept_mask[idx] = False
        kept_faces = cur_f[kept_mask]
        new_verts_list = cur_v.tolist()
        added_faces: list[tuple[int, int, int, int]] = []
        drop_vids: set[int] = set()

        for tag, px0, py0, mw, mh, depth_m, rings in patches:
            px1, py1 = px0 + mw, py0 + mh
            for ix in range(px0 + 1, px1):
                for iy in range(py0 + 1, py1):
                    drop_vids.add(int(fg[ix, iy]))
            loop: list[int] = []
            for ix in range(px0, px1):
                loop.append(int(fg[ix, py0]))
            for iy in range(py0, py1):
                loop.append(int(fg[px1, iy]))
            for ix in range(px1, px0, -1):
                loop.append(int(fg[ix, py1]))
            for iy in range(py1, py0, -1):
                loop.append(int(fg[px0, iy]))

            k = len(loop)
            loop_coords = cur_v[np.asarray(loop, dtype=np.int32)]
            c_loop = loop_coords.mean(axis=0)
            ring_loops: list[list[int]] = []
            for r in range(1, rings + 1):
                frac = r / float(rings)
                scale = 1.0 - 0.15 * math.sin(0.5 * math.pi * frac)
                r_vids = []
                for p in loop_coords:
                    r_vids.append(len(new_verts_list))
                    new_verts_list.append([
                        float(c_loop[0] + (p[0] - c_loop[0]) * scale),
                        float(c_loop[1] + (p[1] - c_loop[1]) * scale),
                        float(p[2] - depth_m * frac),
                    ])
                ring_loops.append(r_vids)

            prev_l = loop
            for nxt_l in ring_loops:
                for i in range(k):
                    added_faces.append((prev_l[i], prev_l[(i + 1) % k], nxt_l[(i + 1) % k], nxt_l[i]))
                prev_l = nxt_l

            back_ring = ring_loops[-1]
            bgrid = np.zeros((mw + 1, mh + 1), dtype=np.int32)
            pos = 0
            for ix in range(mw):
                bgrid[ix, 0] = back_ring[pos]; pos += 1
            for iy in range(mh):
                bgrid[mw, iy] = back_ring[pos]; pos += 1
            for ix in range(mw, 0, -1):
                bgrid[ix, mh] = back_ring[pos]; pos += 1
            for iy in range(mh, 0, -1):
                bgrid[0, iy] = back_ring[pos]; pos += 1
            bz = float(new_verts_list[back_ring[0]][2]) - depth_m * 0.08
            for ix in range(1, mw):
                for iy in range(1, mh):
                    ux, uy = ix / float(mw), iy / float(mh)
                    lp = np.asarray(new_verts_list[int(bgrid[0, iy])])
                    rp = np.asarray(new_verts_list[int(bgrid[mw, iy])])
                    bp = np.asarray(new_verts_list[int(bgrid[ix, 0])])
                    tp = np.asarray(new_verts_list[int(bgrid[ix, mh])])
                    bgrid[ix, iy] = len(new_verts_list)
                    new_verts_list.append([
                        float(0.5 * ((1.0 - ux) * lp[0] + ux * rp[0]) + 0.5 * ((1.0 - uy) * bp[0] + uy * tp[0])),
                        float(0.5 * ((1.0 - ux) * lp[1] + ux * rp[1]) + 0.5 * ((1.0 - uy) * bp[1] + uy * tp[1])),
                        float(bz),
                    ])
            for ix in range(mw):
                for iy in range(mh):
                    added_faces.append((int(bgrid[ix, iy]), int(bgrid[ix + 1, iy]), int(bgrid[ix + 1, iy + 1]), int(bgrid[ix, iy + 1])))

            if tag == "mouth":
                mouth_loop = loop
                tube_rim = ring_loops[0]

        cur_v = np.asarray(new_verts_list, dtype=np.float64)
        cur_f = np.vstack([kept_faces, np.asarray(added_faces, dtype=np.int32)])
        if drop_vids:
            keep_m = np.ones(cur_v.shape[0], dtype=bool)
            for dv in drop_vids:
                keep_m[dv] = False
            remap = np.full(cur_v.shape[0], -1, dtype=np.int32)
            remap[keep_m] = np.arange(int(np.sum(keep_m)), dtype=np.int32)
            cur_v = cur_v[keep_m]
            cur_f = remap[cur_f]
            mouth_loop = [int(remap[v]) for v in mouth_loop]
            tube_rim = [int(remap[v]) for v in tube_rim]

    # 3D quad-sphere eyeballs (L and R)
    eye_rx = max(0.010, 0.16 * rx)
    eye_ry = max(0.014, 0.22 * ry)
    eye_rz = min(0.018, max(0.008, 0.14 * rz))
    eye_z = cz + rz * 0.84
    eye_y = cy + ry * 0.14
    eye_l_v, eye_l_f, _ = _build_cube_sphere_superquadric((cx + 0.36 * rx, eye_y, eye_z), eye_rx, eye_ry, eye_rz, n_h=3, superquadric_blend=0.0)
    eye_r_v, eye_r_f, _ = _build_cube_sphere_superquadric((cx - 0.36 * rx, eye_y, eye_z), eye_rx, eye_ry, eye_rz, n_h=3, superquadric_blend=0.0)

    # Floating beveled quad brows (h_float = clamp(0.024 * r_head, 2.2 mm, 3.6 mm))
    r_head = 0.5 * (rx + ry)
    h_float = max(0.0022, min(0.0036, 0.024 * r_head))
    brow_w = max(0.018, 0.24 * rx)
    brow_h = max(0.004, 0.045 * ry)
    brow_d = 0.003
    brow_y = cy + ry * 0.42
    brow_z = cz + rz * 0.88 + h_float

    def _make_brow_box(bx_center: float) -> tuple[np.ndarray, np.ndarray]:
        pts = np.array([
            [bx_center - brow_w, brow_y - brow_h, brow_z - brow_d],
            [bx_center + brow_w, brow_y - brow_h, brow_z - brow_d],
            [bx_center + brow_w, brow_y + brow_h, brow_z - brow_d],
            [bx_center - brow_w, brow_y + brow_h, brow_z - brow_d],
            [bx_center - brow_w * 0.9, brow_y - brow_h * 0.8, brow_z + brow_d],
            [bx_center + brow_w * 0.9, brow_y - brow_h * 0.8, brow_z + brow_d],
            [bx_center + brow_w * 0.9, brow_y + brow_h * 0.8, brow_z + brow_d],
            [bx_center - brow_w * 0.9, brow_y + brow_h * 0.8, brow_z + brow_d],
        ], dtype=np.float64)
        qfaces = np.array([
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
        ], dtype=np.int32)
        return pts, qfaces

    brow_l_v, brow_l_f = _make_brow_box(cx + 0.36 * rx)
    brow_r_v, brow_r_f = _make_brow_box(cx - 0.36 * rx)

    return {
        "head_verts": cur_v,
        "head_faces": cur_f,
        "mouth_loop": mouth_loop,
        "tube_rim": tube_rim,
        "facial_parts": [
            (eye_l_v, eye_l_f, "eye_l"),
            (eye_r_v, eye_r_f, "eye_r"),
            (brow_l_v, brow_l_f, "brows_l"),
            (brow_r_v, brow_r_f, "brows_r"),
        ],
        "h_float_m": h_float,
        "eye_ring_count": eye_rings,
        "mouth_ring_count": mouth_rings,
        "carved_mouth_pocket": do_carve_mouth,
    }


def generate_5x2_face_atlas_png(
    tile_size_px: int = FACE_ATLAS_TILE_PX,
    head_center: Sequence[float] = (0.0, 1.44, 0.0),
    head_radii: Sequence[float] = (0.135, 0.145, 0.125),
    ink_rgba: tuple[int, int, int, int] = (17, 17, 22, 255),
    sclera_rgba: tuple[int, int, int, int] = (250, 246, 236, 255),
    tongue_rgba: tuple[int, int, int, int] = (212, 92, 108, 255),
) -> tuple[bytes, dict[str, Any]]:
    """
    Pure-NumPy 5x2 (640x256 @ 128px tile, flipY=false) facial atlas:
      - Row 0 (Eyes): 0: open, 1: blink_half, 2: blink_closed, 3: wide, 4: wink (unilateral!)
      - Row 1 (Mouth): 0: rest, 1: /A/, 2: /E/, 3: /O/, 4: /M/
    """
    t = int(tile_size_px)
    w = FACE_ATLAS_COLS * t
    h = FACE_ATLAS_ROWS * t
    atlas = np.zeros((h, w, 4), dtype=np.uint8)

    yy, xx = np.mgrid[0:t, 0:t].astype(np.float64)
    nx = (xx - 0.5 * (t - 1)) / (0.5 * t)
    ny = (yy - 0.5 * (t - 1)) / (0.5 * t)

    def _draw_eye_pair(col: int, open_l: float, open_r: float, wide: bool = False) -> None:
        tile = np.zeros((t, t, 4), dtype=np.uint8)
        for cx_eye, open_amt in ((-0.36, open_l), (0.36, open_r)):
            dx = (nx - cx_eye) / 0.22
            if open_amt <= 0.15:
                # Closed / wink arc line
                arc_y = 0.05 + 0.08 * (dx * dx)
                line = (np.abs(ny - arc_y) <= 0.055) & (np.abs(dx) <= 0.95)
                tile[line] = ink_rgba
            else:
                ry_scale = (0.34 if wide else 0.26) * open_amt
                dy = ny / max(0.06, ry_scale)
                ell = (dx * dx + dy * dy) <= 1.0
                outline = ((dx * dx + dy * dy) <= 1.18) & (~ell)
                tile[ell] = sclera_rgba
                tile[outline] = ink_rgba
                # Iris & pupil
                p_r = 0.11 if wide else 0.14
                pupil = (((nx - cx_eye) / 0.10) ** 2 + (ny / p_r) ** 2) <= 1.0
                tile[pupil & ell] = ink_rgba
                catch = (((nx - (cx_eye + 0.03)) / 0.03) ** 2 + ((ny + 0.04) / 0.03) ** 2) <= 1.0
                tile[catch & ell] = (255, 255, 255, 255)
        atlas[0:t, col * t : (col + 1) * t] = tile

    # Row 0: 0=open, 1=blink_half, 2=blink_closed, 3=wide, 4=wink (left closed, right open)
    _draw_eye_pair(0, 1.0, 1.0, wide=False)
    _draw_eye_pair(1, 0.45, 0.45, wide=False)
    _draw_eye_pair(2, 0.0, 0.0, wide=False)
    _draw_eye_pair(3, 1.25, 1.25, wide=True)
    _draw_eye_pair(4, 0.0, 1.0, wide=False)

    # Row 1: 0=rest, 1=/A/, 2=/E/, 3=/O/, 4=/M/
    for col in range(FACE_ATLAS_COLS):
        tile = np.zeros((t, t, 4), dtype=np.uint8)
        if col == 0:
            # Neutral smile curve
            curve_y = 0.06 - 0.10 * (nx * nx)
            line = (np.abs(ny - curve_y) <= 0.05) & (np.abs(nx) <= 0.42)
            tile[line] = ink_rgba
        elif col == 1:
            # /A/ open D-shape
            cavity = ((nx / 0.36) ** 2 + ((ny - 0.02) / 0.28) ** 2) <= 1.0
            rim = (((nx / 0.41) ** 2 + ((ny - 0.02) / 0.33) ** 2) <= 1.0) & (~cavity)
            tile[cavity] = (52, 18, 28, 255)
            tongue = cavity & (ny > 0.08) & (((nx / 0.24) ** 2 + ((ny - 0.20) / 0.16) ** 2) <= 1.0)
            tile[tongue] = tongue_rgba
            tile[rim] = ink_rgba
        elif col == 2:
            # /E/ wide teeth bar
            cavity = (np.abs(nx) <= 0.42) & (np.abs(ny) <= 0.14)
            rim = (np.abs(nx) <= 0.47) & (np.abs(ny) <= 0.19) & (~cavity)
            tile[cavity] = sclera_rgba
            tile[rim] = ink_rgba
        elif col == 3:
            # /O/ rounded vowel
            cavity = ((nx / 0.20) ** 2 + (ny / 0.24) ** 2) <= 1.0
            rim = (((nx / 0.25) ** 2 + (ny / 0.29) ** 2) <= 1.0) & (~cavity)
            tile[cavity] = (52, 18, 28, 255)
            tile[rim] = ink_rgba
        else:
            # /M/ pressed bilabial line
            line = (np.abs(ny) <= 0.055) & (np.abs(nx) <= 0.44)
            tile[line] = ink_rgba
        atlas[t : 2 * t, col * t : (col + 1) * t] = tile

    png_bytes = encode_rgba_png(atlas)
    meta = {
        "atlasTextureIndex": 1,
        "atlasImageIndex": 1,
        "cols": FACE_ATLAS_COLS,
        "rows": FACE_ATLAS_ROWS,
        "tileSizePx": t,
        "flipY": False,
        "headCenter": [round(float(v), 4) for v in head_center],
        "headRadii": [round(float(v), 4) for v in head_radii],
        "eyeUvBounds": [0.22, 0.52, 0.78, 0.76],
        "mouthUvBounds": [0.28, 0.16, 0.72, 0.42],
        "activeEyeCol": 0,
        "activeMouthCol": 0,
    }
    return png_bytes, meta


def generate_route_a_control_textures(
    size: int = 256,
    base_rgb: tuple[int, int, int] = (232, 206, 182),
) -> tuple[bytes, bytes, bytes]:
    """
    Generates compact 256x256 Route A albedoTex (OPAQUE), uInkAoTex, and uMaterialCtrlTex PNGs.
    """
    albedo = np.empty((size, size, 4), dtype=np.uint8)
    albedo[:, :, 0] = base_rgb[0]
    albedo[:, :, 1] = base_rgb[1]
    albedo[:, :, 2] = base_rgb[2]
    albedo[:, :, 3] = 255

    # uInkAoTex: R=inkMask (0), G=cavityAO (255), B=inkTintWeight (191 = 0.75 Iro-Tore), A=regionFlags (128 = 0.5)
    ink_ao = np.empty((size, size, 4), dtype=np.uint8)
    ink_ao[:, :, 0] = 0
    ink_ao[:, :, 1] = 255
    ink_ao[:, :, 2] = 191
    ink_ao[:, :, 3] = 128

    # uMaterialCtrlTex: R=shadowWarmthShift (230~0.90), G=shadowDepth (112~0.44), B=terminatorBias (128~0.50), A=specSssSigned (128~0.50 matte)
    mat_ctrl = np.empty((size, size, 4), dtype=np.uint8)
    mat_ctrl[:, :, 0] = 230
    mat_ctrl[:, :, 1] = 112
    mat_ctrl[:, :, 2] = 128
    mat_ctrl[:, :, 3] = 128

    return encode_rgba_png(albedo), encode_rgba_png(ink_ao), encode_rgba_png(mat_ctrl)


# ============================================================================
# 6. Legacy Grid Helpers & Unified `synthesize_sdf_quad_mesh` Entrypoint
# ============================================================================

def _extract_profile_envelope(
    turnaround_manifest: dict[str, Any] | None,
    y_samples: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Derives per-height half-width (rx) and half-depth (rz) envelopes."""
    n = y_samples.shape[0]
    rx = np.empty(n, dtype=np.float64)
    rz = np.empty(n, dtype=np.float64)

    for i, y in enumerate(y_samples):
        if y < 0.08:
            rx[i] = 0.14 + 0.02 * math.sin(math.pi * y / 0.08)
            rz[i] = 0.10 + 0.03 * (1.0 - y / 0.08)
        elif y < 0.45:
            t = (y - 0.08) / 0.37
            rx[i] = 0.14 + 0.05 * math.sin(math.pi * t)
            rz[i] = 0.085 + 0.025 * t
        elif y < 0.56:
            t = (y - 0.45) / 0.11
            rx[i] = 0.15 + 0.03 * math.sin(math.pi * t)
            rz[i] = 0.105 + 0.015 * math.sin(math.pi * t)
        elif y < 0.76:
            t = (y - 0.56) / 0.20
            rx[i] = 0.16 + 0.10 * (t ** 0.85)
            rz[i] = 0.11 + 0.02 * math.sin(math.pi * t)
        elif y < 0.81:
            t = (y - 0.76) / 0.05
            rx[i] = 0.26 * (1.0 - t) + 0.065 * t
            rz[i] = 0.11 * (1.0 - t) + 0.065 * t
        else:
            t = (y - 0.81) / 0.19
            dome = math.sqrt(max(0.05, 1.0 - ((2.0 * t - 1.0) ** 2)))
            rx[i] = 0.065 + 0.075 * dome
            rz[i] = 0.065 + 0.075 * dome

    if isinstance(turnaround_manifest, dict):
        mask = turnaround_manifest.get("frontMask")
        depth = turnaround_manifest.get("depthProfile")
        if isinstance(mask, np.ndarray) and mask.ndim == 2 and mask.shape[0] >= 4 and mask.shape[1] >= 4:
            h, w = mask.shape
            fg = mask > 0
            ys_idx = np.where(fg.any(axis=1))[0]
            if ys_idx.size >= 2:
                y_min, y_max = int(ys_idx[0]), int(ys_idx[-1])
                span = max(1, y_max - y_min)
                scale_m = 1.0 / max(1.0, float(w))
                for i, y_norm in enumerate(y_samples):
                    row = max(0, min(h - 1, int(round(y_max - y_norm * span))))
                    cols = np.where(fg[row])[0]
                    if cols.size >= 2:
                        half_w = 0.5 * float(cols[-1] - cols[0] + 1) * scale_m
                        rx[i] = 0.5 * rx[i] + 0.5 * max(0.05, min(0.45, half_w * 1.4))
                        if isinstance(depth, np.ndarray) and depth.shape == mask.shape:
                            d_max = float(np.max(depth[row, cols])) * scale_m
                            rz[i] = 0.5 * rz[i] + 0.5 * max(0.04, min(0.30, d_max * 1.4))
    return rx, rz


def _build_closed_box_grid(nx: int, ny: int, nz: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    vert_map: dict[tuple[int, int, int], int] = {}
    verts: list[list[float]] = []

    def get_vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        vid = vert_map.get(key)
        if vid is None:
            vid = len(verts)
            vert_map[key] = vid
            verts.append([(2.0 * ix / nx) - 1.0, iy / float(ny), (2.0 * iz / nz) - 1.0])
        return vid

    faces: list[tuple[int, int, int, int]] = []
    front_grid = np.zeros((nx + 1, ny + 1), dtype=np.int32)
    for ix in range(nx + 1):
        for iy in range(ny + 1):
            front_grid[ix, iy] = get_vid(ix, iy, nz)
    for ix in range(nx):
        for iy in range(ny):
            faces.append((int(front_grid[ix, iy]), int(front_grid[ix + 1, iy]), int(front_grid[ix + 1, iy + 1]), int(front_grid[ix, iy + 1])))
    for ix in range(nx):
        for iy in range(ny):
            faces.append((get_vid(ix, iy, 0), get_vid(ix, iy + 1, 0), get_vid(ix + 1, iy + 1, 0), get_vid(ix + 1, iy, 0)))
    for iz in range(nz):
        for iy in range(ny):
            faces.append((get_vid(nx, iy, nz - iz), get_vid(nx, iy, nz - iz - 1), get_vid(nx, iy + 1, nz - iz - 1), get_vid(nx, iy + 1, nz - iz)))
    for iz in range(nz):
        for iy in range(ny):
            faces.append((get_vid(0, iy, iz), get_vid(0, iy, iz + 1), get_vid(0, iy + 1, iz + 1), get_vid(0, iy + 1, iz)))
    for ix in range(nx):
        for iz in range(nz):
            faces.append((get_vid(ix, ny, nz - iz), get_vid(ix + 1, ny, nz - iz), get_vid(ix + 1, ny, nz - iz - 1), get_vid(ix, ny, nz - iz - 1)))
    for ix in range(nx):
        for iz in range(nz):
            faces.append((get_vid(ix, 0, iz), get_vid(ix + 1, 0, iz), get_vid(ix + 1, 0, iz + 1), get_vid(ix, 0, iz + 1)))

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32), {"front_grid": front_grid, "nx": nx, "ny": ny, "nz": nz}


def _stitch_buccal_tube_quads(
    verts: np.ndarray,
    faces: np.ndarray,
    front_grid: np.ndarray,
    nx: int,
    ny: int,
    buccal_depth_mm: float,
    tube_rings: int = 4,
) -> tuple[np.ndarray, np.ndarray, list[int], list[int], int]:
    clamped_depth_mm = max(BUCCAL_POCKET_MIN_DEPTH_MM, min(BUCCAL_POCKET_MAX_DEPTH_MM, float(buccal_depth_mm)))
    depth_m = clamped_depth_mm / 1000.0 * 1.8

    m_w = max(2, min(4, nx // 4))
    m_h = 2
    ix0 = max(1, (nx - m_w) // 2)
    ix1 = ix0 + m_w
    iy0 = max(2, min(ny - m_h - 1, int(round(ny * 0.84))))
    iy1 = iy0 + m_h

    remove_face_indices = {ix * ny + iy for ix in range(ix0, ix1) for iy in range(iy0, iy1)}
    kept_mask = np.ones(faces.shape[0], dtype=bool)
    for idx in remove_face_indices:
        kept_mask[idx] = False
    kept_faces = faces[kept_mask]

    interior_vids = {int(front_grid[ix, iy]) for ix in range(ix0 + 1, ix1) for iy in range(iy0 + 1, iy1)}
    mouth_loop: list[int] = []
    for ix in range(ix0, ix1):
        mouth_loop.append(int(front_grid[ix, iy0]))
    for iy in range(iy0, iy1):
        mouth_loop.append(int(front_grid[ix1, iy]))
    for ix in range(ix1, ix0, -1):
        mouth_loop.append(int(front_grid[ix, iy1]))
    for iy in range(iy1, iy0, -1):
        mouth_loop.append(int(front_grid[ix0, iy]))

    k = len(mouth_loop)
    mouth_coords = verts[np.asarray(mouth_loop, dtype=np.int32)]
    center = mouth_coords.mean(axis=0)
    new_verts_list = verts.tolist()
    ring_loops: list[list[int]] = []

    for r in range(1, tube_rings + 1):
        frac = r / float(tube_rings)
        scale_xy = 1.0 - 0.18 * math.sin(0.5 * math.pi * frac)
        ring_vids: list[int] = []
        for idx_m in range(k):
            p = mouth_coords[idx_m]
            ring_vids.append(len(new_verts_list))
            new_verts_list.append([
                float(center[0] + (p[0] - center[0]) * scale_xy),
                float(center[1] + (p[1] - center[1]) * scale_xy),
                float(p[2] - depth_m * frac),
            ])
        ring_loops.append(ring_vids)

    bridge_quads: list[tuple[int, int, int, int]] = []
    prev_loop = mouth_loop
    for next_loop in ring_loops:
        for i in range(k):
            bridge_quads.append((prev_loop[i], prev_loop[(i + 1) % k], next_loop[(i + 1) % k], next_loop[i]))
        prev_loop = next_loop

    first_ring_count = len(bridge_quads)
    back_ring = ring_loops[-1]
    back_grid = np.zeros((m_w + 1, m_h + 1), dtype=np.int32)
    pos = 0
    for ix in range(m_w):
        back_grid[ix, 0] = back_ring[pos]; pos += 1
    for iy in range(m_h):
        back_grid[m_w, iy] = back_ring[pos]; pos += 1
    for ix in range(m_w, 0, -1):
        back_grid[ix, m_h] = back_ring[pos]; pos += 1
    for iy in range(m_h, 0, -1):
        back_grid[0, iy] = back_ring[pos]; pos += 1

    back_z = float(new_verts_list[back_ring[0]][2]) - depth_m * 0.12
    for ix in range(1, m_w):
        for iy in range(1, m_h):
            u_x, u_y = ix / float(m_w), iy / float(m_h)
            lp = np.asarray(new_verts_list[int(back_grid[0, iy])])
            rp = np.asarray(new_verts_list[int(back_grid[m_w, iy])])
            bp = np.asarray(new_verts_list[int(back_grid[ix, 0])])
            tp = np.asarray(new_verts_list[int(back_grid[ix, m_h])])
            back_grid[ix, iy] = len(new_verts_list)
            new_verts_list.append([
                float(0.5 * ((1.0 - u_x) * lp[0] + u_x * rp[0]) + 0.5 * ((1.0 - u_y) * bp[0] + u_y * tp[0])),
                float(0.5 * ((1.0 - u_x) * lp[1] + u_x * rp[1]) + 0.5 * ((1.0 - u_y) * bp[1] + u_y * tp[1])),
                float(back_z),
            ])

    cap_quads = [
        (int(back_grid[ix, iy]), int(back_grid[ix + 1, iy]), int(back_grid[ix + 1, iy + 1]), int(back_grid[ix, iy + 1]))
        for ix in range(m_w)
        for iy in range(m_h)
    ]

    all_faces = np.vstack([kept_faces, np.asarray(bridge_quads, dtype=np.int32), np.asarray(cap_quads, dtype=np.int32)])
    all_verts = np.asarray(new_verts_list, dtype=np.float64)

    if interior_vids:
        keep_vert_mask = np.ones(all_verts.shape[0], dtype=bool)
        for iv in interior_vids:
            keep_vert_mask[iv] = False
        remap = np.full(all_verts.shape[0], -1, dtype=np.int32)
        remap[keep_vert_mask] = np.arange(int(np.sum(keep_vert_mask)), dtype=np.int32)
        all_verts = all_verts[keep_vert_mask]
        all_faces = remap[all_faces]
        mouth_loop = [int(remap[v]) for v in mouth_loop]
        first_ring = [int(remap[v]) for v in ring_loops[0]]
    else:
        first_ring = [int(v) for v in ring_loops[0]]

    return all_verts, all_faces, mouth_loop, first_ring, first_ring_count


def _compute_quad_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v_cnt = vertices.shape[0]
    acc = np.zeros((v_cnt, 3), dtype=np.float64)

    if faces.ndim == 2 and faces.shape[1] == 4:
        v0, v1, v2, v3 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]], vertices[faces[:, 3]]
        fn = np.cross(v1 - v0, v2 - v0) + np.cross(v2 - v0, v3 - v0)
        for col in range(4):
            np.add.at(acc, faces[:, col], fn)
    else:
        for f in faces:
            p0 = vertices[f[0]]
            n_sum = np.zeros(3, dtype=np.float64)
            for i in range(1, len(f) - 1):
                n_sum += np.cross(vertices[f[i]] - p0, vertices[f[i + 1]] - p0)
            for vid in f:
                acc[vid] += n_sum

    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, acc / np.maximum(norms, 1e-12), np.array([0.0, 0.0, 1.0]))
    return safe.astype(np.float32)


def _merge_quad_parts(
    parts: Sequence[tuple[np.ndarray, np.ndarray, dict[str, Any]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Merges watertight 100%-quad submeshes preserving exact per-part attributes."""
    all_v: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    is_head_front_list: list[np.ndarray] = []
    ink_weight_list: list[np.ndarray] = []
    part_ranges: list[dict[str, Any]] = []

    v_offset = 0
    f_offset = 0
    for pv, pf, meta in parts:
        vn = pv.shape[0]
        fn = pf.shape[0]
        all_v.append(pv)
        all_f.append(pf + v_offset)
        ihf = np.full(vn, 1.0 if meta.get("is_head_front", False) else 0.0, dtype=np.float32)
        iw = np.full(vn, float(meta.get("ink_weight", 0.55)), dtype=np.float32)
        is_head_front_list.append(ihf)
        ink_weight_list.append(iw)
        part_ranges.append({
            "name": meta.get("name", "part"),
            "group": meta.get("group", "character_body"),
            "vStart": v_offset,
            "vEnd": v_offset + vn,
            "fStart": f_offset,
            "fEnd": f_offset + fn,
        })
        v_offset += vn
        f_offset += fn

    return (
        np.vstack(all_v),
        np.vstack(all_f),
        np.concatenate(is_head_front_list),
        np.concatenate(ink_weight_list),
        part_ranges,
    )


def synthesize_sdf_quad_mesh(
    turnaround_manifest: dict[str, Any] | None = None,
    segmentation_report: dict[str, Any] | None = None,
    tier: str = "hero_3d",
    zero_template: bool = True,
    buccal_depth_mm: float = BUCCAL_POCKET_DEPTH_MM,
    grid_dims: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
    """
    Synthesizes a 100% quad, manifold, watertight Route A procedural SDF mesh:
      - When `grid_dims` is explicitly provided: uses exact `(nx, ny, nz)` superquadric
        box grid + boundary-stitched buccal pocket tube.
      - When `grid_dims` is None: builds full Route A analytical submeshes (cube-sphere
        superquadric head + 3x3-capped capsule torso + Bishop filleted limbs + optional
        CPU Orbicularis eye-sockets, 3D eyeballs, floating brows, shallow mouth pocket,
        and 5x2 (640x256, flipY=false) facial atlas).
    """
    validate_zero_template_flag(zero_template)
    normalized_tier = _normalize_tier(tier)

    cleft_mm = MIN_CLEFT_SEPARATION_MM + 0.28
    if isinstance(segmentation_report, dict):
        raw_cleft = segmentation_report.get("cleftSeparationMm", segmentation_report.get("cleft_separation_mm"))
        if isinstance(raw_cleft, (int, float)) and math.isfinite(float(raw_cleft)):
            cleft_mm = max(MIN_CLEFT_SEPARATION_MM, float(raw_cleft))

    if grid_dims is not None:
        nx, ny, nz = (max(8, int(grid_dims[0])), max(16, int(grid_dims[1])), max(4, int(grid_dims[2])))
        raw_verts, raw_faces, box_info = _build_closed_box_grid(nx, ny, nz)
        y_norm = np.clip(raw_verts[:, 1], 0.0, 1.0)
        rx, rz = _extract_profile_envelope(turnaround_manifest, y_norm)
        ux, uz = raw_verts[:, 0], raw_verts[:, 2]
        sx = ux * np.sqrt(np.maximum(0.0, 1.0 - 0.5 * (uz ** 2)))
        sz = uz * np.sqrt(np.maximum(0.0, 1.0 - 0.5 * (ux ** 2)))
        height_m = 1.65
        deformed_verts = np.column_stack([sx * rx * 1.45, y_norm * height_m, sz * rz * 1.35])
        verts, faces, mouth_loop, tube_rim, bridge_count = _stitch_buccal_tube_quads(
            deformed_verts, raw_faces, box_info["front_grid"], nx=nx, ny=ny, buccal_depth_mm=buccal_depth_mm, tube_rings=4,
        )
        angles = np.arctan2(verts[:, 0], np.where(np.abs(verts[:, 2]) > 1e-8, verts[:, 2], 1e-8))
        texcoord_0 = np.column_stack([(angles / (2.0 * math.pi)) + 0.5, np.clip(verts[:, 1] / height_m, 0.0, 1.0)]).astype(np.float32)
        normals = _compute_quad_vertex_normals(verts, faces)
        topo = validate_geometry(verts, faces.tolist())
        clamped_buccal = max(BUCCAL_POCKET_MIN_DEPTH_MM, min(BUCCAL_POCKET_MAX_DEPTH_MM, float(buccal_depth_mm)))
        is_head_front = np.where((verts[:, 1] >= 1.25) & (verts[:, 2] > 0.0), 1.0, 0.0).astype(np.float32)
        ink_weight = np.full(verts.shape[0], 0.55, dtype=np.float32)
        head_mask = (verts[:, 1] >= 1.25).astype(bool)
        f_cnt = int(faces.shape[0])
        facial_face_mask = np.zeros(f_cnt, dtype=bool)
        facial_part_per_face = [""] * f_cnt
        headgear_face_mask = np.zeros(f_cnt, dtype=bool)
        partition_ids = np.zeros(int(verts.shape[0]), dtype=np.int32)
        return {
            "zeroTemplate": True,
            "tier": normalized_tier,
            "vertices": verts.astype(np.float32),
            "faces": faces.astype(np.int32),
            "normals": normals,
            "texcoord_0": texcoord_0,
            "isHeadFront": is_head_front,
            "inkWeight": ink_weight,
            "headMask": head_mask,
            "facialFaceMask": facial_face_mask,
            "facialPartPerFace": facial_part_per_face,
            "headgearFaceMask": headgear_face_mask,
            "partitionIds": partition_ids,
            "vertexCount": int(verts.shape[0]),
            "faceCount": int(faces.shape[0]),
            "quadRatio": float(topo["quad_ratio"]),
            "isWatertight": bool(topo["is_watertight"]),
            "isManifold": bool(topo["is_manifold"]),
            "boundaryEdges": int(topo["boundary_edges"]),
            "nonManifoldEdges": int(topo["non_manifold_edges"]),
            "hasBuccalPocket": True,
            "buccalPocketDepthMm": float(clamped_buccal),
            "csgBooleanUsed": False,
            "mouthLoopIndices": mouth_loop,
            "tubeRimIndices": tube_rim,
            "bridgeQuadCount": int(bridge_count),
            "cleftSeparationMm": float(cleft_mm),
            "backend": "numpy-mat-dqs",
        }

    # Route A analytical SDF synthesis (grid_dims is None)
    medial_graph: dict[str, Any] = {
        "hasGeometry": False,
        "headCenter": [0.0, 1.44, 0.0],
        "headRadii": [0.135, 0.145, 0.125],
        "hasHat": False,
        "hasHalo": False,
        "cycleCuts": [],
    }
    if isinstance(turnaround_manifest, dict) and isinstance(turnaround_manifest.get("frontMask"), np.ndarray):
        medial_graph = extract_route_a_medial_graph(
            turnaround_manifest["frontMask"],
            rgba=turnaround_manifest.get("rgba"),
            segmentation_report=segmentation_report,
        )

    head_c = medial_graph["headCenter"]
    head_r = medial_graph["headRadii"]
    head_z_mm = 2.0 * float(head_r[2]) * 1000.0
    is_hero = normalized_tier == "hero_3d"
    n_h = 8 if is_hero else 6

    parts: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]] = []

    # 1. Cube-sphere superquadric head (+ optional CPU Orbicularis facial surgery for Route A Hero w/ head_z >= 40 mm)
    hv, hf, h_fg = _build_cube_sphere_superquadric(head_c, head_r[0], head_r[1], head_r[2], n_h=n_h)
    mouth_loop: list[int] = []
    tube_rim: list[int] = []
    bridge_count = 0
    eye_ring_count = 0
    if is_hero and head_z_mm >= 40.0:
        surg = _apply_cpu_orbicularis_facial_surgery(
            hv,
            hf,
            h_fg,
            n_h,
            head_c,
            head_r,
            buccal_depth_mm,
            carve_mouth_pocket=(head_z_mm >= float(HEAD_DEPTH_BUCCAL_GATE_MM)),
        )
        hv, hf = surg["head_verts"], surg["head_faces"]
        mouth_loop = surg["mouth_loop"]
        tube_rim = surg["tube_rim"]
        bridge_count = len(mouth_loop)
        eye_ring_count = int(surg.get("eye_ring_count", 4))
        parts.append((hv, hf, {"name": "head", "group": "character_body", "is_head_front": True, "ink_weight": 0.55}))
        for fv, ff, fname in surg["facial_parts"]:
            parts.append((fv, ff, {"name": fname, "group": "facial_eyes_mouth", "is_head_front": True, "ink_weight": 0.35}))
    else:
        parts.append((hv, hf, {"name": "head", "group": "character_body", "is_head_front": True, "ink_weight": 0.55}))

    # 2. Tapered 3x3-capped capsule torso (pelvis -> neck)
    k_t = 10 if is_hero else 8
    y_pelvis = float(np.clip(float(medial_graph.get("pelvisY", 0.80)), 0.35, 0.95))
    y_neck_top = max(y_pelvis + 0.16, head_c[1] - head_r[1] * 0.92)
    torso_y = np.linspace(y_pelvis, y_neck_top, k_t)
    t_frac = (torso_y - y_pelvis) / max(1e-4, y_neck_top - y_pelvis)
    torso_rx = np.clip(0.115 + 0.045 * np.sin(math.pi * np.clip(t_frac, 0.0, 0.85)), R_MIN_TORSO_M, R_MAX_TORSO_M)
    torso_rx[-1] = 0.055  # neck taper
    torso_rz = np.clip(0.080 + 0.020 * np.sin(math.pi * t_frac), R_MIN_TORSO_M, R_MAX_TORSO_M)
    torso_rz[-1] = 0.052
    torso_centers = np.column_stack([np.full(k_t, head_c[0]), torso_y, np.zeros(k_t)])
    t_tan, t_n1, t_n2 = _compute_bishop_frames(torso_centers)
    tv, tf = _build_3x3_capped_tube(torso_centers, torso_rx, torso_rz, t_n1, t_n2, t_tan)
    parts.append((tv, tf, {"name": "torso", "group": "character_body", "is_head_front": False, "ink_weight": 0.55}))

    # 3. Bishop parallel-transport limb tubes with R_c = 1.15 r fillet & C^2 cross-layering
    y_sh = y_pelvis + 0.84 * (y_neck_top - y_pelvis)
    extracted_limbs = medial_graph.get("limbPolylines")
    limb_specs: list[tuple[str, np.ndarray, np.ndarray]] = []
    if isinstance(extracted_limbs, list) and len(extracted_limbs) >= 2:
        for lp in extracted_limbs:
            pts_raw = np.asarray(lp.get("points3d", []), dtype=np.float64)
            rad_raw = np.asarray(lp.get("radii3d", []), dtype=np.float64)
            if pts_raw.ndim == 2 and pts_raw.shape[0] >= 2 and pts_raw.shape[1] == 3 and rad_raw.shape[0] == pts_raw.shape[0]:
                # Verify non-degenerate chord length >= 0.03 m
                if float(np.sum(np.linalg.norm(np.diff(pts_raw, axis=0), axis=1))) >= 0.03:
                    limb_specs.append((str(lp.get("name", "limb")), pts_raw, np.clip(rad_raw, R_MIN_LIMB_M, R_MAX_LIMB_M)))
    used_medial_limbs = len(limb_specs) >= 2
    if used_medial_limbs:
        # Ensure torso bottom is anchored to the highest leg attachment point so there is 0 gap
        leg_tops = [
            max(float(pts[0, 1]), float(pts[-1, 1]))
            for lname, pts, _ in limb_specs
            if lname.startswith("leg")
        ]
        if leg_tops:
            target_pelvis = float(np.clip(max(leg_tops) - 0.01, 0.35, 0.95))
            if abs(target_pelvis - y_pelvis) > 0.015:
                y_pelvis = target_pelvis
                torso_y = np.linspace(y_pelvis, y_neck_top, k_t)
                t_frac = (torso_y - y_pelvis) / max(1e-4, y_neck_top - y_pelvis)
                torso_rx = np.clip(0.115 + 0.045 * np.sin(math.pi * np.clip(t_frac, 0.0, 0.85)), R_MIN_TORSO_M, R_MAX_TORSO_M)
                torso_rx[-1] = 0.055
                torso_rz = np.clip(0.080 + 0.020 * np.sin(math.pi * t_frac), R_MIN_TORSO_M, R_MAX_TORSO_M)
                torso_rz[-1] = 0.052
                torso_centers = np.column_stack([np.full(k_t, head_c[0]), torso_y, np.zeros(k_t)])
                t_tan, t_n1, t_n2 = _compute_bishop_frames(torso_centers)
                tv, tf = _build_3x3_capped_tube(torso_centers, torso_rx, torso_rz, t_n1, t_n2, t_tan)
                parts[-1] = (tv, tf, {"name": "torso", "group": "character_body", "is_head_front": False, "ink_weight": 0.55})
    if not used_medial_limbs:
        limb_specs = [
            ("arm_l", np.array([[0.13, y_sh, 0.0], [0.24, y_sh - 0.14, 0.01], [0.33, y_sh - 0.30, 0.03]]), np.array([0.026, 0.022, 0.018])),
            ("arm_r", np.array([[-0.13, y_sh, 0.0], [-0.24, y_sh - 0.14, -0.01], [-0.33, y_sh - 0.30, 0.02]]), np.array([0.026, 0.022, 0.018])),
            ("leg_l", np.array([[0.09, y_pelvis, 0.0], [0.10, 0.44, 0.01], [0.10, 0.06, 0.0]]), np.array([0.034, 0.028, 0.022])),
            ("leg_r", np.array([[-0.09, y_pelvis, 0.0], [-0.10, 0.44, -0.01], [-0.10, 0.06, 0.0]]), np.array([0.034, 0.028, 0.022])),
        ]
    for lname, lpts, lrad in limb_specs:
        for seg_idx, (lv, lf) in enumerate(build_bishop_filleted_limb_tube(lpts, lrad)):
            parts.append((lv, lf, {"name": f"{lname}_{seg_idx}", "group": "character_body", "is_head_front": False, "ink_weight": 0.50}))

    # 4. Optional halo / hat brim closed torus
    if medial_graph.get("hasHalo") and isinstance(medial_graph.get("haloInfo"), dict):
        hi = medial_graph["haloInfo"]
        hal_v, hal_f = _build_hollow_torus_quads(
            (hi["cxNorm"], head_c[1] + head_r[1] + 0.08, 0.0),
            major_r=max(0.08, hi["rxNorm"] * 0.5),
            minor_r=0.014,
            tilt_x_rad=0.22,
        )
        parts.append((hal_v, hal_f, {"name": "accessory_halo", "group": "headgear_props", "is_head_front": False, "ink_weight": 0.60}))
    elif medial_graph.get("hasHat"):
        hat_v, hat_f = _build_hollow_torus_quads(
            (head_c[0], head_c[1] + head_r[1] * 0.82, 0.0),
            major_r=head_r[0] * 1.15,
            minor_r=0.018,
            tilt_x_rad=0.0,
        )
        parts.append((hat_v, hat_f, {"name": "accessory_hat", "group": "headgear_props", "is_head_front": False, "ink_weight": 0.60}))

    verts, faces, is_head_front, ink_weight, part_ranges = _merge_quad_parts(parts)
    # Mark only front hemisphere of head as _IS_HEAD_FRONT = 1.0
    is_head_front = np.where((is_head_front > 0.5) & ((verts[:, 2] - head_c[2]) >= -0.02), 1.0, 0.0).astype(np.float32)

    # Disjoint TEXCOORD_0: [0.00, 0.75] body/headgear, [0.75, 1.00] facial_eyes_mouth
    angles = np.arctan2(verts[:, 0], np.where(np.abs(verts[:, 2]) > 1e-8, verts[:, 2], 1e-8))
    u_body = 0.72 * np.clip((angles / (2.0 * math.pi)) + 0.5, 0.02, 0.98)
    v_body = np.clip(verts[:, 1] / 1.65, 0.02, 0.98)
    texcoord_0 = np.column_stack([u_body, v_body]).astype(np.float32)
    for pr in part_ranges:
        if pr["group"] == "facial_eyes_mouth":
            s_i, e_i = pr["vStart"], pr["vEnd"]
            if e_i <= s_i:
                continue
            pname = str(pr["name"]).lower()
            if pname == "eye_l":
                rect = (0.75, 0.0, 0.875, 0.125)
            elif pname == "eye_r":
                rect = (0.875, 0.0, 1.0, 0.125)
            elif "teeth_upper" in pname:
                rect = (0.75, 0.140625, 0.875, 0.265625)
            elif "teeth_lower" in pname:
                rect = (0.875, 0.140625, 1.0, 0.265625)
            elif "brows_l" in pname or "brow_l" in pname:
                rect = (0.75, 0.28125, 0.875, 0.40625)
            elif "brows_r" in pname or "brow_r" in pname:
                rect = (0.875, 0.28125, 1.0, 0.40625)
            elif "brow" in pname:
                rect = (0.75, 0.28125, 1.0, 0.40625)
            elif "tongue" in pname:
                rect = (0.75, 0.421875, 0.875, 0.546875)
            else:
                rect = (0.75, 0.421875, 0.875, 0.546875)

            sub_v = verts[s_i:e_i]
            x0, x1 = float(sub_v[:, 0].min()), float(sub_v[:, 0].max())
            y0, y1 = float(sub_v[:, 1].min()), float(sub_v[:, 1].max())
            nx_loc = (sub_v[:, 0] - x0) / max(1e-5, x1 - x0)
            ny_loc = (sub_v[:, 1] - y0) / max(1e-5, y1 - y0)
            # flipY = false: top of part (ny_loc=1) maps near rect[1], bottom (ny_loc=0) near rect[3]
            u0, v0, u1, v1 = rect
            pad = 0.04
            texcoord_0[s_i:e_i, 0] = u0 + (pad + (1.0 - 2.0 * pad) * nx_loc) * (u1 - u0)
            texcoord_0[s_i:e_i, 1] = v0 + (pad + (1.0 - 2.0 * pad) * (1.0 - ny_loc)) * (v1 - v0)

    normals = _compute_quad_vertex_normals(verts, faces)
    topo = validate_geometry(verts, faces.tolist())
    clamped_buccal = max(BUCCAL_POCKET_MIN_DEPTH_MM, min(BUCCAL_POCKET_MAX_DEPTH_MM, float(buccal_depth_mm)))

    v_cnt_total = int(verts.shape[0])
    f_cnt_total = int(faces.shape[0])
    head_mask = np.zeros(v_cnt_total, dtype=bool)
    partition_ids = np.zeros(v_cnt_total, dtype=np.int32)
    facial_face_mask = np.zeros(f_cnt_total, dtype=bool)
    facial_part_per_face: list[str] = [""] * f_cnt_total
    headgear_face_mask = np.zeros(f_cnt_total, dtype=bool)

    facial_names = {"eye_l", "eye_r", "teeth_upper", "teeth_lower", "brows_l", "brows_r", "brow_l", "brow_r", "brows", "tongue"}
    headgear_names = {"accessory_hat", "accessory_halo"}

    for pr in part_ranges:
        pname = str(pr["name"]).lower()
        pgroup = str(pr["group"])
        vs, ve = int(pr["vStart"]), int(pr["vEnd"])
        fs, fe = int(pr["fStart"]), int(pr["fEnd"])
        if pname == "head":
            head_mask[vs:ve] = True
        if pgroup == "facial_eyes_mouth" or pname in facial_names:
            partition_ids[vs:ve] = 2
            facial_face_mask[fs:fe] = True
            for f_i in range(fs, fe):
                facial_part_per_face[f_i] = pname
        elif pgroup == "headgear_props" or pname in headgear_names:
            partition_ids[vs:ve] = 1
            headgear_face_mask[fs:fe] = True

    needs_2d_face_swap = (not is_hero) or (head_z_mm < 60.0)
    face_atlas_png, face_atlas_meta = generate_5x2_face_atlas_png(
        head_center=head_c,
        head_radii=head_r,
    )
    albedo_png, ink_ao_png, mat_ctrl_png = generate_route_a_control_textures(size=256)

    return {
        "zeroTemplate": True,
        "tier": normalized_tier,
        "vertices": verts.astype(np.float32),
        "faces": faces.astype(np.int32),
        "normals": normals,
        "texcoord_0": texcoord_0,
        "isHeadFront": is_head_front,
        "inkWeight": ink_weight,
        "headMask": head_mask,
        "facialFaceMask": facial_face_mask,
        "facialPartPerFace": facial_part_per_face,
        "headgearFaceMask": headgear_face_mask,
        "partitionIds": partition_ids,
        "partRanges": part_ranges,
        "albedoPng": albedo_png,
        "inkAoPng": ink_ao_png,
        "materialCtrlPng": mat_ctrl_png,
        "faceAtlasPng": face_atlas_png,
        "faceAtlasMeta": face_atlas_meta,
        "needs2dFaceSwap": bool(needs_2d_face_swap),
        "vertexCount": int(verts.shape[0]),
        "faceCount": int(faces.shape[0]),
        "quadRatio": float(topo["quad_ratio"]),
        "isWatertight": bool(topo["is_watertight"]),
        "isManifold": bool(topo["is_manifold"]),
        "boundaryEdges": int(topo["boundary_edges"]),
        "nonManifoldEdges": int(topo["non_manifold_edges"]),
        "hasBuccalPocket": bool(len(mouth_loop) > 0),
        "buccalPocketDepthMm": float(clamped_buccal) if len(mouth_loop) > 0 else 0.0,
        "orbicularisOculiLoops": int(eye_ring_count),
        "usedMedialLimbGraph": bool(used_medial_limbs),
        "csgBooleanUsed": False,
        "mouthLoopIndices": mouth_loop,
        "tubeRimIndices": tube_rim,
        "bridgeQuadCount": int(bridge_count),
        "cleftSeparationMm": float(cleft_mm),
        "medialGraph": medial_graph,
        "backend": "route-a-sdf-cpu",
    }

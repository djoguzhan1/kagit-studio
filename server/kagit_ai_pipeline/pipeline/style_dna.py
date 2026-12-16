"""Style-DNA Extractor: CIE L*a*b* weighted K-Medoids, EDT stroke weight & alpha-safe foreground."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False

try:
    import scipy.ndimage as ndi  # type: ignore

    HAS_SCIPY_NDI = True
except ImportError:
    ndi = None
    HAS_SCIPY_NDI = False


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{max(0, min(255, int(r))):02X}{max(0, min(255, int(g))):02X}{max(0, min(255, int(b))):02X}"


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c_f = np.clip(c.astype(np.float64), 0.0, 1.0)
    return np.where(c_f <= 0.04045, c_f / 12.92, ((c_f + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c_f = np.clip(c.astype(np.float64), 0.0, 1.0)
    return np.where(c_f <= 0.0031308, c_f * 12.92, 1.055 * (c_f ** (1.0 / 2.4)) - 0.055)


def rgb_uint8_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB uint8/float [0..255] array (..., 3) to CIE L*a*b* (L in [0,100], a,b in [-128,127])."""
    lin = srgb_to_linear(np.asarray(rgb, dtype=np.float64) / 255.0)
    r_l, g_l, b_l = lin[..., 0], lin[..., 1], lin[..., 2]
    # sRGB D65 -> XYZ
    x = 0.4124564 * r_l + 0.3575761 * g_l + 0.1804375 * b_l
    y = 0.2126729 * r_l + 0.7151522 * g_l + 0.0721750 * b_l
    z = 0.0193339 * r_l + 0.1191920 * g_l + 0.9503041 * b_l

    # D65 reference white
    xr = x / 0.95047
    yr = y / 1.00000
    zr = z / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = _f(xr), _f(yr), _f(zr)
    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return np.stack([l_star, a_star, b_star], axis=-1).astype(np.float32)


def lab_to_rgb_uint8(lab: np.ndarray) -> np.ndarray:
    """Convert CIE L*a*b* array (..., 3) to sRGB uint8 [0..255]."""
    lab_f = np.asarray(lab, dtype=np.float64)
    l_star, a_star, b_star = lab_f[..., 0], lab_f[..., 1], lab_f[..., 2]
    fy = (l_star + 16.0) / 116.0
    fx = a_star / 500.0 + fy
    fz = fy - b_star / 200.0

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    xr = np.where(fx ** 3 > eps, fx ** 3, (116.0 * fx - 16.0) / kappa)
    yr = np.where(l_star > kappa * eps, ((l_star + 16.0) / 116.0) ** 3, l_star / kappa)
    zr = np.where(fz ** 3 > eps, fz ** 3, (116.0 * fz - 16.0) / kappa)

    x = xr * 0.95047
    y = yr * 1.00000
    z = zr * 1.08883

    r_l = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g_l = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b_l = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z

    srgb = linear_to_srgb(np.stack([r_l, g_l, b_l], axis=-1))
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def _strip_light_paper_bg(arr: np.ndarray) -> np.ndarray:
    """Border-seeded BFS background paper strip ONLY for opaque (had_alpha == False) drawings."""
    out = arr.copy()
    h, w, _ = out.shape
    if h < 2 or w < 2:
        return out

    border_rgb = np.concatenate(
        [out[0, :, :3], out[-1, :, :3], out[1:-1, 0, :3], out[1:-1, -1, :3]],
        axis=0,
    ).astype(np.float32)
    br, bg, bb = np.median(border_rgb, axis=0)
    if float(br + bg + bb) < 480.0:
        return out

    rgb_f = out[:, :, :3].astype(np.float32)
    diff = np.abs(rgb_f[:, :, 0] - br) + np.abs(rgb_f[:, :, 1] - bg) + np.abs(rgb_f[:, :, 2] - bb)
    paper_pass = (diff < 52.0) & (out[:, :, 3] >= 48)

    visited = np.zeros((h, w), dtype=bool)
    queue: deque[tuple[int, int]] = deque()
    for x in range(w):
        if paper_pass[0, x] and not visited[0, x]:
            visited[0, x] = True
            queue.append((0, x))
        if paper_pass[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            queue.append((h - 1, x))
    for y in range(1, h - 1):
        if paper_pass[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            queue.append((y, 0))
        if paper_pass[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            queue.append((y, w - 1))

    while queue:
        cy, cx = queue.popleft()
        if cy > 0 and paper_pass[cy - 1, cx] and not visited[cy - 1, cx]:
            visited[cy - 1, cx] = True
            queue.append((cy - 1, cx))
        if cy + 1 < h and paper_pass[cy + 1, cx] and not visited[cy + 1, cx]:
            visited[cy + 1, cx] = True
            queue.append((cy + 1, cx))
        if cx > 0 and paper_pass[cy, cx - 1] and not visited[cy, cx - 1]:
            visited[cy, cx - 1] = True
            queue.append((cy, cx - 1))
        if cx + 1 < w and paper_pass[cy, cx + 1] and not visited[cy, cx + 1]:
            visited[cy, cx + 1] = True
            queue.append((cy, cx + 1))

    out[visited, 3] = 0
    return out


def _morph_close_2d(img: np.ndarray, ksize: int) -> np.ndarray:
    if HAS_CV2 and cv2 is not None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        return cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
    if HAS_SCIPY_NDI and ndi is not None:
        return ndi.grey_closing(img, size=(ksize, ksize))
    pad = ksize // 2
    padded = np.pad(img, pad, mode="edge")
    h, w = img.shape
    dil = np.full((h, w), -np.inf, dtype=img.dtype)
    for dy in range(ksize):
        for dx in range(ksize):
            dil = np.maximum(dil, padded[dy : dy + h, dx : dx + w])
    padded_d = np.pad(dil, pad, mode="edge")
    ero = np.full((h, w), np.inf, dtype=img.dtype)
    for dy in range(ksize):
        for dx in range(ksize):
            ero = np.minimum(ero, padded_d[dy : dy + h, dx : dx + w])
    return ero


def _edt_2d(mask: np.ndarray) -> np.ndarray:
    mask_b = np.asarray(mask, dtype=bool)
    if not np.any(mask_b):
        return np.zeros(mask_b.shape, dtype=np.float32)
    if HAS_SCIPY_NDI and ndi is not None:
        return ndi.distance_transform_edt(mask_b).astype(np.float32)
    if HAS_CV2 and cv2 is not None:
        return cv2.distanceTransform(mask_b.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    # Chamfer 3-4 pure-NumPy fallback
    h, w = mask_b.shape
    dist = np.where(mask_b, 1e6, 0.0).astype(np.float32)
    for y in range(h):
        for x in range(w):
            if not mask_b[y, x]:
                continue
            d = dist[y, x]
            if y > 0:
                d = min(d, dist[y - 1, x] + 1.0)
                if x > 0:
                    d = min(d, dist[y - 1, x - 1] + 1.4142)
                if x + 1 < w:
                    d = min(d, dist[y - 1, x + 1] + 1.4142)
            if x > 0:
                d = min(d, dist[y, x - 1] + 1.0)
            dist[y, x] = d
    for y in range(h - 1, -1, -1):
        for x in range(w - 1, -1, -1):
            if not mask_b[y, x]:
                continue
            d = dist[y, x]
            if y + 1 < h:
                d = min(d, dist[y + 1, x] + 1.0)
                if x > 0:
                    d = min(d, dist[y + 1, x - 1] + 1.4142)
                if x + 1 < w:
                    d = min(d, dist[y + 1, x + 1] + 1.4142)
            if x + 1 < w:
                d = min(d, dist[y, x + 1] + 1.0)
            dist[y, x] = d
    return dist


def _compute_ink_mask_lab(lab: np.ndarray, fg: np.ndarray) -> np.ndarray:
    """Dual-scale black-hat + gradient ink mask M_ink in [0, 1] with solid-dark-interior guard."""
    l_star = lab[:, :, 0].astype(np.float32)
    # Prevent background luminance from leaking into border closing
    l_fg_safe = np.where(fg, l_star, 100.0)
    close5 = _morph_close_2d(l_fg_safe, 5)
    close9 = _morph_close_2d(l_fg_safe, 9)
    b_hat = np.maximum(close5 - l_fg_safe, 0.75 * (close9 - l_fg_safe))

    gx = np.diff(lab, axis=1, prepend=lab[:, :1, :])
    gy = np.diff(lab, axis=0, prepend=lab[:1, :, :])
    grad_lab = np.sqrt(np.sum(gx * gx + gy * gy, axis=-1))

    if HAS_SCIPY_NDI and ndi is not None:
        l_med11 = ndi.median_filter(l_fg_safe, size=11)
    elif HAS_CV2 and cv2 is not None:
        l_med11 = cv2.medianBlur(np.clip(l_fg_safe * 2.55, 0, 255).astype(np.uint8), 11).astype(np.float32) / 2.55
    else:
        l_med11 = close9

    # Solid dark interior guard: dark fills (coat/pants) stay non-ink unless ridge/edge exists
    solid_dark = (l_star < 28.0) & (l_med11 < 28.0)
    dark_stroke = (b_hat > 12.0) | (grad_lab > 18.0)
    ridge_score = np.clip(b_hat / 22.0, 0.0, 1.0)
    edge_score = np.clip((grad_lab - 12.0) / 28.0, 0.0, 1.0)
    raw_ink = np.maximum(ridge_score, 0.75 * edge_score)
    m_ink = np.where(solid_dark & (~dark_stroke), 0.0, raw_ink)

    # Outer 1.5px boundary clamp
    d_fg = _edt_2d(fg)
    m_ink = np.where(fg & (d_fg > 1.5), m_ink, 0.0)
    return np.clip(m_ink, 0.0, 1.0).astype(np.float32)


def _resize_inter_area(arr: np.ndarray, max_dim: int = 384) -> np.ndarray:
    h, w = arr.shape[:2]
    m = max(h, w)
    if m <= max_dim:
        return arr
    scale = float(max_dim) / float(m)
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    if HAS_CV2 and cv2 is not None:
        return cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
    pil_mode = "RGBA" if arr.shape[2] == 4 else "RGB"
    return np.asarray(Image.fromarray(arr, mode=pil_mode).resize((nw, nh), Image.Resampling.BOX), dtype=np.uint8)


def _weighted_lab_kmedoids(
    rgb_samples: np.ndarray,
    lab_samples: np.ndarray,
    max_k: int = 5,
) -> list[dict[str, Any]]:
    """Deterministic CIE L*a*b* weighted K-Medoids over non-ink foreground pixels."""
    n = int(rgb_samples.shape[0])
    if n == 0:
        return []

    # Micro-quantize RGB by step 4 into weighted bins so exact representative colors remain medoids
    q = (rgb_samples // 4).astype(np.int32)
    keys = (q[:, 0] << 16) | (q[:, 1] << 8) | q[:, 2]
    uniq_keys, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)

    # Limit to top 256 weighted micro-bins for O(M^2) PAM speed
    order = np.argsort(-counts, kind="mergesort")
    if order.size > 256:
        order = order[:256]

    n_bins = int(order.size)
    bin_weights = counts[order].astype(np.float64)
    bin_lab = np.zeros((n_bins, 3), dtype=np.float64)
    bin_rgb = np.zeros((n_bins, 3), dtype=np.float64)
    for idx_out, orig_idx in enumerate(order):
        sel = inv == orig_idx
        bin_lab[idx_out] = np.mean(lab_samples[sel], axis=0)
        bin_rgb[idx_out] = np.mean(rgb_samples[sel], axis=0)

    k = min(max_k, n_bins)
    diff = bin_lab[:, None, :] - bin_lab[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))

    # Deterministic K-Medoids++ initialization starting from heaviest bin
    medoids = [0]
    min_d2 = (dist[:, 0] ** 2) * bin_weights
    for _ in range(1, k):
        next_idx = int(np.argmax(min_d2))
        if next_idx in medoids:
            break
        medoids.append(next_idx)
        min_d2 = np.minimum(min_d2, (dist[:, next_idx] ** 2) * bin_weights)

    k_eff = len(medoids)
    med_arr = np.asarray(medoids, dtype=np.int32)

    # PAM-style medoid refinement
    for _ in range(12):
        assign = np.argmin(dist[:, med_arr], axis=1)
        new_med = med_arr.copy()
        for c in range(k_eff):
            members = np.where(assign == c)[0]
            if members.size == 0:
                continue
            sub_d = dist[np.ix_(members, members)]
            sub_w = bin_weights[members]
            costs = sub_d @ sub_w
            new_med[c] = members[int(np.argmin(costs))]
        if np.array_equal(new_med, med_arr):
            break
        med_arr = new_med

    assign = np.argmin(dist[:, med_arr], axis=1)
    total_w = float(np.sum(bin_weights))
    clusters: list[dict[str, Any]] = []
    seen_hex: set[str] = set()
    for c in range(k_eff):
        members = np.where(assign == c)[0]
        w_c = float(np.sum(bin_weights[members])) if members.size > 0 else float(bin_weights[med_arr[c]])
        m_idx = int(med_arr[c])
        r_i, g_i, b_i = [int(np.clip(round(v), 0, 255)) for v in bin_rgb[m_idx]]
        hx = _rgb_to_hex(r_i, g_i, b_i)
        if hx in seen_hex:
            continue
        seen_hex.add(hx)
        clusters.append(
            {
                "hex": hx,
                "rgb": [r_i, g_i, b_i],
                "lab": [round(float(x), 3) for x in bin_lab[m_idx]],
                "weight": round(w_c / max(1.0, total_w), 4),
                "count": int(round(w_c)),
            }
        )
    clusters.sort(key=lambda item: item["weight"], reverse=True)
    return clusters


def extract_style_dna(image: Image.Image) -> dict[str, Any]:
    """Extracts StyleDNA directly matching KÂĞIT frontend StyleDNA schema + v2 CIE Lab medoids."""
    rgba_native = image.convert("RGBA")
    arr_native = np.asarray(rgba_native, dtype=np.uint8)
    nh, nw, _ = arr_native.shape

    a_native = arr_native[:, :, 3]
    border_alpha = np.concatenate(
        [a_native[0, :], a_native[-1, :], a_native[1:-1, 0], a_native[1:-1, -1]],
        axis=0,
    )
    had_alpha = bool(
        (image.mode in ("RGBA", "LA") or "transparency" in image.info)
        and float(np.mean(border_alpha < 128)) > 0.25
    )

    if had_alpha:
        arr_clean = arr_native
        fg_native = a_native > 200
        if int(fg_native.sum()) < 8:
            fg_native = a_native > 16
    else:
        arr_clean = _strip_light_paper_bg(arr_native)
        a_clean = arr_clean[:, :, 3]
        fg_native = a_clean > 200
        if int(fg_native.sum()) < 8:
            fg_native = a_clean > 16

    if int(fg_native.sum()) < 8:
        return {
            "palette": ["#2B2622", "#FAF6EC", "#D99B26", "#FAF3E4", "#4A5568"],
            "inkColor": "#1C1917",
            "accentColor": "#FAF6EC",
            "warmTemp": 0.0,
            "contrast": 0.5,
            "lineWeightPx": 2.4,
            "styleTag": "ink-watercolor",
            "styleDnaV2": {
                "version": 2,
                "hadAlpha": had_alpha,
                "isAchromatic": True,
                "nativeLineWeightPx": 2.4,
                "centroids": [],
            },
        }

    # 1. Native-resolution EDT stroke width (computed BEFORE downscale)
    native_for_edt = arr_clean if max(nh, nw) <= 1024 else _resize_inter_area(arr_clean, 1024)
    edt_scale = float(max(nh, nw)) / float(max(native_for_edt.shape[:2]))
    fg_edt = native_for_edt[:, :, 3] > 200
    if int(fg_edt.sum()) < 8:
        fg_edt = native_for_edt[:, :, 3] > 16
    lab_native = rgb_uint8_to_lab(native_for_edt[:, :, :3])
    m_ink_native = _compute_ink_mask_lab(lab_native, fg_edt)
    ink_bin_native = fg_edt & (m_ink_native >= 0.35)
    if int(ink_bin_native.sum()) >= 4:
        edt_ink = _edt_2d(ink_bin_native)
        ink_radii = edt_ink[ink_bin_native]
        native_line_px = float(np.percentile(ink_radii, 75) * 2.0 * edt_scale)
    else:
        native_line_px = 2.4

    # 2. 384 px INTER_AREA resize + CIE L*a*b* K-Medoids on fg & (M_ink < 0.25)
    arr_384 = _resize_inter_area(arr_clean, 384)
    a_384 = arr_384[:, :, 3]
    fg_384 = a_384 > 200
    if int(fg_384.sum()) < 8:
        fg_384 = a_384 > 16

    rgb_384 = arr_384[:, :, :3]
    lab_384 = rgb_uint8_to_lab(rgb_384)
    m_ink_384 = _compute_ink_mask_lab(lab_384, fg_384)

    fill_mask = fg_384 & (m_ink_384 < 0.25)
    if int(fill_mask.sum()) < 12:
        fill_mask = fg_384 & (m_ink_384 < 0.55)
    if int(fill_mask.sum()) < 8:
        fill_mask = fg_384

    r_f = rgb_384[:, :, 0].astype(np.float32)
    g_f = rgb_384[:, :, 1].astype(np.float32)
    b_f = rgb_384[:, :, 2].astype(np.float32)

    lum = 0.2126 * r_f + 0.7152 * g_f + 0.0722 * b_f
    fg_lum = lum[fg_384]
    contrast = float(min(1.0, np.std(fg_lum) / 88.0))
    warm_temp = float(np.clip(np.mean((r_f[fg_384] - b_f[fg_384]) / 255.0) * 2.2, -1.0, 1.0))

    max_c = np.maximum(np.maximum(r_f, g_f), b_f)
    min_c = np.minimum(np.minimum(r_f, g_f), b_f)
    sat = np.where(max_c > 0, (max_c - min_c) / np.maximum(1.0, max_c), 0.0)
    sat_ratio = float(np.mean(sat[fg_384] > 0.45))
    ink_ratio = float(np.mean((m_ink_384[fg_384] >= 0.35) | (fg_lum < 68.0)))

    gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    edge_ratio = float(np.mean(gx[fg_384] > 55.0))

    clusters = _weighted_lab_kmedoids(rgb_384[fill_mask], lab_384[fill_mask], max_k=5)
    if not clusters:
        med_rgb = np.median(rgb_384[fg_384], axis=0)
        med_lab = rgb_uint8_to_lab(med_rgb[None, :])[0]
        clusters = [
            {
                "hex": _rgb_to_hex(int(med_rgb[0]), int(med_rgb[1]), int(med_rgb[2])),
                "rgb": [int(med_rgb[0]), int(med_rgb[1]), int(med_rgb[2])],
                "lab": [round(float(x), 3) for x in med_lab],
                "weight": 1.0,
                "count": int(fg_384.sum()),
            }
        ]

    palette = [c["hex"] for c in clusters[:5]]
    while len(palette) < 3:
        palette.append(clusters[-1]["hex"] if len(clusters) > 0 else "#1C1917")

    # Ink color from detected ink stroke pixels if available, else darkest foreground cluster
    ink_px_mask = fg_384 & (m_ink_384 >= 0.35)
    if int(ink_px_mask.sum()) >= 8:
        ink_rgb_vals = rgb_384[ink_px_mask]
        ink_l = lab_384[ink_px_mask, 0]
        dark_q = ink_rgb_vals[ink_l <= np.percentile(ink_l, 35) + 1e-3]
        ink_med = np.median(dark_q if dark_q.shape[0] > 0 else ink_rgb_vals, axis=0)
        ink_color = _rgb_to_hex(int(round(ink_med[0])), int(round(ink_med[1])), int(round(ink_med[2])))
        ink_lab = rgb_uint8_to_lab(ink_med[None, :])[0]
    else:
        darkest = min(clusters, key=lambda c: sum(c["rgb"]))
        ink_color = darkest["hex"] if sum(darkest["rgb"]) < 240 else "#1C1917"
        ink_lab = np.asarray(darkest["lab"], dtype=np.float32)

    # Fix :74 #E54D2E hallucination:
    # Achromatic characters (max_sat_diff <= 45) select highest-contrast non-ink fill (#FAF6EC on Baron).
    def _sat_diff(c: dict[str, Any]) -> int:
        cr, cg, cb = c["rgb"]
        return int(max(cr, cg, cb) - min(cr, cg, cb))

    max_sat_diff = max((_sat_diff(c) for c in clusters), default=0)
    is_achromatic = max_sat_diff <= 45

    if not is_achromatic:
        def _sat_score(c: dict[str, Any]) -> float:
            cr, cg, cb = c["rgb"]
            mx = max(cr, cg, cb)
            mn = min(cr, cg, cb)
            s = float(mx - mn) / float(max(1, mx))
            return s * (float(max(1, c["count"])) ** 0.5)

        vibrant = max(clusters, key=_sat_score)
        accent_color = vibrant["hex"]
    else:
        def _contrast_vs_ink(c: dict[str, Any]) -> float:
            c_lab = np.asarray(c["lab"], dtype=np.float32)
            de = float(np.linalg.norm(c_lab - ink_lab))
            # Slight preference for bright clean fills when DeltaE ties
            return de + 0.05 * float(c_lab[0])

        highest_contrast_fill = max(clusters, key=_contrast_vs_ink)
        # Prefer crisp observed fill pixel median in highest-contrast cluster
        accent_color = highest_contrast_fill["hex"]

    style_tag = "ink-watercolor"
    if sat_ratio < 0.08 and ink_ratio > 0.25:
        style_tag = "sketch"
    elif sat_ratio > 0.34 and contrast > 0.55:
        style_tag = "anime-cel"
    elif warm_temp > 0.18 and contrast < 0.65:
        style_tag = "storybook"

    if int(ink_bin_native.sum()) >= 4:
        line_weight = float(np.clip(native_line_px, 1.8, 5.8))
    else:
        line_weight = float(np.clip(2.2 + edge_ratio * 9.0 + ink_ratio * 2.2, 1.8, 5.8))

    return {
        "palette": palette,
        "inkColor": ink_color,
        "accentColor": accent_color,
        "warmTemp": round(warm_temp, 2),
        "contrast": round(contrast, 2),
        "lineWeightPx": round(line_weight, 1),
        "styleTag": style_tag,
        "styleDnaV2": {
            "version": 2,
            "hadAlpha": had_alpha,
            "isAchromatic": is_achromatic,
            "maxSatDiff": int(max_sat_diff),
            "nativeLineWeightPx": round(native_line_px, 2),
            "centroids": clusters,
        },
    }

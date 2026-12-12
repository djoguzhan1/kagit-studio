"""
2.5D Multi-Plane Background Slicer (Disney Multi-Plane Camera Z0..Z5):
- 640x360 smart pixel-level horizon, skyProb & connected-component Z5 vertical pillar extraction (0 sky leak)
- 1280x720 edge-aware guided alpha slicing + Telea/scanline disocclusion inpainting for Z0
- True 2D edge-preserving bilateral depth map & key-light angle estimation
"""

from __future__ import annotations

import base64
from collections import deque
import io
from typing import Any

import numpy as np
from PIL import Image

from .character_decomposer import detect_hardware_capabilities

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


def _img_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _smoothstep(e0: float, e1: float, x: np.ndarray | float) -> np.ndarray | float:
    span = max(1e-5, float(e1 - e0))
    t = np.clip((x - e0) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _estimate_key_light_angle(rgb: np.ndarray) -> int:
    h, w, _ = rgb.shape
    upper = rgb[: max(4, int(h * 0.45)), :, :].astype(np.float32)
    lum = (0.299 * upper[:, :, 0] + 0.587 * upper[:, :, 1] + 0.114 * upper[:, :, 2]) / 255.0
    weights = lum ** 3
    total = float(weights.sum())
    if total < 1e-5:
        return 20
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    bias_x = float((weights * xs).sum() / total)
    return int(round(np.clip(bias_x * 70.0, -75.0, 75.0)))


def _guided_alpha_upsample(
    guide_rgb_u8: np.ndarray,
    mask_small: np.ndarray,
    target_w: int,
    target_h: int,
    r: int = 6,
    eps: float = 0.008,
) -> np.ndarray:
    """Edge-aware box guided filter upsampling of a [0..1] plane alpha mask to target_w x target_h."""
    if HAS_CV2:
        p = cv2.resize(mask_small.astype(np.float32), (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        guide_gray = cv2.cvtColor(guide_rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        ksize = (2 * r + 1, 2 * r + 1)
        mean_I = cv2.boxFilter(guide_gray, cv2.CV_32F, ksize)
        mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize)
        mean_Ip = cv2.boxFilter(guide_gray * p, cv2.CV_32F, ksize)
        cov_Ip = mean_Ip - mean_I * mean_p
        mean_II = cv2.boxFilter(guide_gray * guide_gray, cv2.CV_32F, ksize)
        var_I = mean_II - mean_I * mean_I
        a = cov_Ip / (var_I + eps)
        b = mean_p - a * mean_I
        mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
        mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
        q = mean_a * guide_gray + mean_b
        return np.clip(q, 0.0, 1.0)

    mask_u8 = np.clip(mask_small * 255.0, 0, 255).astype(np.uint8)
    up = Image.fromarray(mask_u8, mode="L").resize((target_w, target_h), Image.Resampling.BILINEAR)
    return np.asarray(up, dtype=np.float32) / 255.0


def _inpaint_z0_disocclusion(src_rgb: np.ndarray, z5_alpha_full: np.ndarray) -> np.ndarray:
    """Fills disoccluded pixels behind Z5 foreground pillars via Telea inpainting or scanline extension."""
    hole_mask = (z5_alpha_full > 0.12).astype(np.uint8)
    if not np.any(hole_mask):
        return src_rgb.copy()

    if HAS_CV2:
        dilated = cv2.dilate(hole_mask, np.ones((7, 7), np.uint8), iterations=1)
        bgr = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2BGR)
        inpainted_bgr = cv2.inpaint(bgr, dilated * 255, 5, cv2.INPAINT_TELEA)
        return cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)

    # Scanline neighbor-pixel extension fallback
    out = src_rgb.copy()
    h, w, _ = out.shape
    dil = np.zeros_like(hole_mask)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            y0 = max(0, dy)
            y1 = h + min(0, dy)
            x0 = max(0, dx)
            x1 = w + min(0, dx)
            dil[y0:y1, x0:x1] |= hole_mask[y0 - dy : y1 - dy, x0 - dx : x1 - dx]

    for y in range(h):
        x = 0
        row_mask = dil[y]
        while x < w:
            if not row_mask[x]:
                x += 1
                continue
            sx = x
            while x < w and row_mask[x]:
                x += 1
            ex = x - 1
            has_l = sx > 0
            has_r = ex + 1 < w
            if has_l and has_r:
                span = max(1, ex - sx + 2)
                l_col = out[y, sx - 1].astype(np.float32)
                r_col = out[y, ex + 1].astype(np.float32)
                ts = (np.arange(sx, ex + 1, dtype=np.float32) - sx + 1.0) / float(span)
                out[y, sx : ex + 1] = np.clip(
                    l_col[None, :] * (1.0 - ts[:, None]) + r_col[None, :] * ts[:, None],
                    0,
                    255,
                ).astype(np.uint8)
            elif has_l:
                out[y, sx : ex + 1] = out[y, sx - 1]
            elif has_r:
                out[y, sx : ex + 1] = out[y, ex + 1]
    return out


def analyze_smart_background_640x360(
    rgb_640: np.ndarray,
    hint_horizon_y: float = 0.56,
) -> dict[str, Any]:
    """
    Smart 640x360 scene analysis:
      - Horizon detection via Sobel horizontal energy + vertical color step
      - Sky/backdrop probability modeling (color affinity + gradient flatness)
      - Connected-component Z5 vertical pillar extraction (zero sky foreground leak)
      - 2D edge-preserving bilateral depth field
    """
    ah, aw, _ = rgb_640.shape
    n_pix = aw * ah
    rgb_f = rgb_640.astype(np.float32) / 255.0
    lum = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]

    # 1. Sobel X / Y gradients
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[1:-1, 1:-1] = np.abs(
        -lum[:-2, :-2] + lum[:-2, 2:]
        - 2.0 * lum[1:-1, :-2] + 2.0 * lum[1:-1, 2:]
        - lum[2:, :-2] + lum[2:, 2:]
    ) * 0.25
    gy[1:-1, 1:-1] = np.abs(
        -lum[:-2, :-2] - 2.0 * lum[:-2, 1:-1] - lum[:-2, 2:]
        + lum[2:, :-2] + 2.0 * lum[2:, 1:-1] + lum[2:, 2:]
    ) * 0.25
    grad_mag = np.minimum(1.0, np.hypot(gx, gy))

    # 2. Real horizon detection
    y_min = max(2, int(ah * 0.24))
    y_max = min(ah - 3, int(ah * 0.78))
    row_scores = np.zeros(ah, dtype=np.float32)
    for y in range(y_min, y_max + 1):
        y_a = max(0, y - 3)
        y_b = min(ah - 1, y + 3)
        horiz_dom = gy[y, 2:-2] / (gx[y, 2:-2] + 0.035)
        color_step = np.mean(np.abs(rgb_f[y_a, 2:-2] - rgb_f[y_b, 2:-2]), axis=1)
        row_energy = gy[y, 2:-2] * np.minimum(2.2, 0.5 + horiz_dom * 0.5) + color_step * 0.45
        row_scores[y] = float(np.mean(row_energy))

    detected_horizon = float(np.clip(hint_horizon_y, 0.30, 0.74))
    if float(row_scores.max()) > 0.028:
        best_score = -1.0
        best_row = int(round(detected_horizon * ah))
        for y in range(y_min, y_max + 1):
            sm = (
                row_scores[max(y_min, y - 2)]
                + 2.0 * row_scores[max(y_min, y - 1)]
                + 3.0 * row_scores[y]
                + 2.0 * row_scores[min(y_max, y + 1)]
                + row_scores[min(y_max, y + 2)]
            ) / 9.0
            norm_y = y / float(ah)
            prior = 1.0 - min(0.32, abs(norm_y - hint_horizon_y) * 0.65)
            tot = sm * prior
            if tot > best_score:
                best_score = tot
                best_row = y
        detected_horizon = float(np.clip(best_row / float(ah), 0.28, 0.75))

    yh_row = int(round(detected_horizon * ah))

    # 3. Upper Sky / Backdrop Color Distribution
    sky_rows = max(4, int(yh_row * 0.34))
    upper_flat = grad_mag[:sky_rows, :] <= 0.25
    if int(upper_flat.sum()) > 16:
        sky_samples = rgb_f[:sky_rows, :][upper_flat]
    else:
        sky_samples = rgb_f[:sky_rows, :].reshape(-1, 3)

    mean_rgb = np.mean(sky_samples, axis=0)
    std_rgb = np.maximum(0.065, np.std(sky_samples, axis=0) * 1.6)

    v_norm = np.linspace(0.0, 1.0, ah, dtype=np.float32)[:, None]
    sky_prior = 1.0 - _smoothstep(detected_horizon - 0.08, detected_horizon + 0.14, v_norm)
    d2 = np.sum(((rgb_f - mean_rgb[None, None, :]) / std_rgb[None, None, :]) ** 2, axis=2)
    color_aff = np.exp(-0.22 * d2)
    flat_aff = np.exp(-2.8 * grad_mag)
    sky_prob = np.clip(color_aff * flat_aff * (0.25 + 0.75 * sky_prior), 0.0, 1.0).astype(np.float32)

    # 4. Foreground occluder candidate mask -> Connected-component vertical pillars
    rgb_dist_from_sky = np.linalg.norm(rgb_f - mean_rgb[None, None, :], axis=2)
    row_mean_lum = np.mean(lum, axis=1, keepdims=True)
    row_contrast = np.abs(lum - row_mean_lum)
    sky_bright = float(np.sum(mean_rgb)) > 1.05

    fg_candidate = (
        (sky_prob < 0.28)
        & (rgb_dist_from_sky > 0.14)
        & ((row_contrast > 0.13) | ((lum < 0.22) & sky_bright))
    ).astype(np.uint8)

    bottom_anchor_row = int(ah * 0.88)
    horizon_cross_row = max(2, int(yh_row - ah * 0.08))
    min_area = max(12, int(n_pix * 0.004))
    max_area = int(n_pix * 0.24)
    max_span_w = int(aw * 0.28)

    z5_raw = np.zeros((ah, aw), dtype=np.float32)

    if HAS_CV2:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_candidate, connectivity=4)
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
            y0 = int(stats[lbl, cv2.CC_STAT_TOP])
            span_w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            span_h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            max_y = y0 + span_h - 1
            if max_y < bottom_anchor_row or y0 > horizon_cross_row or span_w > max_span_w:
                continue
            if (span_h / max(1.0, float(span_w))) < 1.35:
                continue
            comp_mask = labels == lbl
            eroded = cv2.erode(comp_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
            border = comp_mask & (~eroded)
            mean_bgx = float(np.mean(gx[border])) if np.any(border) else 0.0
            if mean_bgx >= 0.045:
                z5_raw[(comp_mask) & (sky_prob < 0.25)] = 1.0
    else:
        visited = np.zeros((ah, aw), dtype=bool)
        for sy, sx in zip(*np.where(fg_candidate > 0)):
            if visited[sy, sx]:
                continue
            visited[sy, sx] = True
            q: deque[tuple[int, int]] = deque([(int(sy), int(sx))])
            comp: list[tuple[int, int]] = []
            min_x = aw
            max_x = 0
            min_y = ah
            max_y = 0
            bgx_sum = 0.0
            bgx_cnt = 0
            while q:
                cy, cx = q.popleft()
                comp.append((cy, cx))
                if cx < min_x:
                    min_x = cx
                if cx > max_x:
                    max_x = cx
                if cy < min_y:
                    min_y = cy
                if cy > max_y:
                    max_y = cy
                is_border = False
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < ah and 0 <= nx < aw:
                        if fg_candidate[ny, nx] == 0:
                            is_border = True
                        elif not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
                if is_border:
                    bgx_sum += float(gx[cy, cx])
                    bgx_cnt += 1
            area = len(comp)
            span_w = max_x - min_x + 1
            span_h = max_y - min_y + 1
            mean_bgx = bgx_sum / float(max(1, bgx_cnt))
            if (
                min_area <= area <= max_area
                and max_y >= bottom_anchor_row
                and min_y <= horizon_cross_row
                and span_w <= max_span_w
                and (span_h / max(1.0, float(span_w))) >= 1.35
                and mean_bgx >= 0.045
            ):
                for cy, cx in comp:
                    if sky_prob[cy, cx] < 0.25:
                        z5_raw[cy, cx] = 1.0

    # Soft 1px feather while guaranteeing skyProb > 0.35 has 0 alpha
    if HAS_CV2:
        z5_soft = cv2.GaussianBlur(z5_raw, (3, 3), 0.8)
    else:
        z5_soft = z5_raw.copy()
        z5_soft[1:-1, 1:-1] = (
            4.0 * z5_raw[1:-1, 1:-1]
            + z5_raw[:-2, 1:-1]
            + z5_raw[2:, 1:-1]
            + z5_raw[1:-1, :-2]
            + z5_raw[1:-1, 2:]
        ) / 8.0
    z5_alpha = np.where((sky_prob > 0.35) | (z5_soft < 0.08), 0.0, np.clip(z5_soft, 0.0, 1.0)).astype(np.float32)

    # 5. 2D Edge/Color/Position-Driven Continuous Depth Field
    edge_tex = np.minimum(1.0, grad_mag * 2.4)
    ys = np.arange(ah, dtype=np.float32)[:, None]
    g_frac = np.clip((ys - float(yh_row)) / float(max(1, ah - 1 - yh_row)), 0.0, 1.0)
    ground_base = 0.44 + 0.48 * np.power(g_frac, 0.85)
    d_ground = ground_base * (1.0 - sky_prob * 0.55) + 0.08 * sky_prob + edge_tex * 0.06

    u_frac = np.clip(ys / float(max(1, yh_row)), 0.0, 1.0)
    sky_depth = 0.04 + 0.09 * u_frac
    dark_mass = np.clip((0.65 - lum) * 0.55, 0.0, 1.0)
    struct_depth = 0.24 + 0.22 * u_frac + 0.14 * edge_tex + 0.08 * dark_mass
    d_sky = sky_depth * sky_prob + struct_depth * (1.0 - sky_prob)

    raw_depth = np.where(ys >= float(yh_row), d_ground, d_sky)
    raw_depth = np.where(z5_alpha > 0.01, np.maximum(raw_depth, 0.92 * z5_alpha + 0.06), raw_depth)
    raw_depth = np.clip(raw_depth, 0.0, 1.0).astype(np.float32)

    if HAS_CV2:
        depth_field = cv2.bilateralFilter(raw_depth, d=5, sigmaColor=0.12, sigmaSpace=2.5)
    else:
        depth_field = raw_depth

    return {
        "horizon_y": round(detected_horizon, 3),
        "sky_prob": sky_prob,
        "z5_alpha": z5_alpha,
        "depth_field": np.clip(depth_field, 0.0, 1.0),
    }


def decompose_background(image: Image.Image, horizon_y: float = 0.56) -> dict[str, Any]:
    """Produces 5 parallax planes (z0, z1, z2, z3, z5) + 2D depth map + light vector."""
    caps = detect_hardware_capabilities()
    hint_horizon = float(np.clip(horizon_y, 0.28, 0.75))
    w, h = 1280, 720
    src_rgba = image.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
    src_arr = np.asarray(src_rgba, dtype=np.uint8)
    src_rgb = src_arr[:, :, :3]
    light_angle = _estimate_key_light_angle(src_rgb)

    # Smart 640x360 analysis
    aw, ah = 640, 360
    ana_rgb = np.asarray(src_rgba.convert("RGB").resize((aw, ah), Image.Resampling.BILINEAR), dtype=np.uint8)
    analysis = analyze_smart_background_640x360(ana_rgb, hint_horizon_y=hint_horizon)
    resolved_horizon = float(analysis["horizon_y"])
    sky_prob = analysis["sky_prob"]
    z5_small = analysis["z5_alpha"]
    depth_small = analysis["depth_field"]

    v_norm_small = np.linspace(0.0, 1.0, ah, dtype=np.float32)[:, None]

    # Z1: Distant Horizon Structures (0.24x)
    z1_small = (
        _smoothstep(0.12, 0.22, depth_small)
        * (1.0 - _smoothstep(0.40, 0.54, depth_small))
        * (1.0 - _smoothstep(resolved_horizon + 0.06, resolved_horizon + 0.18, v_norm_small))
        * (1.0 - sky_prob * 0.75)
    )
    z1_small = np.where(z5_small > 0.25, 0.0, z1_small).astype(np.float32)

    # Z2: Midground Architecture / Foliage (0.58x)
    z2_small = (
        _smoothstep(0.30, 0.42, depth_small)
        * (1.0 - _smoothstep(0.60, 0.74, depth_small))
        * (1.0 - sky_prob * 0.90)
    )
    z2_small = np.where(z5_small > 0.35, 0.0, z2_small).astype(np.float32)

    # Z3: Perspective Walkable Ground Plane (1.0x)
    ground_ramp = _smoothstep(resolved_horizon - 0.035, resolved_horizon + 0.055, v_norm_small)
    d_ramp = _smoothstep(0.38, 0.50, depth_small)
    z3_small = np.maximum(ground_ramp * (1.0 - sky_prob * 0.85), d_ramp * ground_ramp)
    z3_small = np.where(z5_small > 0.45, 0.0, z3_small).astype(np.float32)

    # Guided upsampling to 1280x720
    sky_prob_full = np.asarray(
        Image.fromarray(np.clip(sky_prob * 255.0, 0, 255).astype(np.uint8), mode="L").resize(
            (w, h), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0

    z1_alpha = _guided_alpha_upsample(src_rgb, z1_small, w, h)
    z2_alpha = _guided_alpha_upsample(src_rgb, z2_small, w, h)
    z3_alpha = _guided_alpha_upsample(src_rgb, z3_small, w, h)
    z5_alpha = _guided_alpha_upsample(src_rgb, z5_small, w, h)
    # Guarantee zero sky foreground leakage on full-res Z5
    z5_alpha[sky_prob_full > 0.35] = 0.0

    def _apply_alpha_layer(alpha_f: np.ndarray) -> Image.Image:
        out = src_arr.copy()
        out[:, :, 3] = np.clip(out[:, :, 3].astype(np.float32) * np.clip(alpha_f, 0.0, 1.0), 0, 255).astype(np.uint8)
        return Image.fromarray(out, mode="RGBA")

    # Z0: Disocclusion-inpainted seamless backdrop behind Z5 pillars
    z0_rgb = _inpaint_z0_disocclusion(src_rgb, z5_alpha)
    z0_arr = np.dstack([z0_rgb, src_arr[:, :, 3]])
    z0_img = Image.fromarray(z0_arr, mode="RGBA")
    z1_img = _apply_alpha_layer(z1_alpha)
    z2_img = _apply_alpha_layer(z2_alpha)
    z3_img = _apply_alpha_layer(z3_alpha)
    z5_img = _apply_alpha_layer(z5_alpha)

    # True 2D edge-preserving Depth Map preview (256x144)
    dw, dh = 256, 144
    depth_u8 = np.clip(depth_small * 255.0, 8, 252).astype(np.uint8)
    depth_small_img = Image.fromarray(depth_u8, mode="L").resize((dw, dh), Image.Resampling.BILINEAR)
    depth_img = depth_small_img.convert("RGB")

    source_engine = "cloud-gpu" if caps.get("mode") == "cloud-gpu" else "local-cv"

    planes = [
        {"z_layer": "z0", "label": "Z0 Gökyüzü", "parallax": 0.06, "png_b64": _img_to_b64_png(z0_img)},
        {"z_layer": "z1", "label": "Z1 Uzak Ufuk", "parallax": 0.24, "png_b64": _img_to_b64_png(z1_img)},
        {"z_layer": "z2", "label": "Z2 Orta Plan", "parallax": 0.58, "png_b64": _img_to_b64_png(z2_img)},
        {"z_layer": "z3", "label": "Z3 Zemin", "parallax": 1.00, "png_b64": _img_to_b64_png(z3_img)},
        {"z_layer": "z5", "label": "Z5 Ön Plan", "parallax": 1.38, "png_b64": _img_to_b64_png(z5_img)},
    ]

    return {
        "source_engine": source_engine,
        "device": caps["device"],
        "horizon_y": round(resolved_horizon, 3),
        "light_angle_deg": light_angle,
        "depth_png_b64": _img_to_b64_png(depth_img),
        "planes": planes,
    }

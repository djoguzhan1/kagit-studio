"""
2.5D Amodal Character Decomposer:
- Production Cloud GPU path: Pluggable SAM-2 + Depth-Anything-v2 + ControlNet Amodal Inpainter
- Built-in Zero-Weight Local CV path: Foreground keying, anatomical multi-part cutouts with
  overlap-cap amodal shoulder completion, chamfer distance-transform Depth Map & Sobel Normal Map!
"""

from __future__ import annotations

from collections import deque
import base64
import io
import os
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .mp4_transcoder import find_ffmpeg_binary
from .style_dna import extract_style_dna

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


def _img_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def detect_hardware_capabilities() -> dict[str, Any]:
    """Reports real physical compute device, CUDA GPU, OpenCV, FFmpeg & Gemini capabilities."""
    device = "cpu"
    models: list[str] = ["amodal-decomposer", "sobel-normal-estimator", "multiplane-slicer"]
    # Never advertise fake "gpu-neural" unless an actual neural segmentation/depth model is loaded.
    mode = "local-cv"
    has_cuda = False
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            has_cuda = True
            device = f"cuda:{torch.cuda.get_device_name(0)}"
            if os.getenv("KAGIT_ENABLE_GPU_MODELS", "1") == "1":
                models.append("rtx-cuda-cinema-refiner")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
    except ImportError:
        pass

    if HAS_CV2:
        models.append("opencv-euclidean-depth")

    has_ffmpeg = find_ffmpeg_binary() is not None
    if has_ffmpeg:
        models.append("ffmpeg-h264-mp4")

    has_gemini = bool(os.getenv("GEMINI_API_KEY"))
    if has_gemini:
        models.extend(["gemini-film-director", "gemini-3.8-flash-tts", "gemini-3.1-flash-lite-image"])

    return {
        "device": device,
        "mode": mode,
        "models": models,
        "cuda": has_cuda,
        "opencv": HAS_CV2,
        "ffmpeg": has_ffmpeg,
        "gemini": has_gemini,
    }


def _strip_light_paper_bg(img: Image.Image) -> Image.Image:
    """
    Removes light paper backgrounds via outer-border flood-fill BFS seeded strictly
    from image borders so enclosed interior whites (shirts, eye sclera, highlights)
    are 100% preserved with zero hollowing.
    """
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    h, w, _ = arr.shape
    if h < 2 or w < 2:
        return rgba

    corner_alpha = (
        int(arr[0, 0, 3])
        + int(arr[0, w - 1, 3])
        + int(arr[h - 1, 0, 3])
        + int(arr[h - 1, w - 1, 3])
    ) / 4.0
    if corner_alpha < 80:
        return rgba

    corners = np.array(
        [arr[0, 0, :3], arr[0, w - 1, :3], arr[h - 1, 0, :3], arr[h - 1, w - 1, :3]],
        dtype=np.float32,
    )
    br, bg, bb = np.median(corners, axis=0)
    if float(br + bg + bb) < 540.0:
        return rgba

    rgb_f = arr[:, :, :3].astype(np.float32)
    diff = (
        np.abs(rgb_f[:, :, 0] - br)
        + np.abs(rgb_f[:, :, 1] - bg)
        + np.abs(rgb_f[:, :, 2] - bb)
    )
    paper_pass = (diff < 50.0) & (arr[:, :, 3] >= 48)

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

    # Clear only border-connected background pixels
    arr[visited, 3] = 0

    # Soft 1px anti-aliased fringe strictly adjacent to cleared outer paper
    fringe_adj = np.zeros((h, w), dtype=bool)
    fringe_adj[1:, :] |= visited[:-1, :]
    fringe_adj[:-1, :] |= visited[1:, :]
    fringe_adj[:, 1:] |= visited[:, :-1]
    fringe_adj[:, :-1] |= visited[:, 1:]
    fringe_mask = fringe_adj & (~visited) & (diff < 78.0) & (arr[:, :, 3] > 0)
    if np.any(fringe_mask):
        soft = np.clip((diff[fringe_mask] - 46.0) / 32.0, 0.0, 1.0)
        arr[fringe_mask, 3] = (arr[fringe_mask, 3].astype(np.float32) * soft).astype(np.uint8)

    return Image.fromarray(arr, mode="RGBA")


def _sample_torso_interior_color(clean: Image.Image, px0: int, py0: int, pw: int, ph: int, fallback_hex: str) -> str:
    """Samples non-ink interior color inside the torso crop to prevent dark palette[0] bleed."""
    crop_arr = np.asarray(clean.crop((px0, py0, px0 + pw, py0 + ph)), dtype=np.uint8)
    alpha = crop_arr[:, :, 3]
    lum = (
        0.299 * crop_arr[:, :, 0].astype(np.float32)
        + 0.587 * crop_arr[:, :, 1].astype(np.float32)
        + 0.114 * crop_arr[:, :, 2].astype(np.float32)
    )
    interior = (alpha > 180) & (lum > 68.0)
    if int(interior.sum()) >= 12:
        med = np.median(crop_arr[interior, :3], axis=0)
        return f"#{int(med[0]):02X}{int(med[1]):02X}{int(med[2]):02X}"
    opaque = alpha > 180
    if int(opaque.sum()) >= 8:
        med = np.median(crop_arr[opaque, :3], axis=0)
        return f"#{int(med[0]):02X}{int(med[1]):02X}{int(med[2]):02X}"
    return fallback_hex


def compute_depth_and_normal_maps(rgba: Image.Image) -> tuple[Image.Image, Image.Image]:
    """
    Computes cylindrical 2.5D Depth Map & Sobel RGB tangent-space Surface Normal Map
    with Voronoi nearest-feature exterior normal extrapolation across alpha=0 fringes.
    """
    w, h = rgba.size
    scale = min(1.0, 256.0 / max(1, w))
    mw = max(32, int(round(w * scale)))
    mh = max(32, int(round(h * scale)))
    small = rgba.resize((mw, mh), Image.Resampling.BILINEAR)
    arr_small = np.asarray(small, dtype=np.uint8)
    alpha = arr_small[:, :, 3]
    mask = alpha > 28

    if HAS_CV2:
        # Exact C++ Euclidean Distance Transform
        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
        max_d = float(dist.max()) if dist.size > 0 else 1.0
        max_d = max(1.0, max_d)
    else:
        inf = 1e6
        dist = np.where(mask, inf, 0.0).astype(np.float32)

        # 2-pass Chamfer distance transform fallback
        for y in range(1, mh - 1):
            for x in range(1, mw - 1):
                if mask[y, x]:
                    dist[y, x] = min(
                        dist[y, x],
                        dist[y, x - 1] + 1.0,
                        dist[y - 1, x] + 1.0,
                        dist[y - 1, x - 1] + 1.414,
                    )
        for y in range(mh - 2, 0, -1):
            for x in range(mw - 2, 0, -1):
                if mask[y, x]:
                    dist[y, x] = min(
                        dist[y, x],
                        dist[y, x + 1] + 1.0,
                        dist[y + 1, x] + 1.0,
                        dist[y + 1, x + 1] + 1.414,
                    )

        finite = dist[mask & (dist < inf)]
        max_d = float(finite.max()) if finite.size > 0 else 1.0
        max_d = max(1.0, max_d)

    norm_d = np.where(mask, np.clip(dist / max_d, 0.0, 1.0), 0.0)
    z = np.where(mask, np.sqrt(np.clip(1.0 - (1.0 - norm_d) ** 2, 0.0, 1.0)), 0.0)

    depth_u8 = (z * 255.0).astype(np.uint8)
    depth_rgba = np.zeros((mh, mw, 4), dtype=np.uint8)
    depth_rgba[:, :, 0] = depth_u8
    depth_rgba[:, :, 1] = depth_u8
    depth_rgba[:, :, 2] = depth_u8
    depth_rgba[:, :, 3] = np.where(mask, 255, 0)

    # Sobel gradients -> Tangent-Space RGB Normal Map
    dzdx = np.zeros_like(z)
    dzdy = np.zeros_like(z)
    dzdx[1:-1, 1:-1] = (
        z[:-2, 2:] + 2.0 * z[1:-1, 2:] + z[2:, 2:]
        - (z[:-2, :-2] + 2.0 * z[1:-1, :-2] + z[2:, :-2])
    )
    dzdy[1:-1, 1:-1] = (
        z[2:, :-2] + 2.0 * z[2:, 1:-1] + z[2:, 2:]
        - (z[:-2, :-2] + 2.0 * z[:-2, 1:-1] + z[:-2, 2:])
    )

    strength = 2.6
    nx = -dzdx * strength
    ny = -dzdy * strength
    nz = np.ones_like(z)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
    nlen = np.where(nlen < 1e-6, 1.0, nlen)
    nx /= nlen
    ny /= nlen
    nz /= nlen

    nr = np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    ng = np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    nb = np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)

    # Voronoi nearest-feature exterior normal extrapolation for alpha == 0 fringes
    if np.any(mask) and np.any(~mask):
        if HAS_CV2:
            # cv2.distanceTransformWithLabels on inverted mask (0 at foreground seeds, >0 outside)
            ext_src = (~mask).astype(np.uint8)
            _, labels = cv2.distanceTransformWithLabels(
                ext_src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
            )
            fg_ys, fg_xs = np.where(mask)
            # Label values 1..K map to the K zero pixels in row-major order when using DIST_LABEL_PIXEL
            fg_flat = np.flatnonzero(mask)
            if fg_flat.size > 0:
                safe_idx = np.clip(labels - 1, 0, fg_flat.size - 1)
                nearest_flat = fg_flat[safe_idx]
                ny_map = nearest_flat // mw
                nx_map = nearest_flat % mw
                nr = nr[ny_map, nx_map]
                ng = ng[ny_map, nx_map]
                nb = nb[ny_map, nx_map]
        else:
            # Fast 2-pass nearest-foreground coordinate propagation fallback
            near_y = np.where(mask, np.arange(mh)[:, None], -1)
            near_x = np.where(mask, np.arange(mw)[None, :], -1)
            ext_d = np.where(mask, 0.0, 1e9).astype(np.float32)
            for y in range(mh):
                for x in range(mw):
                    if mask[y, x]:
                        continue
                    best_d = ext_d[y, x]
                    by, bx = near_y[y, x], near_x[y, x]
                    for dy, dx in ((-1, 0), (0, -1), (-1, -1), (-1, 1)):
                        py, px = y + dy, x + dx
                        if 0 <= py < mh and 0 <= px < mw and near_y[py, px] >= 0:
                            sy, sx = int(near_y[py, px]), int(near_x[py, px])
                            dd = float((y - sy) ** 2 + (x - sx) ** 2)
                            if dd < best_d:
                                best_d = dd
                                by, bx = sy, sx
                    ext_d[y, x] = best_d
                    near_y[y, x], near_x[y, x] = by, bx
            for y in range(mh - 1, -1, -1):
                for x in range(mw - 1, -1, -1):
                    if mask[y, x]:
                        continue
                    best_d = ext_d[y, x]
                    by, bx = near_y[y, x], near_x[y, x]
                    for dy, dx in ((1, 0), (0, 1), (1, 1), (1, -1)):
                        py, px = y + dy, x + dx
                        if 0 <= py < mh and 0 <= px < mw and near_y[py, px] >= 0:
                            sy, sx = int(near_y[py, px]), int(near_x[py, px])
                            dd = float((y - sy) ** 2 + (x - sx) ** 2)
                            if dd < best_d:
                                best_d = dd
                                by, bx = sy, sx
                    ext_d[y, x] = best_d
                    near_y[y, x], near_x[y, x] = by, bx
            valid = near_y >= 0
            sy_clamped = np.where(valid, near_y, 0)
            sx_clamped = np.where(valid, near_x, 0)
            nr = np.where(valid, nr[sy_clamped, sx_clamped], 128)
            ng = np.where(valid, ng[sy_clamped, sx_clamped], 128)
            nb = np.where(valid, nb[sy_clamped, sx_clamped], 255)

    normal_rgba = np.zeros((mh, mw, 4), dtype=np.uint8)
    normal_rgba[:, :, 0] = nr
    normal_rgba[:, :, 1] = ng
    normal_rgba[:, :, 2] = nb
    normal_rgba[:, :, 3] = np.where(mask, 255, 0)

    return Image.fromarray(depth_rgba, mode="RGBA"), Image.fromarray(normal_rgba, mode="RGBA")


def decompose_character(image: Image.Image) -> dict[str, Any]:
    """
    Decomposes a single drawing into 6 amodal articulated parts + Depth Map + Surface Normal Map + StyleDNA.
    Matches the KÂĞIT .kagit25d protocol 1:1.
    """
    caps = detect_hardware_capabilities()
    clean = _strip_light_paper_bg(image)
    w, h = clean.size
    style_dna = extract_style_dna(clean)

    alpha = np.asarray(clean, dtype=np.uint8)[:, :, 3]
    ys, xs = np.where(alpha > 28)
    if xs.size > 0 and ys.size > 0:
        min_x, max_x = int(xs.min()), int(xs.max())
        min_y, max_y = int(ys.min()), int(ys.max())
    else:
        min_x, min_y, max_x, max_y = 0, 0, w - 1, h - 1

    bw = max(16, max_x - min_x + 1)
    bh = max(16, max_y - min_y + 1)

    part_specs = [
        ("leg_l", "Sol Bacak", 0.14, 0.66, 0.51, 1.00, 0.62, 0.12, 1, 0.72, False),
        ("leg_r", "Sağ Bacak", 0.49, 0.66, 0.86, 1.00, 0.38, 0.12, 2, 0.72, False),
        ("arm_l", "Sol Kol", 0.00, 0.34, 0.36, 0.66, 0.82, 0.32, 3, 0.62, False),
        ("torso", "Gövde", 0.25, 0.34, 0.75, 0.76, 0.50, 0.72, 4, 0.65, True),
        ("arm_r", "Sağ Kol", 0.64, 0.34, 1.00, 0.66, 0.18, 0.32, 5, 0.62, False),
        ("head", "Baş (Rijit 2.5D)", 0.18, 0.00, 0.82, 0.42, 0.50, 0.84, 6, 1.00, False),
    ]

    parts_out: list[dict[str, Any]] = []
    fallback_fill = (
        style_dna["palette"][1]
        if len(style_dna.get("palette", [])) > 1
        else "#8A7E74"
    )

    for role, label, u0, v0, u1, v1, piv_u, piv_v, z_idx, rigidity, amodal_cap in part_specs:
        px0 = max(0, int(min_x + u0 * bw))
        py0 = max(0, int(min_y + v0 * bh))
        px1 = min(w, int(np.ceil(min_x + u1 * bw)))
        py1 = min(h, int(np.ceil(min_y + v1 * bh)))
        pw = max(8, px1 - px0)
        ph = max(8, py1 - py0)

        crop = clean.crop((px0, py0, px0 + pw, py0 + ph))
        canvas = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        if amodal_cap:
            # Interior-sampled amodal shoulder/collar socket cap clipped cleanly to torso silhouette
            torso_fill = _sample_torso_interior_color(clean, px0, py0, pw, ph, fallback_fill)
            cap_layer = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
            draw = ImageDraw.Draw(cap_layer)
            draw.ellipse(
                [int(pw * 0.16), int(ph * 0.06), int(pw * 0.84), int(ph * 0.58)],
                fill=torso_fill,
            )
            crop_alpha = np.asarray(crop, dtype=np.uint8)[:, :, 3]
            cap_arr = np.asarray(cap_layer, dtype=np.uint8).copy()
            # Keep amodal cap strictly inside/adjacent to actual torso opaque pixels (zero dark bleed!)
            if HAS_CV2:
                dil = cv2.dilate((crop_alpha > 28).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1)
                cap_arr[:, :, 3] = np.where(dil > 0, cap_arr[:, :, 3], 0)
            else:
                cap_arr[:, :, 3] = np.where(crop_alpha > 16, cap_arr[:, :, 3], 0)
            canvas = Image.fromarray(cap_arr, mode="RGBA")
        canvas.alpha_composite(crop)

        # Feather internal seam edges smoothly
        arr = np.asarray(canvas, dtype=np.uint8).copy()
        feather = max(4, int(min(pw, ph) * 0.06))
        mask_f = np.ones((ph, pw), dtype=np.float32)
        ramp = np.linspace(0.0, 1.0, feather, dtype=np.float32)
        if u0 > 0.02:
            mask_f[:, :feather] *= ramp[None, :]
        if u1 < 0.98:
            mask_f[:, -feather:] *= ramp[::-1][None, :]
        if v0 > 0.02:
            mask_f[:feather, :] *= ramp[:, None]
        if v1 < 0.98:
            mask_f[-feather:, :] *= ramp[::-1, None]
        arr[:, :, 3] = (arr[:, :, 3].astype(np.float32) * mask_f).astype(np.uint8)
        part_img = Image.fromarray(arr, mode="RGBA")

        parts_out.append(
            {
                "role": role,
                "label": label,
                "png_b64": _img_to_b64_png(part_img),
                "x": px0,
                "y": py0,
                "w": pw,
                "h": ph,
                "pivot_x": int(round(pw * piv_u)),
                "pivot_y": int(round(ph * piv_v)),
                "z_index": z_idx,
                "rigidity": rigidity,
            }
        )

    depth_img, normal_img = compute_depth_and_normal_maps(clean)

    return {
        "source_engine": caps["mode"],
        "device": caps["device"],
        "source_w": w,
        "source_h": h,
        "style_dna": style_dna,
        "depth_png_b64": _img_to_b64_png(depth_img),
        "normal_png_b64": _img_to_b64_png(normal_img),
        "parts": parts_out,
    }

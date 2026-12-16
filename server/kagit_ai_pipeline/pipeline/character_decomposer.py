"""
KÂĞIT 2.5D & 3D Part-Aware Character Decomposer:
- 2.5D Local CV path: Foreground keying, anatomical multi-part cutouts with
  overlap-cap amodal shoulder completion, chamfer distance-transform Depth Map & Sobel Normal Map.
- 3D Part-Aware Synthesis Bridge: Whole-core + overlay-only decomposition (`PartAware3DInput`),
  commercial-safe MV-Adapter + TripoSG / TRELLIS.2 + UniRig Route C orchestration returning
  `PartAware3DOutput`.

All optional dependencies (`torch`, `PIL`, `trimesh`, `scipy`, `sam2`, `bpy`, `cv2`) are safely guarded.
"""

from __future__ import annotations

from collections import deque
import base64
import gc
import io
import os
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
    from PIL import Image, ImageDraw  # type: ignore

    HAS_PIL = True
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    HAS_PIL = False

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False

try:
    from .mp4_transcoder import find_ffmpeg_binary
except ImportError:
    def find_ffmpeg_binary() -> str | None:  # type: ignore[misc]
        return None

try:
    from .style_dna import extract_style_dna
except ImportError:
    def extract_style_dna(_image: Any) -> dict[str, Any]:  # type: ignore[misc]
        return {
            "palette": ["#2B2622", "#FAF6EC", "#4A5568"],
            "inkColor": "#1C1917",
            "accentColor": "#FAF6EC",
            "warmTemp": 0.0,
            "contrast": 0.5,
            "lineWeightPx": 2.8,
            "styleTag": "ink-watercolor",
        }

from .mesh_synth_3d import (
    CORE_ATTACHED_PARTS,
    PartAware3DInput,
    PartAware3DOutput,
    PartLayer2D,
    assemble_whole_core_and_overlays,
    assert_license_quarantine,
    register_held_prop_k24,
    run_unirig_route_c_skeleton,
    synthesize_trellis2_shape,
    synthesize_triposg_draft,
)
from .turnaround_generator import (
    generate_mv_adapter_turnaround,
    normalize_silhouette_input,
)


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
    if not HAS_PIL or Image is None:
        raise ImportError("Pillow (PIL) is required for _strip_light_paper_bg.")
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
    if not HAS_PIL or Image is None:
        raise ImportError("Pillow (PIL) is required for compute_depth_and_normal_maps.")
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
    if not HAS_PIL or Image is None or ImageDraw is None:
        raise ImportError("Pillow (PIL) is required for 2.5D decompose_character.")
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


def build_part_aware_3d_input(
    image: Any = None,
    *,
    job_id: str = "job_default",
    route: str = "route_b_cartoon",
    segmentation_report: dict[str, Any] | None = None,
    guided_views: dict[int, Any] | None = None,
    guided_assist_applied: bool = False,
) -> PartAware3DInput:
    """
    Constructs `PartAware3DInput` following the Whole-Core + Overlay-Only contract:
      - Attached anatomical limbs (`head`, `torso_core`, `arm/sleeve/forearm/hand`, `leg/boot`)
        remain unified in `character_body` (`core_deform`) to guarantee zero shoulder/ankle voids.
      - Only occluding overlays & props (`hat_or_horns`, `held_prop_k`, `coat_tail_L/R`,
        `cape_back`, `hair_lock_k`) are emitted as separate `PartLayer2D` entries.
    """
    rgba, fg = normalize_silhouette_input(image=image)
    h, w = fg.shape
    ys, xs = np.nonzero(fg)
    x0, x1 = (int(xs.min()), int(xs.max())) if xs.size else (0, w - 1)
    y0, y1 = (int(ys.min()), int(ys.max())) if ys.size else (0, h - 1)
    bbox_norm = (
        x0 / max(1.0, float(w)),
        y0 / max(1.0, float(h)),
        (x1 - x0 + 1) / max(1.0, float(w)),
        (y1 - y0 + 1) / max(1.0, float(h)),
    )

    layers: list[PartLayer2D] = [
        PartLayer2D(
            part_id="character_body",
            canonical_class="character_body",
            parent_part_id=None,
            rig_role="core_deform",
            z_layer_rank=0,
            raw_mask=fg,
            inpainted_rgba=rgba,
            bbox_norm_xywh=bbox_norm,
            attach_bone_hint="Root",
            depth_mean=0.5,
            is_occluded=False,
            occlusion_confidence=1.0,
            thin_feature_flag=False,
            cleft_clearance_mm=3.2,
        )
    ]

    if isinstance(segmentation_report, dict):
        raw_masks = segmentation_report.get("masks")
        parts_meta = segmentation_report.get("parts")
        if isinstance(raw_masks, dict):
            z_rank = 1
            for pid, pmask in raw_masks.items():
                if pid in CORE_ATTACHED_PARTS:
                    continue
                pm_bool = np.asarray(pmask, dtype=bool)
                if pm_bool.shape != fg.shape or int(np.count_nonzero(pm_bool)) < 16:
                    continue
                pys, pxs = np.nonzero(pm_bool)
                px0, px1 = int(pxs.min()), int(pxs.max())
                py0, py1 = int(pys.min()), int(pys.max())
                pb_norm = (
                    px0 / max(1.0, float(w)),
                    py0 / max(1.0, float(h)),
                    (px1 - px0 + 1) / max(1.0, float(w)),
                    (py1 - py0 + 1) / max(1.0, float(h)),
                )
                crop_rgba = np.zeros_like(rgba)
                crop_rgba[pm_bool] = rgba[pm_bool]
                low = pid.lower()
                if "hat" in low or "horn" in low:
                    rig_role = "rigid_headgear"
                    bone_hint = "Head"
                    parent_id = "head"
                elif "prop" in low or "cane" in low or "wand" in low or "staff" in low:
                    rig_role = "rigid_prop"
                    bone_hint = "Hand_L"
                    parent_id = "hand_l"
                elif "hair" in low:
                    rig_role = "secondary_hair"
                    bone_hint = "Head"
                    parent_id = "head"
                else:
                    rig_role = "secondary_cloth"
                    bone_hint = "Root"
                    parent_id = "torso_core"

                p_meta = parts_meta.get(pid, {}) if isinstance(parts_meta, dict) else {}
                layers.append(
                    PartLayer2D(
                        part_id=pid,
                        canonical_class=pid,
                        parent_part_id=parent_id,
                        rig_role=rig_role,
                        z_layer_rank=z_rank,
                        raw_mask=pm_bool,
                        inpainted_rgba=crop_rgba,
                        bbox_norm_xywh=pb_norm,
                        attach_bone_hint=bone_hint,
                        depth_mean=float(p_meta.get("depthMean", 0.55)),
                        is_occluded=bool(p_meta.get("isOccluded", False)),
                        occlusion_confidence=float(p_meta.get("occlusionConfidence", 0.9)),
                        thin_feature_flag=bool("horn" in low or "brim" in low or "cane" in low),
                        cleft_clearance_mm=3.2,
                    )
                )
                z_rank += 1

    return PartAware3DInput(
        job_id=job_id,
        route=route,
        composite_fg_rgba=rgba,
        part_layers=layers,
        cleft_enforcement_mm={"min_cleft_mm": 3.2},
        hand_style={},
        occlusion_ambiguity_score=0.0,
        guided_assist_applied=guided_assist_applied,
        guided_views=guided_views,
    )


def _is_cuda_oom_error(exc: BaseException) -> bool:
    if HAS_TORCH and torch is not None:
        cuda_mod = getattr(torch, "cuda", None)
        oom_cls = getattr(cuda_mod, "OutOfMemoryError", None)
        if isinstance(oom_cls, type) and issubclass(oom_cls, BaseException) and isinstance(exc, oom_cls):
            return True
    msg = str(exc).lower()
    return ("out of memory" in msg and "cuda" in msg) or ("cuda out of memory" in msg)


def _flush_cuda_cache() -> None:
    gc.collect()
    if HAS_TORCH and torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def decompose_and_synthesize_3d(
    image: Any = None,
    *,
    job_id: str = "job_default",
    tier: str = "hero_3d",
    quality_profile: str = "hero_3d",
    route: str = "route_b_cartoon",
    segmentation_report: dict[str, Any] | None = None,
    guided_views: Any = None,
    back_palette_or_view: Any = None,
    use_gpu: bool = True,
) -> PartAware3DOutput:
    """
    End-to-end commercial-safe E2 3D synthesis orchestrator:
      1. `assert_license_quarantine()`
      2. `build_part_aware_3d_input()` (whole-core + overlay-only split)
      3. `fast_draft` -> `TripoSG` (`use_rmbg=False`, 12-step RF)
         `hero_3d` / `ultra_99` -> `MV-Adapter (SDXL + LCM)` 4-view + `TRELLIS.2` (`512³` `shape_slat` 10-step)
      4. `assemble_whole_core_and_overlays()` -> `PartAware3DOutput`
      5. Optional `route_c_creature` skeleton check via `run_unirig_route_c_skeleton()`
    """
    assert_license_quarantine(process_role="gpu_inference" if use_gpu else None)
    part_input = build_part_aware_3d_input(
        image=image,
        job_id=job_id,
        route=route,
        segmentation_report=segmentation_report,
        guided_assist_applied=bool(guided_views is not None or back_palette_or_view is not None),
    )

    fg_rgba = part_input.composite_fg_rgba
    fg_mask = fg_rgba[:, :, 3] > 16
    norm_tier = "fast_draft" if str(tier).strip().lower() in ("fast_draft", "draft") else "hero_3d"

    ncc_face_back = 0.0
    legal_notices: list[str] = []
    allow_cpu_fallback = os.getenv("KAGIT_ALLOW_CPU_FALLBACK", "1").strip() != "0"

    try:
        if norm_tier == "fast_draft":
            try:
                core_res = synthesize_triposg_draft(fg_rgba, use_rmbg=False, use_gpu=use_gpu)
            except Exception as exc:
                if _is_cuda_oom_error(exc) and allow_cpu_fallback:
                    _flush_cuda_cache()
                    core_res = synthesize_triposg_draft(fg_rgba, use_rmbg=False, use_gpu=False)
                else:
                    raise
            _flush_cuda_cache()
            backbone_used = str(core_res["backbone"])
            mv_views: dict[int, np.ndarray] = {0: fg_rgba}
        else:
            try:
                mv_manifest = generate_mv_adapter_turnaround(
                    image=fg_rgba,
                    tier="hero_3d",
                    quality_profile=quality_profile,
                    zero_template=True,
                    width=fg_rgba.shape[1],
                    height=fg_rgba.shape[0],
                    include_arrays=True,
                    guided_views=guided_views,
                    back_palette_or_view=back_palette_or_view,
                    use_gpu=use_gpu,
                )
            except Exception as exc:
                if _is_cuda_oom_error(exc) and allow_cpu_fallback:
                    _flush_cuda_cache()
                    mv_manifest = generate_mv_adapter_turnaround(
                        image=fg_rgba,
                        tier="hero_3d",
                        quality_profile=quality_profile,
                        zero_template=True,
                        width=fg_rgba.shape[1],
                        height=fg_rgba.shape[0],
                        include_arrays=True,
                        guided_views=guided_views,
                        back_palette_or_view=back_palette_or_view,
                        use_gpu=False,
                    )
                else:
                    raise
            _flush_cuda_cache()
            mv_views = mv_manifest["viewImages"]
            ncc_face_back = float(mv_manifest.get("nccFaceBack", 0.0))
            try:
                core_res = synthesize_trellis2_shape(mv_views, use_gpu=use_gpu)
            except Exception as exc:
                if _is_cuda_oom_error(exc) and allow_cpu_fallback:
                    _flush_cuda_cache()
                    core_res = synthesize_trellis2_shape(mv_views, use_gpu=False)
                else:
                    raise
            _flush_cuda_cache()
            backbone_used = str(core_res["backbone"])
            legal_notices = list(core_res.get("legalNotices", []))

        overlays: dict[str, dict[str, Any]] = {}
        for layer in part_input.part_layers[1:]:
            try:
                if norm_tier == "fast_draft":
                    ov_res = synthesize_triposg_draft(layer.inpainted_rgba, use_rmbg=False, use_gpu=use_gpu)
                else:
                    ov_res = synthesize_trellis2_shape({0: layer.inpainted_rgba}, use_gpu=use_gpu)
            except Exception as exc:
                if _is_cuda_oom_error(exc) and allow_cpu_fallback:
                    _flush_cuda_cache()
                    if norm_tier == "fast_draft":
                        ov_res = synthesize_triposg_draft(layer.inpainted_rgba, use_rmbg=False, use_gpu=False)
                    else:
                        ov_res = synthesize_trellis2_shape({0: layer.inpainted_rgba}, use_gpu=False)
                else:
                    raise
            finally:
                _flush_cuda_cache()
            pys, pxs = np.nonzero(layer.raw_mask)
            bbox_px = (
                (int(pxs.min()), int(pys.min()), int(pxs.max()), int(pys.max()))
                if pxs.size > 0
                else None
            )
            overlays[layer.part_id] = {
                "vertices": ov_res["vertices"],
                "faces": ov_res["faces"],
                "mask2d": layer.raw_mask,
                "bboxPx": bbox_px,
                "role": (
                    "headgear_props"
                    if layer.rig_role in ("rigid_headgear", "rigid_prop")
                    else "garment_overlay"
                ),
            }

        assembled = assemble_whole_core_and_overlays(
            core_res["vertices"],
            core_res["faces"],
            overlays=overlays,
            front_fg_mask=fg_mask,
            job_id=job_id,
            tier=norm_tier,
            backbone_used=backbone_used,
            ncc_face_back=ncc_face_back,
            legal_notices=legal_notices,
        )

        if route == "route_c_creature":
            unirig_res = run_unirig_route_c_skeleton(
                assembled.vertices,
                assembled.faces,
                part_submeshes=assembled.part_submeshes,
                use_gpu=use_gpu,
            )
            _flush_cuda_cache()
            assembled.telemetry["unirigRouteC"] = {
                "boneCount": unirig_res["boneCount"],
                "backend": unirig_res["backend"],
                "bpyStripped": unirig_res["bpyStripped"],
                "unirigWeightsDiscarded": unirig_res["unirigWeightsDiscarded"],
                "fallbackUsed": unirig_res["fallbackUsed"],
            }

        return assembled
    finally:
        _flush_cuda_cache()


__all__ = [
    "HAS_NUMPY",
    "HAS_TORCH",
    "HAS_SAM2",
    "HAS_BPY",
    "HAS_TRIMESH",
    "HAS_SCIPY",
    "HAS_PIL",
    "HAS_CV2",
    "PartLayer2D",
    "PartAware3DInput",
    "PartAware3DOutput",
    "assert_license_quarantine",
    "synthesize_triposg_draft",
    "synthesize_trellis2_shape",
    "run_unirig_route_c_skeleton",
    "register_held_prop_k24",
    "assemble_whole_core_and_overlays",
    "build_part_aware_3d_input",
    "decompose_and_synthesize_3d",
    "detect_hardware_capabilities",
    "_strip_light_paper_bg",
    "compute_depth_and_normal_maps",
    "decompose_character",
]

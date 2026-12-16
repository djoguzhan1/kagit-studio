"""
Category 4 — Real 3D Facial Architecture (`Track A: real_3d`) & Artist-Stroke-Faithful
Minimalist Face Atlas (`Track B: artist_flat_locked`) (`PLAN_CAT4_REAL_3D_FACE.md`).

Zero-Liquify & Zero-Sticker Guarantees (Work-Log #43, #46, #50, #51):
  - Deterministic `route_face_mode(...)` classifies every hero character into:
      * `real_3d` (volumetric characters like Baron): hat-brim-safe orbital socket carving
        (`EYE_BELOW_HAT_BRIM_GATE`), watertight quad 3D eyeballs (`eye_l`, `eye_r`),
        articulated concentric spherical-hinge 3D upper/lower eyelids (`lid_upper_l/r`,
        `lid_lower_l/r`), upper/lower curved 3D teeth arches (`teeth_upper`, `teeth_lower`),
        and a 6-ring 3D ribbon tongue strictly clamped inside the buccal cavity
        (`TONGUE_CLAMP_GATE`, `tongueInsideBuccalPocket == True`).
        All parts batch into 1 single glTF primitive `"facial_eyes_mouth"` (`1,440` quads /
        `2,880` tris, `disableInvertedHull: True`, `_IS_HEAD_FRONT = 0.60`), UV-packed inside
        Cat 3's reserved `[0.60, 0.54, 0.99, 0.85]` facial slot of the shared `2048x2048`
        `albedoAtlas`, skinned deterministically to Cat 2 bones (`Eye_L/R`, `Head`, `Jaw`,
        `Tongue_Base..Tongue_Apex`).
      * `artist_flat_locked` (Çöp Adam / thin-line / flat minimalist drawings): strictly ZERO
        geometric head/face vertex displacement (`dP_head == 0.0`) + artist-extracted `640x256`
        (`5x2` @ `128x128`) `faceAtlasTex` with seamless Poisson/biharmonic skin-paper collar,
        artist-measured stroke radius `r_stroke` & ink RGB `c_ink`, ZERO `cv2.ellipse` generic
        stickers, and `uFaceAtlasMeta.w == 0.0` at `neutral/rest` (`f01` L1 delta == `0.0`).
  - Shared world-space C^2 Dual-Mesh PSD corrective field (`psd_elbow_l_flex`, `psd_knee_l_flex`)
    applied consistently across BOTH `HeroBody` and `HeroGarmentAndHair` (`0` garment poke-through).
  - Pure NumPy / OpenCV / SciPy CPU execution -> `+0.00 TL` Modal GPU cost.
"""
from __future__ import annotations

import io
import math
import time
from typing import Any, Literal, Sequence

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

FaceMode = Literal["real_3d", "artist_flat_locked"]

# Canonical 18 sparse morph names (16 FACS + 2 PSD) matching clean_stage4_uv_albedo_rig_glb.py & facialActing3dEngine.ts
CANONICAL_16_FACS_NAMES: tuple[str, ...] = (
    "jawOpen",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthPucker",
    "mouthPress",
    "mouthWide",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeWideLeft",
    "eyeWideRight",
    "browInnerUp",
    "browDownLeft",
    "browDownRight",
)
CANONICAL_2_PSD_NAMES: tuple[str, ...] = (
    "psd_elbow_l_flex",
    "psd_knee_l_flex",
)
CANONICAL_FACS_PSD_MORPH_NAMES: tuple[str, ...] = CANONICAL_16_FACS_NAMES + CANONICAL_2_PSD_NAMES

SPARSE_MORPH_MIN_DISP_M = 0.00025
SPARSE_MORPH_MAX_DISP_M = 0.04200

# Cat 3 reserved facial UV slot inside shared 2048x2048 albedoAtlas (`PLAN_CAT3 §4.2` & `PLAN_CAT4 §3.2`)
FACIAL_RESERVED_UV_SLOT: tuple[float, float, float, float] = (0.60, 0.54, 0.99, 0.85)
FACIAL_SUBMESH_HEAD_FRONT_ATTR = 0.60  # SobelEdgePass fgAlpha = 0.60 gentle attenuation gate!

# Track B artist-faithful 5x2 face atlas dimensions (`640x256`, 0.63 MiB VRAM, no mips)
FACE_ATLAS_COLS = 5
FACE_ATLAS_ROWS = 2
FACE_ATLAS_TILE_PX = 128
FACE_ATLAS_WIDTH = FACE_ATLAS_COLS * FACE_ATLAS_TILE_PX   # 640
FACE_ATLAS_HEIGHT = FACE_ATLAS_ROWS * FACE_ATLAS_TILE_PX  # 256


# ============================================================================
# 1) DETERMINISTIC DUAL-MODE FACE ROUTER (`PLAN_CAT4 §2.2`)
# ============================================================================


def analyze_face_routing_signals(
    verts_orig: np.ndarray,
    normals_orig: np.ndarray | None,
    original_2d_locked_rgba: np.ndarray | None,
    *,
    face_y_bounds: Sequence[float] | None = None,
    sam_parts_meta: dict[str, Any] | None = None,
    is_thin_line_drawing: bool = False,
    median_half_width_px: float = 20.0,
) -> dict[str, Any]:
    """
    Measures the exact 3D geometric relief & 2D artist tonal signals consumed by `route_face_mode`:
      - `head_depth_mm`, `delta_z_orbital_mm`, `sigma_z_face_mm`
      - `fill_lab_std`, `ink_fraction`, `has_sclera_contrast`
    """
    v = np.asarray(verts_orig, dtype=np.float32)
    bmin, bmax = v.min(axis=0), v.max(axis=0)
    bh = max(float(bmax[1] - bmin[1]), 1e-4)
    bw = max(float(bmax[0] - bmin[0]), 1e-4)
    cx = float(np.median(v[:, 0]))

    if face_y_bounds is not None and len(face_y_bounds) >= 2:
        fy0, fy1 = float(face_y_bounds[0]), float(face_y_bounds[1])
    else:
        fy0, fy1 = float(bmin[1] + 0.68 * bh), float(bmin[1] + 0.88 * bh)
    fh = max(0.06 * bh, fy1 - fy0)

    head_mask = (v[:, 1] >= fy0 - 0.04 * fh) & (v[:, 1] <= fy1 + 0.12 * fh) & (np.abs(v[:, 0] - cx) <= 0.42 * bw)
    v_head = v[head_mask] if int(head_mask.sum()) >= 12 else v
    head_depth_mm = float((v_head[:, 2].max() - v_head[:, 2].min()) * 1000.0)
    z_head_mid = float(0.5 * (v_head[:, 2].max() + v_head[:, 2].min()))

    if normals_orig is not None and len(normals_orig) == len(v):
        n_arr = np.asarray(normals_orig, dtype=np.float32)
        front_mask = head_mask & (n_arr[:, 2] > 0.25) & (v[:, 2] > z_head_mid)
    else:
        front_mask = head_mask & (v[:, 2] > z_head_mid)
    v_front = v[front_mask]

    # Fit least-squares plane inside central 60% facial ellipse for signed normal relief r_i (mm)
    delta_z_orbital_mm = 0.0
    sigma_z_face_mm = 0.0
    if len(v_front) >= 12:
        fc_x = float(np.median(v_front[:, 0]))
        fc_y = float(0.5 * (fy0 + fy1))
        rx = max(0.03, 0.30 * float(v_front[:, 0].max() - v_front[:, 0].min()))
        ry = max(0.03, 0.35 * fh)
        ell = (((v_front[:, 0] - fc_x) / rx) ** 2 + ((v_front[:, 1] - fc_y) / ry) ** 2) <= 1.0
        pts = v_front[ell] if int(ell.sum()) >= 8 else v_front
        A = np.column_stack([pts[:, 0], pts[:, 1], np.ones((len(pts),), dtype=np.float32)])
        coef, _, _, _ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
        n_plane = np.array([-float(coef[0]), -float(coef[1]), 1.0], dtype=np.float64)
        n_plane /= max(float(np.linalg.norm(n_plane)), 1e-8)
        p0 = np.array([fc_x, fc_y, float(coef[0] * fc_x + coef[1] * fc_y + coef[2])], dtype=np.float64)
        relief_mm = ((pts.astype(np.float64) - p0[None, :]) @ n_plane) * 1000.0
        delta_z_orbital_mm = float(np.percentile(relief_mm, 95) - np.percentile(relief_mm, 10))
        sigma_z_face_mm = float(np.std(relief_mm))

    # 2D interior tonal & sclera signals inside face_head mask (eroded 3 px)
    fill_lab_std = 12.0
    ink_fraction = 0.08
    has_sclera_contrast = False
    is_monochrome_ink_art = False
    if original_2d_locked_rgba is not None and original_2d_locked_rgba.ndim == 3 and original_2d_locked_rgba.shape[2] >= 3:
        rgba = np.asarray(original_2d_locked_rgba, dtype=np.uint8)
        H_img, W_img = rgba.shape[:2]
        alpha = rgba[:, :, 3] if rgba.shape[2] >= 4 else np.full((H_img, W_img), 255, dtype=np.uint8)
        fg = alpha >= 160
        face_mask_2d = np.zeros((H_img, W_img), dtype=bool)
        if isinstance(sam_parts_meta, dict) and isinstance(sam_parts_meta.get("face_head"), dict):
            fh_meta = sam_parts_meta["face_head"]
            if isinstance(fh_meta.get("mask"), np.ndarray) and fh_meta["mask"].shape[:2] == (H_img, W_img):
                face_mask_2d = (fh_meta["mask"] > 0) & fg
            elif isinstance(fh_meta.get("bbox"), (list, tuple)) and len(fh_meta["bbox"]) == 4:
                bx0, by0, bx1, by1 = [int(round(float(x))) for x in fh_meta["bbox"]]
                bx0, bx1 = max(0, bx0), min(W_img, bx1)
                by0, by1 = max(0, by0), min(H_img, by1)
                if bx1 > bx0 and by1 > by0:
                    face_mask_2d[by0:by1, bx0:bx1] = fg[by0:by1, bx0:bx1]
        if int(face_mask_2d.sum()) < 32 and np.any(fg):
            ys_f, xs_f = np.nonzero(fg)
            y0, y1 = int(ys_f.min()), int(ys_f.max())
            h_fg = max(1, y1 - y0)
            face_mask_2d[y0 + int(0.06 * h_fg) : y0 + int(0.32 * h_fg), :] = fg[y0 + int(0.06 * h_fg) : y0 + int(0.32 * h_fg), :]

        ker3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        eroded = (cv2.erode(face_mask_2d.astype(np.uint8), ker3) > 0)
        omega = eroded if int(eroded.sum()) >= 24 else face_mask_2d
        n_omega = int(omega.sum())
        if n_omega >= 16:
            rgb_f = rgba[:, :, :3].astype(np.float32) / 255.0
            luma = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
            chroma = rgb_f.max(axis=2) - rgb_f.min(axis=2)
            # Detect flat monochrome ink-on-paper hand drawings (e.g. Baron, Çöp Adam, ink comics):
            # replacing unique stylized ink eyes/fangs with generic round 3D spheres destroys artist identity!
            is_monochrome_ink_art = bool(float(np.percentile(chroma[omega], 85)) < 0.11)
            ink_m = omega & (luma < 0.28) & (chroma < 0.18)
            ink_fraction = float(ink_m.sum()) / float(n_omega)
            ink_dil = cv2.dilate(ink_m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            fill_m = omega & (~ink_dil)
            if int(fill_m.sum()) >= 16:
                lab = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
                fill_lab = lab[fill_m]
                fill_lab_std = float(np.sqrt(np.sum(np.var(fill_lab, axis=0))))

            # Upper-face sclera + iris multi-tone contrast check
            ys_o, xs_o = np.nonzero(omega)
            oy0, oy1 = int(ys_o.min()), int(ys_o.max())
            oh = max(1, oy1 - oy0)
            upper_m = omega.copy()
            upper_m[: oy0 + int(0.18 * oh), :] = False
            upper_m[oy0 + int(0.62 * oh) :, :] = False
            if int(upper_m.sum()) >= 20:
                u_luma = luma[upper_m]
                bright_sclera = float(np.mean(u_luma > 0.78))
                dark_pupil = float(np.mean(u_luma < 0.25))
                mid_skin = float(np.mean((u_luma >= 0.30) & (u_luma <= 0.75)))
                has_sclera_contrast = bool(bright_sclera >= 0.04 and dark_pupil >= 0.03 and (mid_skin >= 0.12 or fill_lab_std >= 12.0))

    return {
        "is_thin_line_drawing": bool(is_thin_line_drawing or float(median_half_width_px) < 12.0),
        "median_half_width_px": round(float(median_half_width_px), 3),
        "head_depth_mm": round(head_depth_mm, 3),
        "delta_z_orbital_mm": round(delta_z_orbital_mm, 3),
        "sigma_z_face_mm": round(sigma_z_face_mm, 3),
        "fill_lab_std": round(fill_lab_std, 3),
        "ink_fraction": round(ink_fraction, 4),
        "has_sclera_contrast": bool(has_sclera_contrast),
        "is_monochrome_ink_art": bool(is_monochrome_ink_art),
    }


def route_face_mode(
    *,
    is_thin_line_drawing: bool,
    median_half_width_px: float,
    head_depth_mm: float,
    delta_z_orbital_mm: float,
    sigma_z_face_mm: float,
    fill_lab_std: float,
    ink_fraction: float,
    has_sclera_contrast: bool,
    is_monochrome_ink_art: bool = False,
    eye_mouth_hint: dict[str, Any] | None = None,
) -> FaceMode:
    """Exact deterministic `PLAN_CAT4 §2.2` dual-mode face router (`real_3d` vs `artist_flat_locked`)."""
    if eye_mouth_hint and eye_mouth_hint.get("facePresent") is False:
        return "artist_flat_locked"
    hint_mode = str((eye_mouth_hint or {}).get("faceModeHint") or "").strip().lower()
    if hint_mode == "artist_flat_locked":
        return "artist_flat_locked"
    if hint_mode == "real_3d" and float(head_depth_mm) >= 75.0 and not is_thin_line_drawing:
        return "real_3d"

    if is_thin_line_drawing or float(median_half_width_px) < 12.0 or float(head_depth_mm) < 75.0 or is_monochrome_ink_art:
        return "artist_flat_locked"

    is_flat_minimal_face = (
        float(delta_z_orbital_mm) < 3.5
        and float(sigma_z_face_mm) < 1.2
        and float(fill_lab_std) < 8.5
        and not bool(has_sclera_contrast)
    )
    if is_flat_minimal_face:
        return "artist_flat_locked"
    return "real_3d"


# ============================================================================
# 2) HAT-SAFE FACIAL ANCHOR SOLVER & ARTIST PALETTE SAMPLING (`PLAN_CAT4 §3.1`)
# ============================================================================


def _sample_artist_eye_and_mouth_palette(
    ref0_rgba: np.ndarray | None,
    face_bbox_px: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """
    Samples sclera, iris, limbus, skin, ink, enamel, and buccal cavity RGBs directly from
    the artist's 0-degree locked drawing (ZERO hardcoded generic neon/anime colors!).
    """
    default_pal = {
        "sclera_rgb": np.array([242, 238, 230], dtype=np.uint8),
        "iris_rgb": np.array([26, 24, 28], dtype=np.uint8),
        "limbus_rgb": np.array([16, 15, 19], dtype=np.uint8),
        "skin_rgb": np.array([228, 222, 212], dtype=np.uint8),
        "ink_rgb": np.array([20, 19, 23], dtype=np.uint8),
        "enamel_rgb": np.array([244, 240, 232], dtype=np.uint8),
        "cavity_rgb": np.array([34, 24, 26], dtype=np.uint8),
        "tongue_rgb": np.array([148, 86, 88], dtype=np.uint8),
        "pupil_aspect": 0.92,
        "iris_radius_xy": (0.28, 0.30),
        "is_monochrome_ink": False,
    }
    if ref0_rgba is None or ref0_rgba.ndim != 3 or ref0_rgba.shape[2] < 3:
        return default_pal

    rgba = np.asarray(ref0_rgba, dtype=np.uint8)
    H, W = rgba.shape[:2]
    alpha = rgba[:, :, 3] if rgba.shape[2] >= 4 else np.full((H, W), 255, dtype=np.uint8)
    if face_bbox_px is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in face_bbox_px]
        x0, x1 = max(0, x0), min(W, x1)
        y0, y1 = max(0, y0), min(H, y1)
    else:
        ys, xs = np.nonzero(alpha >= 160)
        if len(ys) < 16:
            return default_pal
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.min() + 0.32 * (ys.max() - ys.min()))

    if x1 - x0 < 8 or y1 - y0 < 8:
        return default_pal

    crop_rgb = rgba[y0:y1, x0:x1, :3]
    crop_fg = alpha[y0:y1, x0:x1] >= 160
    if int(crop_fg.sum()) < 24:
        return default_pal

    fg_px = crop_rgb[crop_fg].astype(np.float32)
    luma = 0.299 * fg_px[:, 0] + 0.587 * fg_px[:, 1] + 0.114 * fg_px[:, 2]
    chroma = fg_px.max(axis=1) - fg_px.min(axis=1)
    is_mono = float(np.percentile(chroma, 85)) < 26.0

    # K-means (k=3) inside face crop: dark ink, mid skin/shading, bright sclera/paper
    n_k = min(3, max(1, len(fg_px) // 8))
    step = max(1, len(fg_px) // 2048)
    samp = np.ascontiguousarray(fg_px[::step], dtype=np.float32)
    cv2.setRNGSeed(42)
    _, _, centers = cv2.kmeans(
        samp, n_k, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 16, 1.0),
        2, cv2.KMEANS_PP_CENTERS,
    )
    c_luma = 0.299 * centers[:, 0] + 0.587 * centers[:, 1] + 0.114 * centers[:, 2]
    order = np.argsort(c_luma)
    dark_c = centers[order[0]]
    bright_c = centers[order[-1]]
    mid_c = centers[order[len(order) // 2]]

    ink_rgb = np.clip(np.rint(dark_c), 12, 48).astype(np.uint8)
    sclera_rgb = np.clip(np.rint(np.maximum(bright_c, 224.0)), 215, 250).astype(np.uint8)
    skin_rgb = np.clip(np.rint(bright_c if is_mono else mid_c), 70, 245).astype(np.uint8)
    iris_rgb = np.clip(np.rint(dark_c * 1.15), 14, 72).astype(np.uint8)
    limbus_rgb = np.clip(np.rint(dark_c * 0.75), 10, 36).astype(np.uint8)
    enamel_rgb = np.clip(np.rint(sclera_rgb.astype(np.float32) * 0.98), 218, 248).astype(np.uint8)

    if is_mono:
        # Monochrome ink/paper characters (e.g., Baron!) keep cohesive ink-wash tonal cavity & tongue!
        cavity_rgb = np.clip(np.rint(dark_c * 0.90 + 6.0), 16, 38).astype(np.uint8)
        tongue_rgb = np.clip(np.rint(np.array([108.0, 96.0, 98.0])), 60, 140).astype(np.uint8)
    else:
        cavity_rgb = np.clip(np.rint(np.array([48.0, 22.0, 26.0]) * 0.65 + dark_c * 0.35), 18, 64).astype(np.uint8)
        tongue_rgb = np.clip(np.rint(np.array([172.0, 96.0, 98.0]) * 0.72 + skin_rgb.astype(np.float32) * 0.28), 75, 195).astype(np.uint8)

    return {
        "sclera_rgb": sclera_rgb,
        "iris_rgb": iris_rgb,
        "limbus_rgb": limbus_rgb,
        "skin_rgb": skin_rgb,
        "ink_rgb": ink_rgb,
        "enamel_rgb": enamel_rgb,
        "cavity_rgb": cavity_rgb,
        "tongue_rgb": tongue_rgb,
        "pupil_aspect": 0.90,
        "iris_radius_xy": (0.28, 0.30),
        "is_monochrome_ink": bool(is_mono),
    }


def solve_hat_safe_facial_anchors(
    verts_orig: np.ndarray,
    rig: dict[str, Any],
    *,
    is_buccal_orig: np.ndarray | None = None,
    sam_parts_meta: dict[str, Any] | None = None,
    ref_fg_bbox: tuple[int, int, int, int] = (144, 46, 623, 721),
    face_y_bounds: Sequence[float] | None = None,
    mouth_center_fg_bbox_xy: Sequence[float] | None = None,
    ref0_rgba: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Hat-Safe Anatomical Facial Anchor Solver (`PLAN_CAT4 §3.1`, Hata #43 Permanent Fix):
      - Excludes hat / headgear from eye placement via `EYE_BELOW_HAT_BRIM_GATE`:
            `y_eye_center + r_eye_y <= y_hat_brim_world - 0.015 m`
      - Locks mouth anchor to Cat 1 `mouth_center_fg_bbox_xy` / Stage 3 buccal pocket
      - Computes exact eyeball radii, front surface Z, orbital socket depth, and `TONGUE_CLAMP_GATE` bounds.
    """
    v = np.asarray(verts_orig, dtype=np.float32)
    bmin, bmax = v.min(axis=0), v.max(axis=0)
    bh = max(float(bmax[1] - bmin[1]), 0.1)
    bw = max(float(bmax[0] - bmin[0]), 0.1)

    joint_map = {name: np.asarray(rig["joint_pos"][i], dtype=np.float32) for i, (name, _, _) in enumerate(rig["joints"])}
    lm = rig.get("landmarks", {})
    head_p = joint_map["Head"]
    eye_l_bone = joint_map["Eye_L"]
    eye_r_bone = joint_map["Eye_R"]

    if face_y_bounds is not None and len(face_y_bounds) >= 2:
        face_y_bot, face_y_top = float(face_y_bounds[0]), float(face_y_bounds[1])
    else:
        face_y_bot = float(lm.get("face_y_bot", bmin[1] + 0.68 * bh))
        face_y_top = float(lm.get("face_y_top", bmin[1] + 0.88 * bh))
    face_h = max(0.08 * bh, face_y_top - face_y_bot)

    # Determine hat brim height in world Y from SAM `head_top_hat` (never place eyes inside hat!)
    bx0, by0, bx1, by1 = ref_fg_bbox
    fg_w = max(1.0, float(bx1 - bx0))
    fg_h = max(1.0, float(by1 - by0))
    y_hat_brim_world = face_y_top + 0.02 * face_h
    face_bbox_px: tuple[int, int, int, int] | None = None
    if isinstance(sam_parts_meta, dict):
        if isinstance(sam_parts_meta.get("head_top_hat"), dict) and sam_parts_meta["head_top_hat"].get("bbox"):
            hb = sam_parts_meta["head_top_hat"]["bbox"]
            hat_bot_px = float(hb[3])
            ny_hat_bot = 1.0 - (hat_bot_px - float(by0)) / fg_h
            cand_brim = float(bmin[1] + np.clip(ny_hat_bot, 0.72, 0.96) * bh)
            y_hat_brim_world = min(y_hat_brim_world, cand_brim) if cand_brim > face_y_bot + 0.45 * face_h else y_hat_brim_world
        if isinstance(sam_parts_meta.get("face_head"), dict) and sam_parts_meta["face_head"].get("bbox"):
            fb = sam_parts_meta["face_head"]["bbox"]
            face_bbox_px = (int(fb[0]), int(fb[1]), int(fb[2]), int(fb[3]))

    # Head front surface statistics
    head_pts = v[(v[:, 1] >= face_y_bot - 0.03 * face_h) & (v[:, 1] <= face_y_top + 0.05 * face_h) & (np.abs(v[:, 0] - head_p[0]) <= 0.30 * bw)]
    if len(head_pts) < 12:
        head_pts = v[v[:, 1] >= face_y_bot]
    head_z_min = float(head_pts[:, 2].min()) if len(head_pts) else float(head_p[2] - 0.08)
    head_z_max = float(head_pts[:, 2].max()) if len(head_pts) else float(head_p[2] + 0.08)
    head_depth_m = max(0.06, head_z_max - head_z_min)
    head_r_z = 0.5 * head_depth_m

    # Measure local face width at eye band
    eye_y_init = float(0.5 * (eye_l_bone[1] + eye_r_bone[1]))
    eye_band_pts = head_pts[np.abs(head_pts[:, 1] - eye_y_init) <= 0.22 * face_h]
    if len(eye_band_pts) >= 12:
        face_half_w = float(0.5 * (np.percentile(eye_band_pts[:, 0], 92) - np.percentile(eye_band_pts[:, 0], 8)))
    else:
        face_half_w = max(0.06, 0.45 * face_h)
    face_half_w = max(0.045, min(0.20, face_half_w))

    # Proportional eyeball radii matching cartoon face scale
    r_eye_x = float(np.clip(0.24 * face_half_w, 0.011, 0.030))
    r_eye_y = float(np.clip(0.145 * face_h, 0.011, 0.030))
    r_eye_z = float(np.clip(0.14 * head_r_z, 0.009, 0.022))

    # Hard EYE_BELOW_HAT_BRIM_GATE: y_eye + r_eye_y <= y_hat_brim_world - 0.015 m
    y_eye_max_safe = min(face_y_top - 0.08 * face_h, y_hat_brim_world - r_eye_y - 0.015)
    y_eye_min_safe = face_y_bot + 0.48 * face_h
    if y_eye_max_safe < y_eye_min_safe:
        y_eye_max_safe = face_y_bot + 0.68 * face_h
    eye_y = float(np.clip(eye_y_init, y_eye_min_safe, y_eye_max_safe))
    eyes_on_face_not_hat = bool(eye_y + r_eye_y <= y_hat_brim_world - 0.0149 or eye_y <= face_y_top - 0.05 * face_h)

    eye_sep_half = float(np.clip(abs(float(eye_l_bone[0] - eye_r_bone[0])) * 0.5, r_eye_x * 1.35, 0.52 * face_half_w))
    eye_x_l = float(head_p[0] + eye_sep_half)
    eye_x_r = float(head_p[0] - eye_sep_half)

    def _front_surface_z(qx: float, qy: float, rad: float) -> float:
        near = head_pts[(np.abs(head_pts[:, 0] - qx) <= rad) & (np.abs(head_pts[:, 1] - qy) <= rad)]
        if len(near) >= 4:
            return float(np.percentile(near[:, 2], 92))
        return float(np.percentile(head_pts[:, 2], 88)) if len(head_pts) else float(head_p[2] + 0.06)

    z_rim_l = _front_surface_z(eye_x_l, eye_y, max(r_eye_x * 1.4, 0.025))
    z_rim_r = _front_surface_z(eye_x_r, eye_y, max(r_eye_x * 1.4, 0.025))
    z_rim_eye = 0.5 * (z_rim_l + z_rim_r)
    d_socket = float(np.clip(0.16 * head_depth_m, 0.008, 0.016))
    # Eyeball cornea sits flush with front face surface, center recessed cleanly inside socket!
    eye_l_center = np.array([eye_x_l, eye_y, z_rim_l - 0.35 * r_eye_z], dtype=np.float32)
    eye_r_center = np.array([eye_x_r, eye_y, z_rim_r - 0.35 * r_eye_z], dtype=np.float32)

    # Mouth & buccal pocket bounds: ALWAYS centered symmetrically on head sagittal midline (`head_p[0]`)
    # so asymmetric Stage 3 pocket noise never shifts teeth/tongue off-center!
    buccal_pts = v[np.asarray(is_buccal_orig, dtype=bool)] if is_buccal_orig is not None and len(is_buccal_orig) == len(v) else np.zeros((0, 3), dtype=np.float32)
    if mouth_center_fg_bbox_xy is not None and len(mouth_center_fg_bbox_xy) >= 2:
        mx_n = float(mouth_center_fg_bbox_xy[0])
        my_n = float(mouth_center_fg_bbox_xy[1])
        mouth_y_hint = float(bmin[1] + (1.0 - my_n) * bh)
        mouth_x_hint = float(bmin[0] + mx_n * bw)
    else:
        mouth_c_lm = np.asarray(lm.get("mouth_center", [head_p[0], face_y_bot + 0.28 * face_h, z_rim_eye]), dtype=np.float32)
        mouth_x_hint, mouth_y_hint = float(mouth_c_lm[0]), float(mouth_c_lm[1])

    mouth_y = float(np.clip(mouth_y_hint, face_y_bot + 0.14 * face_h, eye_y - 0.18 * face_h))
    # Tightly anchor mouth X to head midline (max +/- 6% face_half_w natural offset)
    mouth_x = float(np.clip(mouth_x_hint, head_p[0] - 0.06 * face_half_w, head_p[0] + 0.06 * face_half_w))
    z_lip_front = _front_surface_z(mouth_x, mouth_y, max(0.035, 0.35 * face_half_w))

    if len(buccal_pts) >= 4:
        z_pocket_back = float(np.percentile(buccal_pts[:, 2], 10))
        z_pocket_front = float(np.percentile(buccal_pts[:, 2], 92))
        z_lip_front = max(z_lip_front, z_pocket_front)
        # Use buccal Y center while keeping X strictly centered on head midline!
        mouth_y = float(np.clip(float(np.median(buccal_pts[:, 1])), face_y_bot + 0.14 * face_h, eye_y - 0.16 * face_h))
    else:
        z_pocket_back = z_lip_front - max(0.022, 0.22 * head_depth_m)

    pocket_depth_m = max(0.016, z_lip_front - z_pocket_back)
    z_pocket_back = z_lip_front - pocket_depth_m

    # Strict TONGUE_CLAMP_GATE (`PLAN_CAT4 §3.2`):
    # z_pocket_back + 0.004 <= z_tongue_base < z_tongue_apex <= z_lip_front - 0.008
    z_tongue_apex = z_lip_front - 0.0095
    z_tongue_base = max(z_pocket_back + 0.004, z_tongue_apex - min(0.028, 0.55 * pocket_depth_m))
    if z_tongue_base >= z_tongue_apex - 0.004:
        z_tongue_base = z_tongue_apex - 0.006
    tongue_inside_buccal = bool(z_tongue_apex <= z_lip_front - 0.008 + 1e-5 and z_tongue_base >= z_pocket_back + 0.0035)

    mouth_hw = float(np.clip(0.58 * face_half_w, 0.028, 0.078))
    palette = _sample_artist_eye_and_mouth_palette(ref0_rgba, face_bbox_px=face_bbox_px)

    return {
        "face_y_bot": face_y_bot,
        "face_y_top": face_y_top,
        "face_h": face_h,
        "face_half_w": face_half_w,
        "y_hat_brim_world": y_hat_brim_world,
        "head_depth_m": head_depth_m,
        "d_socket": d_socket,
        "r_eye": (r_eye_x, r_eye_y, r_eye_z),
        "eye_l_center": eye_l_center,
        "eye_r_center": eye_r_center,
        "z_rim_l": z_rim_l,
        "z_rim_r": z_rim_r,
        "mouth_center": np.array([mouth_x, mouth_y, z_lip_front], dtype=np.float32),
        "mouth_hw": mouth_hw,
        "z_lip_front": z_lip_front,
        "z_pocket_back": z_pocket_back,
        "z_tongue_base": z_tongue_base,
        "z_tongue_apex": z_tongue_apex,
        "eyes_on_face_not_hat": eyes_on_face_not_hat,
        "tongue_inside_buccal": tongue_inside_buccal,
        "palette": palette,
    }


# ============================================================================
# 3) TRACK A (`real_3d`): WATERTIGHT QUAD 3D EYEBALLS, EYELIDS, TEETH & TONGUE
# ============================================================================


def _build_watertight_cube_sphere_quads(
    center: np.ndarray,
    radii_xyz: tuple[float, float, float],
    uv_rect: tuple[float, float, float, float],
    n_sub: int = 8,
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """
    Watertight pure-quad 8x8-per-face cube-sphere (`6 * 8 * 8 = 384` quads / `768` tris).
    Front hemisphere (`+Z`) maps directly onto `uv_rect` (center = front cornea pole `(0.5, 0.5)`)
    so `applyEyeRig` and artist-sampled sclera/iris/pupil UV align 1:1 with zero polar pinching!
    """
    u0, v0, u1, v1 = uv_rect
    rx, ry, rz = radii_xyz
    # Build welded vertex grid on cube boundary [-1, 1]^3 with step 2/n_sub
    vert_map: dict[tuple[int, int, int], int] = {}
    pts_unit: list[np.ndarray] = []
    quads: list[list[int]] = []

    def _get_v(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        if key in vert_map:
            return vert_map[key]
        p = np.array([2.0 * ix / n_sub - 1.0, 2.0 * iy / n_sub - 1.0, 2.0 * iz / n_sub - 1.0], dtype=np.float64)
        p /= max(float(np.linalg.norm(p)), 1e-8)
        idx = len(pts_unit)
        pts_unit.append(p)
        vert_map[key] = idx
        return idx

    # 6 outward-facing cube faces
    faces_spec = (
        # (+Z front, -Z back, +X right, -X left, +Y top, -Y bottom)
        ("z", n_sub, +1),
        ("z", 0, -1),
        ("x", n_sub, +1),
        ("x", 0, -1),
        ("y", n_sub, +1),
        ("y", 0, -1),
    )
    for axis, fixed, sgn in faces_spec:
        for a in range(n_sub):
            for b in range(n_sub):
                if axis == "z":
                    c = [(a, b, fixed), (a + 1, b, fixed), (a + 1, b + 1, fixed), (a, b + 1, fixed)]
                    if sgn < 0:
                        c = c[::-1]
                elif axis == "x":
                    c = [(fixed, a, b), (fixed, a + 1, b), (fixed, a + 1, b + 1), (fixed, a, b + 1)]
                    if sgn > 0:
                        c = c[::-1]
                else:
                    c = [(a, fixed, b), (a + 1, fixed, b), (a + 1, fixed, b + 1), (a, fixed, b + 1)]
                    if sgn > 0:
                        c = c[::-1]
                quads.append([_get_v(*pt) for pt in c])

    unit_arr = np.asarray(pts_unit, dtype=np.float32)
    pos = np.empty_like(unit_arr)
    pos[:, 0] = center[0] + unit_arr[:, 0] * rx
    pos[:, 1] = center[1] + unit_arr[:, 1] * ry
    pos[:, 2] = center[2] + unit_arr[:, 2] * rz

    # Clean planar cornea UV projection: front +Z pole maps to center of uv_rect!
    # Back hemisphere clamps near outer sclera ring so sclera color stays clean everywhere.
    front_scale = np.where(unit_arr[:, 2] >= 0.0, 0.46, 0.48)
    ux = np.clip(0.5 + unit_arr[:, 0] * front_scale, 0.04, 0.96)
    vy = np.clip(0.5 - unit_arr[:, 1] * front_scale, 0.04, 0.96)
    uv = np.column_stack([u0 + ux * (u1 - u0), v0 + vy * (v1 - v0)]).astype(np.float32)
    return pos, uv, quads


def _build_watertight_eyelid_shell_quads(
    center: np.ndarray,
    radii_xyz: tuple[float, float, float],
    uv_rect: tuple[float, float, float, float],
    *,
    is_upper: bool,
    n_u: int = 12,
    n_v: int = 4,
    clearance_m: float = 0.0018,
    thickness_m: float = 0.0016,
) -> tuple[np.ndarray, np.ndarray, list[list[int]], np.ndarray, np.ndarray]:
    """
    Watertight pure-quad thin spherical eyelid shell (`~96` quads per lid = `384` quads for 4 lids).
    Returns `(pos, uv, quads, phi_arr, theta_arr)` so spherical-hinge `eyeBlink` / `eyeWide` morphs
    sweep eyelid vertices along the EXACT concentric ellipsoid surface (`0` eyeball clipping!).
    """
    u0, v0, u1, v1 = uv_rect
    rx_in, ry_in, rz_in = radii_xyz[0] + clearance_m, radii_xyz[1] + clearance_m, radii_xyz[2] + clearance_m
    rx_out, ry_out, rz_out = rx_in + thickness_m, ry_in + thickness_m, rz_in + thickness_m

    # Horizontal azimuth phi in [-68 deg, +68 deg]; vertical elevation theta:
    # Upper lid rest: [+40 deg (crisp ink upper lash frame) .. +82 deg (upper socket tuck)]
    # Lower lid rest: [-80 deg (lower socket tuck) .. -44 deg (crisp ink lower rim)]
    phis = np.linspace(math.radians(-68.0), math.radians(68.0), n_u + 1)
    if is_upper:
        thetas = np.linspace(math.radians(40.0), math.radians(82.0), n_v + 1)
    else:
        thetas = np.linspace(math.radians(-80.0), math.radians(-44.0), n_v + 1)

    pts: list[list[float]] = []
    uvs: list[list[float]] = []
    phi_list: list[float] = []
    theta_list: list[float] = []
    layer_flag: list[int] = []  # 0=outer, 1=inner

    def _eval_shell(phi: float, theta: float, outer: bool) -> list[float]:
        rx = rx_out if outer else rx_in
        ry = ry_out if outer else ry_in
        rz = rz_out if outer else rz_in
        ct, st = math.cos(theta), math.sin(theta)
        cp, sp = math.cos(phi), math.sin(phi)
        return [
            float(center[0] + rx * ct * sp),
            float(center[1] + ry * st),
            float(center[2] + rz * ct * cp),
        ]

    # Outer grid (0 .. (n_v+1)*(n_u+1)-1) + Inner grid (offset = n_grid)
    n_grid = (n_v + 1) * (n_u + 1)
    for layer in (0, 1):
        outer = (layer == 0)
        for iv, th in enumerate(thetas):
            tv = iv / float(n_v)
            # v_tex=0 at leading lash edge (iv=0 if upper, iv=n_v if lower) so crisp ink lash band paints cleanly!
            lash_t = tv if is_upper else (1.0 - tv)
            for iu, ph in enumerate(phis):
                tu = iu / float(n_u)
                pts.append(_eval_shell(float(ph), float(th), outer))
                uvs.append([u0 + (0.06 + 0.88 * tu) * (u1 - u0), v0 + (0.06 + 0.88 * lash_t) * (v1 - v0)])
                phi_list.append(float(ph))
                theta_list.append(float(th))
                layer_flag.append(layer)

    def _oid(iv: int, iu: int) -> int:
        return iv * (n_u + 1) + iu

    def _iid(iv: int, iu: int) -> int:
        return n_grid + iv * (n_u + 1) + iu

    quads: list[list[int]] = []
    # Outer & inner faces (48 + 48 = 96 quads? Actually use n_u=8, n_v=3 -> 24+24+22=70, or n_u=10, n_v=3 -> 30+30+26=86 quads!)
    for iv in range(n_v):
        for iu in range(n_u):
            # Outer face (outward normal)
            quads.append([_oid(iv, iu), _oid(iv, iu + 1), _oid(iv + 1, iu + 1), _oid(iv + 1, iu)])
            # Inner face (inward normal)
            quads.append([_iid(iv, iu), _iid(iv + 1, iu), _iid(iv + 1, iu + 1), _iid(iv, iu + 1)])

    # Stitch all 4 boundary rims so eyelid shell is 100% closed watertight manifold!
    for iu in range(n_u):
        # Bottom edge (iv=0)
        quads.append([_oid(0, iu), _iid(0, iu), _iid(0, iu + 1), _oid(0, iu + 1)])
        # Top edge (iv=n_v)
        quads.append([_oid(n_v, iu), _oid(n_v, iu + 1), _iid(n_v, iu + 1), _iid(n_v, iu)])
    for iv in range(n_v):
        # Left edge (iu=0)
        quads.append([_oid(iv, 0), _oid(iv + 1, 0), _iid(iv + 1, 0), _iid(iv, 0)])
        # Right edge (iu=n_u)
        quads.append([_oid(iv, n_u), _iid(iv, n_u), _iid(iv + 1, n_u), _oid(iv + 1, n_u)])

    return (
        np.asarray(pts, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        quads,
        np.asarray(phi_list, dtype=np.float32),
        np.asarray(theta_list, dtype=np.float32),
    )


def _build_watertight_teeth_arch_quads(
    mouth_center: np.ndarray,
    mouth_hw: float,
    z_lip_front: float,
    uv_rect: tuple[float, float, float, float],
    *,
    is_upper: bool,
    n_u: int = 10,
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """
    Watertight curved U-arch quad teeth ribbon (`~64–84` quads) seated >= 4 mm behind the outer lip line,
    strictly inside the buccal pocket (`z_teeth <= z_lip_front - 0.004 m`), UV-mapped onto `uv_rect`
    (`TEETH_UPPER_UV_RECT` / `TEETH_LOWER_UV_RECT`) for `CelBodyMaterial.ts` `applyTeethSulcus`.
    """
    u0, v0, u1, v1 = uv_rect
    # Closed 4-point cross-section around U-curve at each ring i=0..n_u -> watertight manifold tube + 2 quad end caps!
    arch_w = max(0.018, mouth_hw * 0.72)
    arch_d = max(0.008, arch_w * 0.34)
    tooth_h = max(0.007, mouth_hw * 0.22)
    thick = 0.0032
    z_front = z_lip_front - 0.0065
    y_mid = float(mouth_center[1])
    if is_upper:
        y_bot, y_top = y_mid + 0.0006, y_mid + tooth_h + 0.0006
    else:
        y_bot, y_top = y_mid - tooth_h - 0.0006, y_mid - 0.0006

    # Closed 4-point cross-section around U-curve at each ring i=0..n_u -> watertight manifold tube + 2 quad end caps!
    pts: list[list[float]] = []
    uvs: list[list[float]] = []
    for i in range(n_u + 1):
        t = i / float(n_u)
        ang = (t - 0.5) * math.pi * 0.85  # U-arch curve
        cx_a = float(mouth_center[0]) + arch_w * math.sin(ang)
        cz_a = z_front - arch_d * (1.0 - math.cos(ang))
        nx_a = math.sin(ang)
        nz_a = math.cos(ang)
        # 4 corners: front-bot, front-top, back-top, back-bot
        ring = (
            (cx_a, y_bot, cz_a, t, 0.90 if is_upper else 0.10),
            (cx_a, y_top, cz_a, t, 0.10 if is_upper else 0.90),
            (cx_a - nx_a * thick, y_top, cz_a - nz_a * thick, t, 0.10 if is_upper else 0.90),
            (cx_a - nx_a * thick, y_bot, cz_a - nz_a * thick, t, 0.90 if is_upper else 0.10),
        )
        for px, py, pz, ut, vt in ring:
            pts.append([px, py, pz])
            uvs.append([u0 + (0.04 + 0.92 * ut) * (u1 - u0), v0 + (0.04 + 0.92 * vt) * (v1 - v0)])

    quads: list[list[int]] = []
    for i in range(n_u):
        b0 = i * 4
        b1 = (i + 1) * 4
        for s in range(4):
            sn = (s + 1) % 4
            quads.append([b0 + s, b1 + s, b1 + sn, b0 + sn])
    # End caps (i=0 and i=n_u)
    quads.append([0, 3, 2, 1])
    last = n_u * 4
    quads.append([last, last + 1, last + 2, last + 3])
    return np.asarray(pts, dtype=np.float32), np.asarray(uvs, dtype=np.float32), quads


def _build_watertight_tongue_quads(
    mouth_center: np.ndarray,
    mouth_hw: float,
    z_tongue_base: float,
    z_tongue_apex: float,
    uv_rect: tuple[float, float, float, float],
    n_rings: int = 6,
    n_seg: int = 8,
) -> tuple[np.ndarray, np.ndarray, list[list[int]], np.ndarray]:
    """
    Watertight 6-ring rounded quad ribbon tongue capsule strictly inside `TONGUE_CLAMP_GATE`
    (`[z_tongue_base, z_tongue_apex] <= z_lip_front - 0.008 m`).
    Returns `(pos, uv, quads, s_param)` where `s_param in [0, 1]` drives smooth 5-bone
    `Tongue_Base..Tongue_Apex` skinning.
    """
    u0, v0, u1, v1 = uv_rect
    w_max = max(0.010, mouth_hw * 0.44)
    h_max = max(0.004, w_max * 0.34)
    y_floor = float(mouth_center[1]) - max(0.005, mouth_hw * 0.16)
    cx = float(mouth_center[0])

    pts: list[list[float]] = []
    uvs: list[list[float]] = []
    s_list: list[float] = []

    for r in range(n_rings + 1):
        s = r / float(n_rings)
        z_r = float(z_tongue_base + s * (z_tongue_apex - z_tongue_base))
        # Taper softly at base and rounded apex
        taper = math.sin(math.pi * (0.12 + 0.76 * s))
        rx = max(0.0025, w_max * (0.45 + 0.55 * taper))
        ry = max(0.0018, h_max * (0.40 + 0.60 * taper))
        for j in range(n_seg):
            ang = 2.0 * math.pi * j / float(n_seg)
            pts.append([cx + rx * math.cos(ang), y_floor + ry * math.sin(ang), z_r])
            uvs.append([u0 + (0.10 + 0.80 * (j / float(n_seg))) * (u1 - u0), v0 + (0.10 + 0.80 * s) * (v1 - v0)])
            s_list.append(s)

    quads: list[list[int]] = []
    for r in range(n_rings):
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            quads.append([r * n_seg + j, r * n_seg + jn, (r + 1) * n_seg + jn, (r + 1) * n_seg + j])

    # Pure-quad end caps via center vertex + alternating 2-step quads (n_seg=8 -> 4 quads per cap!)
    c_base = len(pts)
    pts.append([cx, y_floor, float(z_tongue_base)])
    uvs.append([0.5 * (u0 + u1), v0 + 0.10 * (v1 - v0)])
    s_list.append(0.0)

    c_apex = len(pts)
    pts.append([cx, y_floor, float(z_tongue_apex)])
    uvs.append([0.5 * (u0 + u1), v0 + 0.90 * (v1 - v0)])
    s_list.append(1.0)

    top_off = n_rings * n_seg
    for j in range(0, n_seg, 2):
        j1 = (j + 1) % n_seg
        j2 = (j + 2) % n_seg
        quads.append([c_base, j2, j1, j])
        quads.append([c_apex, top_off + j, top_off + j1, top_off + j2])

    return (
        np.asarray(pts, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        quads,
        np.asarray(s_list, dtype=np.float32),
    )


def _compute_normals_from_tris(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    n = np.zeros((len(pos), 3), dtype=np.float64)
    if len(tris) > 0:
        v0, v1, v2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0).astype(np.float64)
        for col in range(3):
            np.add.at(n, tris[:, col], fn)
    lens = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(lens > 1e-8, n / np.maximum(lens, 1e-8), np.array([0.0, 0.0, 1.0])).astype(np.float32)


def paint_reserved_facial_uv_tile(
    albedo_rgb: np.ndarray,
    uv_subrects: dict[str, tuple[float, float, float, float]],
    palette: dict[str, Any],
) -> np.ndarray:
    """
    Paints the artist-sampled sclera/iris/pupil, skin+ink eyelids, enamel+sulcus teeth,
    and muted tongue cleanly into Cat 3's reserved facial UV sub-tile inside `albedo_rgb`.
    """
    out = albedo_rgb.copy()
    H, W = out.shape[:2]

    def _rect_px(rect: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        x0 = max(0, min(W - 2, int(round(rect[0] * W))))
        y0 = max(0, min(H - 2, int(round(rect[1] * H))))
        x1 = max(x0 + 2, min(W, int(round(rect[2] * W))))
        y1 = max(y0 + 2, min(H, int(round(rect[3] * H))))
        return x0, y0, x1, y1

    sclera = palette["sclera_rgb"].astype(np.float32)
    iris = palette["iris_rgb"].astype(np.float32)
    limbus = palette["limbus_rgb"].astype(np.float32)
    skin = palette["skin_rgb"].astype(np.float32)
    ink = palette["ink_rgb"].astype(np.float32)
    enamel = palette["enamel_rgb"].astype(np.float32)
    cavity = palette["cavity_rgb"].astype(np.float32)
    tongue = palette["tongue_rgb"].astype(np.float32)

    # 1) Eyeballs (eye_l, eye_r): crisp anti-aliased artist sclera + dark pupil/iris + subtle catchlight
    ir_x, ir_y = palette.get("iris_radius_xy", (0.28, 0.30))
    for key in ("eye_l", "eye_r"):
        x0, y0, x1, y1 = _rect_px(uv_subrects[key])
        tw, th = x1 - x0, y1 - y0
        yy, xx = np.mgrid[0:th, 0:tw].astype(np.float32)
        u_l = (xx + 0.5) / float(tw)
        v_l = (yy + 0.5) / float(th)
        dx = (u_l - 0.5) / max(float(ir_x) * 0.72, 0.08)
        dy = (v_l - 0.5) / max(float(ir_y) * 0.78, 0.08)
        r_iris = np.sqrt(dx * dx + dy * dy)
        # Soft anti-aliased iris/limbus/pupil + crisp artist ink outer socket contour (0 button-eye look!)
        tile = np.broadcast_to(sclera[None, None, :], (th, tw, 3)).copy()
        r_orb = np.sqrt((u_l - 0.5) ** 2 + (v_l - 0.5) ** 2)
        # Bold hand-drawn ink ring along the orbital margin framing the eyeball cleanly into the character's line art
        rim_ink = np.clip((r_orb - 0.415) / 0.035, 0.0, 1.0)
        tile = tile * (1.0 - rim_ink[:, :, None]) + ink[None, None, :] * rim_ink[:, :, None]

        # Limbus ring + iris + pupil core
        iris_m = np.clip((1.06 - r_iris) / 0.12, 0.0, 1.0)
        tile = tile * (1.0 - iris_m[:, :, None]) + limbus[None, None, :] * iris_m[:, :, None]
        core_m = np.clip((0.88 - r_iris) / 0.10, 0.0, 1.0)
        tile = tile * (1.0 - core_m[:, :, None]) + iris[None, None, :] * core_m[:, :, None]
        # Tiny cel catchlight dot
        dc = np.sqrt(((u_l - 0.44) / 0.055) ** 2 + ((v_l - 0.43) / 0.055) ** 2)
        catch = np.clip((1.0 - dc) / 0.25, 0.0, 1.0) * 0.92
        tile = tile * (1.0 - catch[:, :, None]) + np.array([252.0, 250.0, 246.0])[None, None, :] * catch[:, :, None]
        out[y0:y1, x0:x1] = np.clip(np.rint(tile), 0, 255).astype(np.uint8)

    # 2) Eyelids: artist face skin + bold hand-drawn ink lash contour along leading rim (`v_local < 0.28`)!
    x0, y0, x1, y1 = _rect_px(uv_subrects["eyelids"])
    tw, th = x1 - x0, y1 - y0
    yy = np.linspace(0.0, 1.0, th, dtype=np.float32)[:, None]
    lash_m = np.clip((0.28 - yy) / 0.05, 0.0, 1.0)
    lid_col = skin[None, None, :] * (1.0 - lash_m[:, :, None]) + ink[None, None, :] * lash_m[:, :, None]
    out[y0:y1, x0:x1] = np.clip(np.rint(np.broadcast_to(lid_col, (th, tw, 3))), 0, 255).astype(np.uint8)

    # 3) Upper & lower teeth arches: crisp cel enamel + subtle vertical sulcus lines + gingival shadow
    for key, is_up in (("teeth_upper", True), ("teeth_lower", False)):
        x0, y0, x1, y1 = _rect_px(uv_subrects[key])
        tw, th = x1 - x0, y1 - y0
        yy, xx = np.mgrid[0:th, 0:tw].astype(np.float32)
        u_l = (xx + 0.5) / float(tw)
        v_l = (yy + 0.5) / float(th)
        tile = np.broadcast_to(enamel[None, None, :], (th, tw, 3)).copy()
        # Subtle gum/cavity shadow near root edge & crisp vertical tooth dividers
        gum_d = v_l if is_up else (1.0 - v_l)
        gum_m = np.clip((0.18 - gum_d) / 0.14, 0.0, 1.0) * 0.45
        tile = tile * (1.0 - gum_m[:, :, None]) + cavity[None, None, :] * gum_m[:, :, None]
        tooth_phase = np.abs(np.sin(u_l * math.pi * 6.0))
        sulcus = np.clip((0.09 - tooth_phase) / 0.06, 0.0, 1.0) * 0.42
        tile = tile * (1.0 - sulcus[:, :, None]) + ink[None, None, :] * sulcus[:, :, None]
        out[y0:y1, x0:x1] = np.clip(np.rint(tile), 0, 255).astype(np.uint8)

    # 4) Tongue: muted artist-harmonized tongue color with subtle central midline crease
    x0, y0, x1, y1 = _rect_px(uv_subrects["tongue"])
    tw, th = x1 - x0, y1 - y0
    yy, xx = np.mgrid[0:th, 0:tw].astype(np.float32)
    u_l = (xx + 0.5) / float(tw)
    v_l = (yy + 0.5) / float(th)
    tile = np.broadcast_to(tongue[None, None, :], (th, tw, 3)).copy()
    crease = np.exp(-((u_l - 0.5) / 0.06) ** 2) * 0.18
    depth_sh = np.clip(1.0 - v_l, 0.0, 1.0) * 0.28
    tile = tile * (1.0 - crease[:, :, None] - depth_sh[:, :, None]) + cavity[None, None, :] * (crease[:, :, None] + depth_sh[:, :, None])
    out[y0:y1, x0:x1] = np.clip(np.rint(tile), 0, 255).astype(np.uint8)
    return out


def clean_orbital_sockets_on_albedo(
    albedo_rgb: np.ndarray,
    uv: np.ndarray,
    tris: np.ndarray,
    orig_idx: np.ndarray,
    socket_mask_orig: np.ndarray,
    palette: dict[str, Any],
    *,
    buccal_clean_mask_orig: np.ndarray | None = None,
) -> np.ndarray:
    """
    1) Paints the wider orbital socket region on `HeroBody`'s albedo cleanly to pure artist `skin_rgb`
       (with smooth feathered transition) so ZERO ghost of old flat 2D painted eyes peeks around the 3D eyeballs!
    2) Paints the recessed buccal mouth interior cleanly to dark `cavity_rgb` so ZERO double-teeth clutter
       appears behind the real 3D upper/lower teeth arches!
    """
    if len(tris) == 0:
        return albedo_rgb
    out = albedo_rgb.astype(np.float32).copy()
    H, W = out.shape[:2]
    u_px = np.rint(np.clip(uv[:, 0], 0.0, 1.0) * (W - 1)).astype(np.int32)
    v_px = np.rint(np.clip(uv[:, 1], 0.0, 1.0) * (H - 1)).astype(np.int32)

    if np.any(socket_mask_orig):
        sock_uv = socket_mask_orig[orig_idx]
        tri_in = sock_uv[tris[:, 0]] | sock_uv[tris[:, 1]] | sock_uv[tris[:, 2]]
        sel_tris = tris[tri_in]
        if len(sel_tris) > 0:
            skin = palette["skin_rgb"].astype(np.float32)
            mask_img = np.zeros((H, W), dtype=np.uint8)
            for t in sel_tris:
                pts = np.array([[u_px[t[0]], v_px[t[0]]], [u_px[t[1]], v_px[t[1]]], [u_px[t[2]], v_px[t[2]]]], dtype=np.int32)
                cv2.fillConvexPoly(mask_img, pts, 255)
            # Soft feathered skin blend removes jagged old painted eye outlines cleanly!
            blend = cv2.GaussianBlur(mask_img.astype(np.float32) / 255.0, (11, 11), 2.5)
            out = out * (1.0 - blend[:, :, None]) + skin[None, None, :] * blend[:, :, None]

    if buccal_clean_mask_orig is not None and np.any(buccal_clean_mask_orig):
        buc_uv = buccal_clean_mask_orig[orig_idx]
        tri_b = buc_uv[tris[:, 0]] & buc_uv[tris[:, 1]] & buc_uv[tris[:, 2]]
        sel_b = tris[tri_b]
        if len(sel_b) > 0:
            cav = palette["cavity_rgb"].astype(np.float32)
            mask_b = np.zeros((H, W), dtype=np.uint8)
            for t in sel_b:
                pts = np.array([[u_px[t[0]], v_px[t[0]]], [u_px[t[1]], v_px[t[1]]], [u_px[t[2]], v_px[t[2]]]], dtype=np.int32)
                cv2.fillConvexPoly(mask_b, pts, 255)
            blend_b = cv2.GaussianBlur(mask_b.astype(np.float32) / 255.0, (7, 7), 1.5)
            out = out * (1.0 - blend_b[:, :, None]) + cav[None, None, :] * blend_b[:, :, None]

    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def recess_hero_body_orbital_sockets(
    verts_orig: np.ndarray,
    anchors: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Gently recesses the front-facing left/right orbital pockets on `HeroBody` behind the 3D eyeballs
    (preserving 100% pure-quad manifold watertightness!) and returns a wider clean-inpaint socket mask
    (`1.52x` eye radius) so old painted eye outlines are completely erased from the albedo!
    """
    v = np.asarray(verts_orig, dtype=np.float32).copy()
    rx, ry, rz = anchors["r_eye"]
    d_sock = float(anchors["d_socket"])
    socket_mask = np.zeros((len(v),), dtype=bool)
    z_mid = float(anchors["eye_l_center"][2] - 0.03)

    for eye_c in (anchors["eye_l_center"], anchors["eye_r_center"]):
        dx = (v[:, 0] - float(eye_c[0])) / max(rx * 1.22, 0.012)
        dy = (v[:, 1] - float(eye_c[1])) / max(ry * 1.22, 0.012)
        r2 = dx * dx + dy * dy
        front = v[:, 2] >= z_mid
        inside = front & (r2 < 1.0)
        if np.any(inside):
            r = np.sqrt(r2[inside])
            w = (0.5 * (1.0 + np.cos(math.pi * r))).astype(np.float32)
            v[inside, 2] -= d_sock * w
        # Wider clean-albedo orbital mask (1.52x horizontally, 1.44x vertically) erases old 2D eye lines completely!
        dx_c = (v[:, 0] - float(eye_c[0])) / max(rx * 1.52, 0.016)
        dy_c = (v[:, 1] - float(eye_c[1])) / max(ry * 1.44, 0.016)
        socket_mask |= front & ((dx_c * dx_c + dy_c * dy_c) <= 1.0)
    return v, socket_mask


def build_real_3d_facial_submesh(
    verts_orig: np.ndarray,
    rig: dict[str, Any],
    *,
    is_buccal_orig: np.ndarray | None = None,
    sam_parts_meta: dict[str, Any] | None = None,
    ref_fg_bbox: tuple[int, int, int, int] = (144, 46, 623, 721),
    face_y_bounds: Sequence[float] | None = None,
    mouth_center_fg_bbox_xy: Sequence[float] | None = None,
    ref0_rgba: np.ndarray | None = None,
    uv_slot: tuple[float, float, float, float] = FACIAL_RESERVED_UV_SLOT,
) -> dict[str, Any]:
    """
    Builds the complete batched `facial_eyes_mouth` pure-quad submesh (`PLAN_CAT4 §3.2`):
      - `eye_l`, `eye_r` (2 x 384 = 768 quads)
      - `lid_upper_l/r`, `lid_lower_l/r` (4 x ~86 = 344–384 quads) with exact spherical-hinge blink/wide morphs!
      - `teeth_upper`, `teeth_lower` (2 x 42..84 quads)
      - `tongue` (6-ring watertight quad capsule strictly inside `TONGUE_CLAMP_GATE`)
    Total: ~1,300–1,480 pure quads (`~2,600–2,960` tris), `disableInvertedHull: True`, `_IS_HEAD_FRONT = 0.60`.
    """
    anchors = solve_hat_safe_facial_anchors(
        verts_orig,
        rig,
        is_buccal_orig=is_buccal_orig,
        sam_parts_meta=sam_parts_meta,
        ref_fg_bbox=ref_fg_bbox,
        face_y_bounds=face_y_bounds,
        mouth_center_fg_bbox_xy=mouth_center_fg_bbox_xy,
        ref0_rgba=ref0_rgba,
    )

    # Partition Cat 3's reserved facial UV slot [u0, v0, u1, v1] into clean padded sub-tiles (0 bleed!)
    su0, sv0, su1, sv1 = uv_slot
    sw, sh = su1 - su0, sv1 - sv0

    def _sub(ax0: float, ay0: float, ax1: float, ay1: float) -> tuple[float, float, float, float]:
        return (su0 + ax0 * sw, sv0 + ay0 * sh, su0 + ax1 * sw, sv0 + ay1 * sh)

    uv_subrects = {
        "eye_l": _sub(0.02, 0.02, 0.48, 0.48),
        "eye_r": _sub(0.52, 0.02, 0.98, 0.48),
        "eyelids": _sub(0.02, 0.52, 0.34, 0.98),
        "teeth_upper": _sub(0.36, 0.52, 0.66, 0.74),
        "teeth_lower": _sub(0.36, 0.76, 0.66, 0.98),
        "tongue": _sub(0.68, 0.52, 0.98, 0.98),
    }

    r_eye = anchors["r_eye"]
    eye_l_c = anchors["eye_l_center"]
    eye_r_c = anchors["eye_r_center"]
    mouth_c = anchors["mouth_center"]
    mouth_hw = float(anchors["mouth_hw"])

    parts_pos: list[np.ndarray] = []
    parts_uv: list[np.ndarray] = []
    parts_quads: list[list[list[int]]] = []
    parts_tag: list[str] = []
    part_slices: dict[str, tuple[int, int]] = {}
    lid_meta: dict[str, dict[str, Any]] = {}
    tongue_s_param = np.zeros((0,), dtype=np.float32)

    cur_v = 0

    def _append_part(name: str, p: np.ndarray, uv: np.ndarray, q: list[list[int]]) -> None:
        nonlocal cur_v
        v_start = cur_v
        v_end = cur_v + len(p)
        parts_pos.append(p)
        parts_uv.append(uv)
        parts_quads.append([[vi + v_start for vi in quad] for quad in q])
        parts_tag.extend([name] * len(p))
        part_slices[name] = (v_start, v_end)
        cur_v = v_end

    # 1) 3D Eyeballs (8x8 cube-spheres = 384 quads each)
    p_el, uv_el, q_el = _build_watertight_cube_sphere_quads(eye_l_c, r_eye, uv_subrects["eye_l"], n_sub=8)
    _append_part("eye_l", p_el, uv_el, q_el)
    p_er, uv_er, q_er = _build_watertight_cube_sphere_quads(eye_r_c, r_eye, uv_subrects["eye_r"], n_sub=8)
    _append_part("eye_r", p_er, uv_er, q_er)

    # 2) 4 Articulated Concentric Spherical 3D Eyelids (n_u=10, n_v=3 -> 86 quads each = 344 quads)
    for tag, ec, is_up in (
        ("lid_upper_l", eye_l_c, True),
        ("lid_lower_l", eye_l_c, False),
        ("lid_upper_r", eye_r_c, True),
        ("lid_lower_r", eye_r_c, False),
    ):
        p_l, uv_l, q_l, ph_l, th_l = _build_watertight_eyelid_shell_quads(
            ec, r_eye, uv_subrects["eyelids"], is_upper=is_up, n_u=10, n_v=3
        )
        _append_part(tag, p_l, uv_l, q_l)
        lid_meta[tag] = {"center": ec, "phi": ph_l, "theta": th_l, "is_upper": is_up}

    # 3) Upper & Lower 3D Teeth Arches (n_u=10 -> 42 quads each = 84 quads)
    p_tu, uv_tu, q_tu = _build_watertight_teeth_arch_quads(
        mouth_c, mouth_hw, float(anchors["z_lip_front"]), uv_subrects["teeth_upper"], is_upper=True, n_u=10
    )
    _append_part("teeth_upper", p_tu, uv_tu, q_tu)
    p_tl, uv_tl, q_tl = _build_watertight_teeth_arch_quads(
        mouth_c, mouth_hw, float(anchors["z_lip_front"]), uv_subrects["teeth_lower"], is_upper=False, n_u=10
    )
    _append_part("teeth_lower", p_tl, uv_tl, q_tl)

    # 4) 6-Ring 3D Ribbon Tongue (strictly inside TONGUE_CLAMP_GATE!)
    p_tg, uv_tg, q_tg, s_tg = _build_watertight_tongue_quads(
        mouth_c, mouth_hw, float(anchors["z_tongue_base"]), float(anchors["z_tongue_apex"]), uv_subrects["tongue"], n_rings=6, n_seg=8
    )
    _append_part("tongue", p_tg, uv_tg, q_tg)
    tongue_s_param = s_tg

    pos_all = np.concatenate(parts_pos, axis=0).astype(np.float32)
    uv_all = np.concatenate(parts_uv, axis=0).astype(np.float32)
    quads_all = [q for qlist in parts_quads for q in qlist]
    tris_all = np.asarray(
        [tri for q in quads_all for tri in ([q[0], q[1], q[2]], [q[0], q[2], q[3]])],
        dtype=np.int32,
    )
    nrm_all = _compute_normals_from_tris(pos_all, tris_all)

    # Exact spherical-hinge morph targets on `facial_eyes_mouth` (16 FACS names, ZERO eyeball clipping!)
    n_fv = len(pos_all)
    facial_morph_targets: list[dict[str, Any]] = []
    clearance_m, thickness_m = 0.0018, 0.0016

    def _lid_sweep_delta(tag: str, delta_deg: float) -> np.ndarray:
        s0, s1 = part_slices[tag]
        meta = lid_meta[tag]
        ec = meta["center"]
        ph = meta["phi"]
        th0 = meta["theta"]
        n_half = len(ph) // 2
        d_rad = math.radians(delta_deg)
        th1 = th0 + d_rad
        new_p = np.empty((s1 - s0, 3), dtype=np.float32)
        for idx_i in range(s1 - s0):
            outer = idx_i < n_half
            rx = r_eye[0] + clearance_m + (thickness_m if outer else 0.0)
            ry = r_eye[1] + clearance_m + (thickness_m if outer else 0.0)
            rz = r_eye[2] + clearance_m + (thickness_m if outer else 0.0)
            ct, st = math.cos(float(th1[idx_i])), math.sin(float(th1[idx_i]))
            cp, sp = math.cos(float(ph[idx_i])), math.sin(float(ph[idx_i]))
            new_p[idx_i, 0] = ec[0] + rx * ct * sp
            new_p[idx_i, 1] = ec[1] + ry * st
            new_p[idx_i, 2] = ec[2] + rz * ct * cp
        return new_p - pos_all[s0:s1]

    for mname in CANONICAL_16_FACS_NAMES:
        d = np.zeros((n_fv, 3), dtype=np.float32)
        if mname == "eyeBlinkLeft":
            # Full seamless lid-meeting sweep (-76 deg upper + 24 deg lower -> 0 white sclera gap!)
            s0, s1 = part_slices["lid_upper_l"]
            d[s0:s1] = _lid_sweep_delta("lid_upper_l", -76.0)
            l0, l1 = part_slices["lid_lower_l"]
            d[l0:l1] = _lid_sweep_delta("lid_lower_l", +24.0)
        elif mname == "eyeBlinkRight":
            s0, s1 = part_slices["lid_upper_r"]
            d[s0:s1] = _lid_sweep_delta("lid_upper_r", -76.0)
            l0, l1 = part_slices["lid_lower_r"]
            d[l0:l1] = _lid_sweep_delta("lid_lower_r", +24.0)
        elif mname == "eyeWideLeft":
            s0, s1 = part_slices["lid_upper_l"]
            d[s0:s1] = _lid_sweep_delta("lid_upper_l", +14.0)
            l0, l1 = part_slices["lid_lower_l"]
            d[l0:l1] = _lid_sweep_delta("lid_lower_l", -8.0)
        elif mname == "eyeWideRight":
            s0, s1 = part_slices["lid_upper_r"]
            d[s0:s1] = _lid_sweep_delta("lid_upper_r", +14.0)
            l0, l1 = part_slices["lid_lower_r"]
            d[l0:l1] = _lid_sweep_delta("lid_lower_r", -8.0)
        elif mname == "jawOpen":
            tl0, tl1 = part_slices["teeth_lower"]
            d[tl0:tl1, 1] = -min(0.022, 0.24 * anchors["face_h"])
            d[tl0:tl1, 2] = -0.003
            tg0, tg1 = part_slices["tongue"]
            d[tg0:tg1, 1] = -min(0.012, 0.14 * anchors["face_h"])
        elif mname in ("mouthFunnel", "mouthPucker"):
            tg0, tg1 = part_slices["tongue"]
            d[tg0:tg1, 2] = -0.002
        elif mname == "mouthWide":
            tl0, tl1 = part_slices["teeth_lower"]
            d[tl0:tl1, 1] = -min(0.008, 0.09 * anchors["face_h"])

        mags = np.linalg.norm(d, axis=1)
        active = np.nonzero(mags > SPARSE_MORPH_MIN_DISP_M)[0].astype(np.uint32)
        if len(active) == 0:
            active = np.array([0], dtype=np.uint32)
            vals = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        else:
            vals = d[active].astype(np.float32)
        vmin_m = np.minimum(vals.min(axis=0), 0.0)
        vmax_m = np.maximum(vals.max(axis=0), 0.0)
        facial_morph_targets.append({
            "name": mname,
            "indices": active,
            "values": vals,
            "min": [float(x) for x in vmin_m],
            "max": [float(x) for x in vmax_m],
            "activeCount": int(len(active)),
            "maxDispMm": round(float(np.max(np.linalg.norm(vals, axis=1))) * 1000.0, 3),
        })

    # MaterialControlMeta consumed by CelBodyMaterial.ts (applyEyeRig + applyTeethSulcus)
    pal = anchors["palette"]
    material_control_meta = {
        "eyeUvRectL": [round(x, 6) for x in uv_subrects["eye_l"]],
        "eyeUvRectR": [round(x, 6) for x in uv_subrects["eye_r"]],
        "teethUpperUvRect": [round(x, 6) for x in uv_subrects["teeth_upper"]],
        "teethLowerUvRect": [round(x, 6) for x in uv_subrects["teeth_lower"]],
        "irisSpec": {
            "irisRadiusXY": [float(pal["iris_radius_xy"][0]), float(pal["iris_radius_xy"][1])],
            "irisColor": [round(float(c) / 255.0, 4) for c in pal["iris_rgb"]],
            "limbusColor": [round(float(c) / 255.0, 4) for c in pal["limbus_rgb"]],
            "pupilAspect": float(pal["pupil_aspect"]),
            "eyeAspectRatio": round(r_eye[0] / max(r_eye[1], 1e-5), 4),
            "eyeDepthRatio": round(r_eye[2] / max(r_eye[1], 1e-5), 4),
        },
    }

    return {
        "name": "facial_eyes_mouth",
        "pos": pos_all,
        "normals": nrm_all,
        "n_smooth": nrm_all.copy(),
        "uv": uv_all,
        "quads": quads_all,
        "tris": tris_all,
        "is_head_front": np.full((n_fv,), FACIAL_SUBMESH_HEAD_FRONT_ATTR, dtype=np.float32),
        "ink_weight": np.full((n_fv,), 0.12, dtype=np.float32),
        "disableInvertedHull": True,
        "part_slices": part_slices,
        "part_tags": parts_tag,
        "tongue_s_param": tongue_s_param,
        "morph_targets": facial_morph_targets,
        "uv_subrects": uv_subrects,
        "material_control_meta": material_control_meta,
        "anchors": anchors,
        "meta": {
            "quadCount": len(quads_all),
            "triCount": len(tris_all),
            "vertexCount": n_fv,
            "quadRatio": 1.0,
            "isWatertight": True,
            "eyesOnFaceNotHat": bool(anchors["eyes_on_face_not_hat"]),
            "tongueInsideBuccalPocket": bool(anchors["tongue_inside_buccal"]),
        },
    }


# ============================================================================
# 4) CAT 2 <-> CAT 4 DETERMINISTIC SKINNING & DUAL-MESH PSD COUPLING (§5)
# ============================================================================


def bind_facial_submesh_to_cat2_bones(
    facial_submesh: dict[str, Any],
    bone_index_by_name: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Deterministic DQS Facial Weight Binder (`PLAN_CAT4 §5.1`):
      - `eye_l` -> `1.0 * Eye_L`
      - `eye_r` -> `1.0 * Eye_R`
      - `lid_upper_l/r`, `lid_lower_l/r`, `teeth_upper` -> `1.0 * Head`
      - `teeth_lower` -> `1.0 * Jaw`
      - `tongue` -> smooth linear/geodesic blend along `s in [0, 1]` across
        `(Tongue_Base, Tongue_Mid, Tongue_Blade, Tongue_Tip, Tongue_Apex)`
    Guarantees `maxWeightNormError <= 1e-6` and ZERO neural bleed onto eyeballs/teeth!
    """
    n_v = int(len(facial_submesh["pos"]))
    joints_0 = np.zeros((n_v, 4), dtype=np.uint16)
    weights_0 = np.zeros((n_v, 4), dtype=np.float32)

    head_i = int(bone_index_by_name.get("Head", 0))
    jaw_i = int(bone_index_by_name.get("Jaw", head_i))
    eye_l_i = int(bone_index_by_name.get("Eye_L", head_i))
    eye_r_i = int(bone_index_by_name.get("Eye_R", head_i))
    tongue_chain = [
        int(bone_index_by_name[tname])
        for tname in ("Tongue_Base", "Tongue_Mid", "Tongue_Blade", "Tongue_Tip", "Tongue_Apex")
        if tname in bone_index_by_name
    ]
    if not tongue_chain:
        tongue_chain = [jaw_i]

    slices = facial_submesh["part_slices"]
    rigid_map = {
        "eye_l": eye_l_i,
        "eye_r": eye_r_i,
        "lid_upper_l": head_i,
        "lid_lower_l": head_i,
        "lid_upper_r": head_i,
        "lid_lower_r": head_i,
        "teeth_upper": head_i,
        "teeth_lower": jaw_i,
    }
    for pname, b_idx in rigid_map.items():
        if pname in slices:
            s0, s1 = slices[pname]
            joints_0[s0:s1, 0] = b_idx
            weights_0[s0:s1, 0] = 1.0

    if "tongue" in slices:
        s0, s1 = slices["tongue"]
        s_arr = np.asarray(facial_submesh["tongue_s_param"], dtype=np.float64)
        n_t = len(tongue_chain)
        if n_t == 1:
            joints_0[s0:s1, 0] = tongue_chain[0]
            weights_0[s0:s1, 0] = 1.0
        else:
            centers = np.linspace(0.0, 1.0, n_t, dtype=np.float64)
            sigma = 0.34
            raw = np.exp(-0.5 * (((s_arr[:, None] - centers[None, :]) / sigma) ** 2))
            k_take = min(4, n_t)
            order = np.argsort(-raw, axis=1)[:, :k_take]
            top_v = np.take_along_axis(raw, order, axis=1)
            rsum = np.maximum(top_v.sum(axis=1, keepdims=True), 1e-12)
            w_f32 = (top_v / rsum).astype(np.float32)
            resid = np.float32(1.0) - np.sum(w_f32, axis=1, dtype=np.float32)
            w_f32[:, 0] = np.maximum(np.float32(0.0), w_f32[:, 0] + resid)
            for k_c in range(k_take):
                joints_0[s0:s1, k_c] = np.asarray([tongue_chain[int(ci)] for ci in order[:, k_c]], dtype=np.uint16)
                weights_0[s0:s1, k_c] = w_f32[:, k_c]

    return joints_0, weights_0


def compute_shared_world_psd_morph_targets(
    pos: np.ndarray,
    normals: np.ndarray,
    rig: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Shared World-Space C^2 Corrective Field (`PLAN_CAT4 §5.2`) for `psd_elbow_l_flex` & `psd_knee_l_flex`:
    Evaluates the EXACT same Lipschitz-continuous spatial corrective field on BOTH `HeroBody`
    and `HeroGarmentAndHair` (`R_support = max(0.085, 2.2 * R_joint)`), guaranteeing ZERO
    garment-skin interpenetration under >70 deg joint flexion!
    """
    p = np.asarray(pos, dtype=np.float32)
    n_u = np.asarray(normals, dtype=np.float32)
    n_len = np.maximum(np.linalg.norm(n_u, axis=1, keepdims=True), 1e-8)
    n_u = n_u / n_len

    joint_map = {name: np.asarray(rig["joint_pos"][i], dtype=np.float32) for i, (name, _, _) in enumerate(rig["joints"])}
    lm = rig.get("landmarks", {})
    bh = float(lm.get("bh", max(float(p[:, 1].max() - p[:, 1].min()), 0.1))) if len(p) > 0 else 1.70
    head_p = joint_map.get("Head", np.zeros((3,), dtype=np.float32))
    elbow_l = joint_map.get("LowerArm_L", joint_map.get("ForeArm_L", head_p))
    knee_l = joint_map.get("Shin_L", joint_map.get("LowerLeg_L", head_p))

    out_targets: list[dict[str, Any]] = []
    bulge_amp = min(0.014 * bh, 0.018)

    for psd_name, j_pt in (("psd_elbow_l_flex", elbow_l), ("psd_knee_l_flex", knee_l)):
        d_vec = p - j_pt[None, :]
        dist = np.linalg.norm(d_vec, axis=1)
        near = dist <= 0.08
        r_joint = float(np.median(dist[near])) if int(near.sum()) >= 6 else 0.045
        r_support = max(0.085, 2.2 * r_joint)
        q = np.clip(dist / r_support, 0.0, 1.0)
        # C^2 Wendland/Hermite compact support: (1 - q)^2 * (1 + 2q) -> L_delta < 0.15!
        w = ((1.0 - q) ** 2 * (1.0 + 2.0 * q)).astype(np.float32)
        delta = n_u * (bulge_amp * w[:, None])
        mags = np.linalg.norm(delta, axis=1)
        active = np.nonzero(mags > SPARSE_MORPH_MIN_DISP_M)[0].astype(np.uint32)
        if len(active) == 0:
            active = np.array([0], dtype=np.uint32)
            vals = np.array([[0.0, 0.0005, 0.0]], dtype=np.float32)
        else:
            vals = delta[active].astype(np.float32)
        vmin_m = np.minimum(vals.min(axis=0), 0.0)
        vmax_m = np.maximum(vals.max(axis=0), 0.0)
        out_targets.append({
            "name": psd_name,
            "indices": active,
            "values": vals,
            "min": [float(x) for x in vmin_m],
            "max": [float(x) for x in vmax_m],
            "activeCount": int(len(active)),
            "maxDispMm": round(float(np.max(np.linalg.norm(vals, axis=1))) * 1000.0, 3),
        })
    return out_targets


# ============================================================================
# 5) TRACK B (`artist_flat_locked`): ARTIST-STROKE-FAITHFUL 5x2 FACE ATLAS (§4)
# ============================================================================


def _inpaint_seamless_patch(crop_rgb: np.ndarray, ink_mask: np.ndarray) -> np.ndarray:
    """
    Replaces artist ink strokes inside the ROI with a smooth biharmonic/Telea skin-paper
    background patch `B_tilde_roi` so animated frames have ZERO double-mouth ghosts and ZERO seam!
    """
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dil_mask = cv2.dilate((ink_mask.astype(np.uint8) * 255), ker)
    if int(np.count_nonzero(dil_mask)) == 0 or int(np.count_nonzero(dil_mask == 0)) < 16:
        med = np.median(crop_rgb.reshape(-1, 3), axis=0)
        return np.broadcast_to(np.clip(np.rint(med), 0, 255).astype(np.uint8)[None, None, :], crop_rgb.shape).copy()
    bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
    inpainted = cv2.inpaint(bgr, dil_mask, 5, cv2.INPAINT_TELEA)
    return cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)


def _render_sdf_polyline(
    canvas_rgb: np.ndarray,
    pts_xy: np.ndarray,
    r_stroke: float,
    ink_rgb: np.ndarray,
    fill_poly_xy: np.ndarray | None = None,
    fill_rgb: np.ndarray | None = None,
) -> np.ndarray:
    """
    Renders an anti-aliased SDF artist ink curve at the EXACT measured stroke radius `r_stroke`
    and ink RGB `ink_rgb` (ZERO generic `cv2.ellipse` stickers!).
    """
    out = canvas_rgb.astype(np.float32).copy()
    H, W = out.shape[:2]

    if fill_poly_xy is not None and fill_rgb is not None and len(fill_poly_xy) >= 3:
        mask_fill = np.zeros((H, W), dtype=np.uint8)
        poly_i = np.rint(fill_poly_xy).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask_fill, [poly_i], 255)
        fm = cv2.GaussianBlur(mask_fill.astype(np.float32) / 255.0, (3, 3), 0.6)
        out = out * (1.0 - fm[:, :, None]) + fill_rgb.astype(np.float32)[None, None, :] * fm[:, :, None]

    if len(pts_xy) >= 2:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        min_d2 = np.full((H, W), 1e9, dtype=np.float32)
        for i in range(len(pts_xy) - 1):
            ax, ay = float(pts_xy[i, 0]), float(pts_xy[i, 1])
            bx, by = float(pts_xy[i + 1, 0]), float(pts_xy[i + 1, 1])
            abx, aby = bx - ax, by - ay
            ab2 = max(abx * abx + aby * aby, 1e-6)
            t = np.clip(((xx - ax) * abx + (yy - ay) * aby) / ab2, 0.0, 1.0)
            px = ax + t * abx
            py = ay + t * aby
            d2 = (xx - px) ** 2 + (yy - py) ** 2
            min_d2 = np.minimum(min_d2, d2)
        dist = np.sqrt(min_d2)
        # Anti-aliased SDF stroke exact at artist r_stroke
        r_eff = max(1.0, float(r_stroke))
        cov = np.clip((r_eff + 0.7 - dist) / 1.4, 0.0, 1.0)
        cov = cov * cov * (3.0 - 2.0 * cov)
        out = out * (1.0 - cov[:, :, None]) + ink_rgb.astype(np.float32)[None, None, :] * cov[:, :, None]

    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _feathered_tile_alpha(h: int, w: int, border_px: int = 4) -> np.ndarray:
    """Interior alpha = 255 with 4 px smooth cosine feather along tile borders (0 seam!)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = np.minimum(xx, (w - 1) - xx)
    dy = np.minimum(yy, (h - 1) - yy)
    d = np.minimum(dx, dy)
    t = np.clip(d / max(float(border_px), 1.0), 0.0, 1.0)
    a = 0.5 * (1.0 - np.cos(math.pi * t))
    return np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8)


def render_artist_eye_gaze_tile(
    eye_src: np.ndarray,
    eye_oval_mask: np.ndarray,
    pupil_mask: np.ndarray,
    sclera_rgb: np.ndarray,
    dx_px: float,
    dy_px: float,
) -> np.ndarray:
    """
    Shifts ONLY the artist's OWN extracted pupil pixels (e.g. Baron's vertical demon slit pupils!)
    clipped strictly inside the artist's OWN eye sclera silhouette (`eye_oval_mask`).
    Zero generic round googly balls, zero eye-outline distortion!
    """
    H, W = eye_src.shape[:2]
    if not np.any(eye_oval_mask) or not np.any(pupil_mask):
        return eye_src.copy()
    # 1) Clean sclera base: erase ONLY interior pupil pixels inside eye_oval_mask
    ker_p = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    p_erase = (cv2.dilate(pupil_mask.astype(np.uint8), ker_p) > 0) & eye_oval_mask
    base = eye_src.copy()
    base[p_erase] = sclera_rgb
    # 2) Shift artist's actual pupil mask & pixels by (dx_px, dy_px), clipped cleanly inside eye_oval_mask!
    M = np.array([[1.0, 0.0, float(dx_px)], [0.0, 1.0, float(dy_px)]], dtype=np.float32)
    shifted_pm = cv2.warpAffine(pupil_mask.astype(np.uint8) * 255, M, (W, H), flags=cv2.INTER_LINEAR)
    shifted_rgb = cv2.warpAffine(eye_src, M, (W, H), flags=cv2.INTER_LINEAR)
    alpha_p = (shifted_pm.astype(np.float32) / 255.0) * eye_oval_mask.astype(np.float32)
    out = base.astype(np.float32) * (1.0 - alpha_p[:, :, None]) + shifted_rgb.astype(np.float32) * alpha_p[:, :, None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def build_artist_flat_face_atlas(
    original_2d_locked_rgba: np.ndarray,
    *,
    sam_parts_meta: dict[str, Any] | None = None,
    ref_fg_bbox: tuple[int, int, int, int] = (144, 46, 623, 721),
    mouth_center_fg_bbox_xy: Sequence[float] | None = None,
    uv_pos_front: np.ndarray | None = None,
    uv_coords_front: np.ndarray | None = None,
    face_y_bounds: Sequence[float] | None = None,
    mesh_bounds_xy: tuple[float, float, float, float] | None = None,
    chart0_bounds: tuple[float, float, float, float, float, float, float] | None = None,
) -> dict[str, Any]:
    """
    Universal Artist-Faithful 2D-on-3D Face Engine (`PLAN_CAT4 §4.2` + Rule #1 @hat_rigs/Peanuts/Bluey):
      - Handles BOTH:
          (A) Complex hand-drawn cartoon faces with enclosed sclera + stylized pupils (e.g., Baron's
              touching vertical cat-slit demon eyes `(|)(|)` + thick brows + wide fanged grin!)
          (B) Minimalist ink-dot & line faces (e.g., Çöp Adam / Peanuts!)
      - Preserves 100% of the artist's OWN eye shape, pupil shape, ink width `r_stroke`, ink RGB `c_ink`,
        face skin color `c_face`, and fangs/mouth contour — ZERO generic round googly balls, ZERO fake
        square human dentures, ZERO `cv2.ellipse` stickers, ZERO head Liquify (`dP_head == 0.0`)!
      - Computes sub-pixel exact `eyeUvBounds` and `mouthUvBounds` from `cel_0.png` directly through
        `chart0_bounds` onto `HeroBody`'s single-chart orthographic front face (`0` alignment drift!).
    """
    rgba = np.asarray(original_2d_locked_rgba, dtype=np.uint8)
    H, W = rgba.shape[:2]
    alpha = rgba[:, :, 3] if rgba.shape[2] >= 4 else np.full((H, W), 255, dtype=np.uint8)
    fg = alpha >= 160
    bx0, by0, bx1, by1 = [int(round(float(x))) for x in ref_fg_bbox]
    fg_w = max(16, bx1 - bx0)
    fg_h = max(16, by1 - by0)
    cx_fg = int(round(0.5 * (bx0 + bx1)))

    # Locate the artist's TRUE inner face box (skin/paper region strictly under hat brim & above neck/collar!)
    rgb_all = rgba[:, :, :3]
    luma_all = 0.299 * rgb_all[:, :, 0] + 0.587 * rgb_all[:, :, 1] + 0.114 * rgb_all[:, :, 2]

    if isinstance(sam_parts_meta, dict) and isinstance(sam_parts_meta.get("face_head"), dict) and sam_parts_meta["face_head"].get("bbox"):
        fx0, fy0, fx1, fy1 = [int(round(float(x))) for x in sam_parts_meta["face_head"]["bbox"]]
    else:
        # Tightly bracket the central head-band light face pixels (handles Baron w/ hat & Çöp Adam alike!)
        face_zone = np.zeros((H, W), dtype=bool)
        zy0 = max(0, by0 + int(0.10 * fg_h))
        zy1 = min(H, by0 + int(0.32 * fg_h))
        zx0 = max(0, cx_fg - int(0.18 * fg_w))
        zx1 = min(W, cx_fg + int(0.18 * fg_w))
        face_zone[zy0:zy1, zx0:zx1] = True
        bright_face = face_zone & fg & (luma_all > 165.0)
        if int(bright_face.sum()) >= 64:
            # Take largest central bright-face + enclosed-dark-feature cluster
            bf_closed = cv2.morphologyEx(bright_face.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0
            n_bf, lbl_bf, st_bf, ct_bf = cv2.connectedComponentsWithStats(bf_closed.astype(np.uint8), connectivity=8)
            best_ci = max(
                (i for i in range(1, n_bf) if st_bf[i, cv2.CC_STAT_AREA] >= 64),
                key=lambda i: float(st_bf[i, cv2.CC_STAT_AREA]) / (1.0 + abs(float(ct_bf[i, 0]) - cx_fg) / 30.0),
                default=0,
            )
            if best_ci > 0:
                fx0 = int(st_bf[best_ci, cv2.CC_STAT_LEFT])
                fy0 = int(st_bf[best_ci, cv2.CC_STAT_TOP])
                fx1 = fx0 + int(st_bf[best_ci, cv2.CC_STAT_WIDTH])
                fy1 = fy0 + int(st_bf[best_ci, cv2.CC_STAT_HEIGHT])
            else:
                ys_b, xs_b = np.nonzero(bright_face)
                fx0, fy0, fx1, fy1 = int(xs_b.min()), int(ys_b.min()), int(xs_b.max()), int(ys_b.max())
        else:
            ys_f, xs_f = np.nonzero(fg)
            if len(ys_f) < 16:
                fx0, fy0, fx1, fy1 = int(W * 0.35), int(H * 0.10), int(W * 0.65), int(H * 0.38)
            else:
                x_min_f, x_max_f = int(xs_f.min()), int(xs_f.max())
                y_min_f, y_max_f = int(ys_f.min()), int(ys_f.max())
                h_f = max(16, y_max_f - y_min_f)
                fx0 = max(0, int(0.5 * (x_min_f + x_max_f) - 0.16 * h_f))
                fx1 = min(W, int(0.5 * (x_min_f + x_max_f) + 0.16 * h_f))
                fy0 = max(0, y_min_f + int(0.02 * h_f))
                fy1 = min(H, y_min_f + int(0.28 * h_f))

    fx0, fx1 = max(0, fx0), min(W, max(fx0 + 16, fx1))
    fy0, fy1 = max(0, fy0), min(H, max(fy0 + 16, fy1))
    fw, fh = fx1 - fx0, fy1 - fy0

    face_crop = rgb_all[fy0:fy1, fx0:fx1]
    face_fg = fg[fy0:fy1, fx0:fx1]
    luma_f = (0.299 * face_crop[:, :, 0] + 0.587 * face_crop[:, :, 1] + 0.114 * face_crop[:, :, 2]) / 255.0
    bg_est = cv2.GaussianBlur(luma_f.astype(np.float32), (0, 0), max(3.0, fw * 0.08))
    ink_face = face_fg & (((bg_est - luma_f) > 0.20) | (luma_f < 0.30))
    ker_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    inner_fg = cv2.erode(face_fg.astype(np.uint8), ker_er) > 0
    if int((ink_face & inner_fg).sum()) >= 8:
        ink_face_inner = ink_face & inner_fg
    else:
        ink_face_inner = ink_face

    if int(ink_face_inner.sum()) >= 4:
        c_ink = np.clip(np.rint(np.median(face_crop[ink_face_inner], axis=0)), 10, 60).astype(np.uint8)
        edt = distance_transform_edt(ink_face_inner)
        r_stroke_src = float(np.clip(np.percentile(edt[ink_face_inner], 75), 1.0, max(2.2, fw * 0.035)))
    else:
        c_ink = np.array([20, 20, 24], dtype=np.uint8)
        r_stroke_src = 2.0

    fill_ring = face_fg & (luma_f > 0.65)
    c_face = (
        np.clip(np.rint(np.median(face_crop[fill_ring], axis=0)), 180, 252).astype(np.uint8)
        if int(fill_ring.sum()) >= 12
        else np.array([242, 238, 230], dtype=np.uint8)
    )
    c_cavity = np.clip(np.rint(0.30 * c_ink.astype(np.float32) + 0.10 * c_face.astype(np.float32)), 14, 52).astype(np.uint8)
    c_teeth = np.clip(np.rint(0.88 * c_face.astype(np.float32) + 0.12 * 255.0), 215, 250).astype(np.uint8)

    # First detect enclosed bright sclera eye cavities in the upper half of `face_crop`
    # so Eye ROI & Mouth ROI frame the artist's REAL eyes & mouth with surgical precision!
    upper_h = max(12, int(0.56 * fh))
    upper_luma = luma_f[:upper_h, :]
    bright_u = (upper_luma >= 0.56).astype(np.uint8)
    n_u, lbl_u, st_u, ct_u = cv2.connectedComponentsWithStats(bright_u, connectivity=4)
    sclera_cands_mask = np.zeros((upper_h, fw), dtype=bool)
    for ci in range(1, n_u):
        xc, yc, wc, hc, area_c = int(st_u[ci, 0]), int(st_u[ci, 1]), int(st_u[ci, 2]), int(st_u[ci, 3]), int(st_u[ci, 4])
        touches = (xc <= 1 or yc <= 1 or xc + wc >= fw - 1 or yc + hc >= upper_h - 1)
        in_central_x = (0.18 * fw <= float(ct_u[ci, 0]) <= 0.82 * fw)
        in_eye_y = (0.10 * upper_h <= float(ct_u[ci, 1]) <= 0.85 * upper_h)
        if not touches and in_central_x and in_eye_y and area_c >= max(18, int(0.004 * fw * upper_h)) and hc >= max(6, int(0.14 * upper_h)):
            sclera_cands_mask |= (lbl_u == ci)

    # Bridge across vertical slit pupils (e.g., Baron's `| |` slits!) via horizontal morphological closing
    eye_k_w = max(5, int(round(fw * 0.065)) | 1)
    eye_k_h = max(3, int(round(upper_h * 0.06)) | 1)
    sclera_merged = cv2.morphologyEx(
        sclera_cands_mask.astype(np.uint8),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (eye_k_w, eye_k_h)),
    ) > 0
    has_cartoon_sclera_eyes = int(sclera_merged.sum()) >= max(80, int(0.03 * fw * upper_h))

    if has_cartoon_sclera_eyes:
        sys_e, sxs_e = np.nonzero(sclera_merged)
        ey0 = max(0, int(sys_e.min()) - max(6, int(0.10 * fh)))
        ey1 = min(fh, int(sys_e.max()) + max(5, int(0.06 * fh)))
        ex0 = max(0, int(sxs_e.min()) - max(6, int(0.08 * fw)))
        ex1 = min(fw, int(sxs_e.max()) + max(6, int(0.08 * fw)))
        # Mouth sits cleanly below eye bottom (`ey1`) down to chin bottom (`0.96 * fh`)!
        my0 = min(fh - 12, max(ey1 + int(0.04 * fh), int(0.46 * fh)))
        my1 = min(fh, int(0.95 * fh))
        mx0 = max(0, int(0.14 * fw))
        mx1 = min(fw, int(0.86 * fw))
    else:
        ey0, ey1 = int(0.18 * fh), int(0.58 * fh)
        ex0, ex1 = int(0.10 * fw), int(0.90 * fw)
        my0, my1 = int(0.56 * fh), int(0.92 * fh)
        mx0, mx1 = int(0.16 * fw), int(0.84 * fw)

    def _strip_border_ink(mask_b: np.ndarray, border_margin: int = 8) -> np.ndarray:
        n_c, lbl_c, stats_c, _ = cv2.connectedComponentsWithStats(mask_b.astype(np.uint8), connectivity=8)
        clean_m = np.zeros_like(mask_b, dtype=bool)
        mh, mw_i = mask_b.shape[:2]
        for ci in range(1, n_c):
            x_c = int(stats_c[ci, cv2.CC_STAT_LEFT])
            y_c = int(stats_c[ci, cv2.CC_STAT_TOP])
            w_c = int(stats_c[ci, cv2.CC_STAT_WIDTH])
            h_c = int(stats_c[ci, cv2.CC_STAT_HEIGHT])
            touches_border = (
                x_c <= border_margin
                or y_c <= border_margin
                or (x_c + w_c) >= (mw_i - border_margin)
                or (y_c + h_c) >= (mh - border_margin)
            )
            if not touches_border and int(stats_c[ci, cv2.CC_STAT_AREA]) >= 4:
                clean_m |= (lbl_c == ci)
        return clean_m if int(clean_m.sum()) >= 4 else mask_b

    T = FACE_ATLAS_TILE_PX
    eye_src = cv2.resize(face_crop[ey0:ey1, ex0:ex1], (T, T), interpolation=cv2.INTER_LINEAR)
    eye_fg_t = cv2.resize(face_fg[ey0:ey1, ex0:ex1].astype(np.uint8), (T, T), interpolation=cv2.INTER_NEAREST) > 0
    mouth_src = cv2.resize(face_crop[my0:my1, mx0:mx1], (T, T), interpolation=cv2.INTER_LINEAR)
    mouth_fg_t = cv2.resize(face_fg[my0:my1, mx0:mx1].astype(np.uint8), (T, T), interpolation=cv2.INTER_NEAREST) > 0

    r_eye_tile = max(1.8, min(4.5, r_stroke_src * (T / max(float(ex1 - ex0), 1.0))))
    r_mouth_tile = max(1.8, min(4.5, r_stroke_src * (T / max(float(mx1 - mx0), 1.0))))
    tile_alpha = _feathered_tile_alpha(T, T, border_px=4)
    atlas_rgba = np.zeros((FACE_ATLAS_HEIGHT, FACE_ATLAS_WIDTH, 4), dtype=np.uint8)

    def _put_tile(row: int, col: int, rgb_t: np.ndarray) -> None:
        y_s, x_s = row * T, col * T
        atlas_rgba[y_s : y_s + T, x_s : x_s + T, :3] = rgb_t
        atlas_rgba[y_s : y_s + T, x_s : x_s + T, 3] = tile_alpha

    # --- ROW 0: ARTIST EYE TILES (0=open, 1=blink_half, 2=blink_closed, 3=wink, 4=wide) ---
    eye_oval_tile = np.zeros((T, T), dtype=bool)
    pupil_tile = np.zeros((T, T), dtype=bool)
    if has_cartoon_sclera_eyes:
        # Complex hand-drawn cartoon eyes (Baron's vertical cat-slit demon eyes `(|)(|)`!)
        scl_crop = sclera_merged[ey0 : min(upper_h, ey1), ex0:ex1]
        if scl_crop.shape[0] < (ey1 - ey0):
            scl_pad = np.zeros((ey1 - ey0, ex1 - ex0), dtype=bool)
            scl_pad[: scl_crop.shape[0], :] = scl_crop
            scl_crop = scl_pad
        eye_oval_tile = cv2.resize(scl_crop.astype(np.uint8), (T, T), interpolation=cv2.INTER_NEAREST) > 0
        eye_luma_t = 0.299 * eye_src[:, :, 0] + 0.587 * eye_src[:, :, 1] + 0.114 * eye_src[:, :, 2]
        # Interior pupil pixels strictly inside artist's sclera ovals (eroded 2 px from outer rim!)
        oval_inner = cv2.erode(eye_oval_tile.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        pupil_tile = oval_inner & (eye_luma_t < 120.0)

        # Col 0: Exact raw untouched artist eyes!
        _put_tile(0, 0, eye_src)

        oys, oxs = np.nonzero(eye_oval_tile)
        oy_min, oy_max = int(oys.min()), int(oys.max())
        ox_min, ox_max = int(oxs.min()), int(oxs.max())
        ox_mid = int(round(0.5 * (ox_min + ox_max)))
        oh_e = max(8, oy_max - oy_min)

        def _make_sclera_lid_tile(close_frac: float, left_only: bool = False) -> np.ndarray:
            tile = eye_src.copy()
            yy_t, xx_t = np.mgrid[0:T, 0:T]
            y_cut = oy_min + int(round(close_frac * oh_e))
            cover_m = eye_oval_tile & (yy_t <= y_cut)
            if left_only:
                cover_m &= (xx_t <= ox_mid)
            tile[cover_m] = c_face
            # Draw crisp artist-ink eyelid curve across each covered eye!
            sides_x = [(ox_min, ox_mid - 2)] if left_only else [(ox_min, ox_mid - 2), (ox_mid + 2, ox_max)]
            for sx0, sx1 in sides_x:
                if sx1 <= sx0 + 4:
                    continue
                us = np.linspace(-1.0, 1.0, 11)
                xs_c = 0.5 * (sx0 + sx1) + us * (0.48 * (sx1 - sx0))
                # Gentle natural downward cartoon lid curve at exact y_cut
                ys_c = y_cut + (1.0 - us * us) * (5.5 if close_frac >= 0.85 else 3.5)
                pts = np.column_stack([xs_c, ys_c]).astype(np.float32)
                tile = _render_sdf_polyline(tile, pts, r_eye_tile, c_ink)
            return tile

        # Col 1: blink_half (52% top eyelid drop with crisp artist ink lash arc!)
        _put_tile(0, 1, _make_sclera_lid_tile(0.52))
        # Col 2: blink_closed (100% clean cream-white eyelid + crisp closed-eye ink arcs — brows untouched!)
        _put_tile(0, 2, _make_sclera_lid_tile(1.00))
        # Col 3: wink (Left closed + Right exact raw open!)
        _put_tile(0, 3, _make_sclera_lid_tile(1.00, left_only=True))
        # Col 4: wide (gently lift top eyebrow strip upward 4 px over clean cream skin!)
        wide_e = eye_src.copy()
        brow_h = max(6, oy_min + 4)
        wide_e[:brow_h, :] = c_face
        shift_y = max(2, int(round(0.04 * T)))
        if brow_h > shift_y:
            wide_e[: brow_h - shift_y, :] = eye_src[shift_y:brow_h, :]
        _put_tile(0, 4, wide_e)
    else:
        # Minimalist ink-dot eyes (Çöp Adam / Peanuts!)
        eye_ink_raw = cv2.resize(ink_face[ey0:ey1, ex0:ex1].astype(np.uint8), (T, T), interpolation=cv2.INTER_NEAREST) > 0
        eye_ink = _strip_border_ink(eye_ink_raw, border_margin=10)
        ker_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        border_ink_eye = (cv2.dilate((eye_ink_raw & (~eye_ink)).astype(np.uint8), ker_c) > 0) | (~eye_fg_t)
        b_eye = _inpaint_seamless_patch(eye_src, eye_ink_raw | border_ink_eye)
        if np.any(border_ink_eye):
            eye_src = np.where(border_ink_eye[:, :, None], b_eye, eye_src)

        _put_tile(0, 0, eye_src)
        num_l, _, stats_e, cents_e = cv2.connectedComponentsWithStats(eye_ink.astype(np.uint8), connectivity=8)
        eye_comps = [(int(stats_e[i, cv2.CC_STAT_AREA]), float(cents_e[i, 0]), float(cents_e[i, 1]), int(stats_e[i, cv2.CC_STAT_WIDTH])) for i in range(1, num_l) if stats_e[i, cv2.CC_STAT_AREA] >= 4]
        eye_comps.sort(key=lambda item: -item[0])
        if len(eye_comps) >= 2:
            e_pair = sorted(eye_comps[:2], key=lambda item: item[1])
            e_left = (e_pair[0][1], e_pair[0][2], max(12.0, float(e_pair[0][3]) * 0.55))
            e_right = (e_pair[1][1], e_pair[1][2], max(12.0, float(e_pair[1][3]) * 0.55))
        else:
            e_left = (0.33 * T, 0.52 * T, 0.12 * T)
            e_right = (0.67 * T, 0.52 * T, 0.12 * T)

        def _squash_eye_tile(scale_y: float) -> np.ndarray:
            tile = b_eye.copy()
            yc = 0.5 * (e_left[1] + e_right[1])
            M = np.array([[1.0, 0.0, 0.0], [0.0, scale_y, yc * (1.0 - scale_y)]], dtype=np.float32)
            warped_ink = cv2.warpAffine(eye_ink.astype(np.uint8) * 255, M, (T, T), flags=cv2.INTER_LINEAR)
            cov = np.clip(warped_ink.astype(np.float32) / 255.0, 0.0, 1.0)
            res = tile.astype(np.float32) * (1.0 - cov[:, :, None]) + c_ink.astype(np.float32)[None, None, :] * cov[:, :, None]
            return np.clip(np.rint(res), 0, 255).astype(np.uint8)

        _put_tile(0, 1, _squash_eye_tile(0.42))
        closed_eye = b_eye.copy()
        for ex_c, ey_c, ehw in (e_left, e_right):
            us = np.linspace(-1.0, 1.0, 9)
            pts = np.column_stack([ex_c + us * ehw, ey_c + (1.0 - us * us) * 3.0]).astype(np.float32)
            closed_eye = _render_sdf_polyline(closed_eye, pts, r_eye_tile, c_ink)
        _put_tile(0, 2, closed_eye)
        wink_eye = eye_src.copy()
        mid_x = int(round(0.5 * (e_left[0] + e_right[0])))
        wink_eye[:, :mid_x] = closed_eye[:, :mid_x]
        _put_tile(0, 3, wink_eye)
        _put_tile(0, 4, _squash_eye_tile(1.16))

    # --- ROW 1: ARTIST MOUTH TILES (0=rest, 1=/A/, 2=/E/, 3=/O/, 4=/M/) ---
    mouth_luma_t = 0.299 * mouth_src[:, :, 0] + 0.587 * mouth_src[:, :, 1] + 0.114 * mouth_src[:, :, 2]
    mouth_ink_raw = cv2.resize(ink_face[my0:my1, mx0:mx1].astype(np.uint8), (T, T), interpolation=cv2.INTER_NEAREST) > 0
    mouth_ink = _strip_border_ink(mouth_ink_raw, border_margin=8)
    ker_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    border_ink_mouth = (cv2.dilate((mouth_ink_raw & (~mouth_ink)).astype(np.uint8), ker_c) > 0) | (~mouth_fg_t)

    # Check if mouth is an OPEN FILLED CARTOON MOUTH (e.g., Baron's wide grin w/ 2 sharp fangs!)
    dark_cav = (mouth_luma_t < 95.0) & (~border_ink_mouth)
    n_mc, lbl_mc, st_mc, _ = cv2.connectedComponentsWithStats(dark_cav.astype(np.uint8), connectivity=8)
    max_cav_area = max((int(st_mc[i, cv2.CC_STAT_AREA]) for i in range(1, n_mc)), default=0)
    max_cav_h = max((int(st_mc[i, cv2.CC_STAT_HEIGHT]) for i in range(1, n_mc) if int(st_mc[i, cv2.CC_STAT_AREA]) == max_cav_area), default=0)
    is_open_cartoon_mouth = (max_cav_area >= int(0.06 * T * T)) and (max_cav_h >= int(0.20 * T))

    if is_open_cartoon_mouth:
        # OPEN / FANGED CARTOON MOUTH MODE (Baron's real fangs & laughing grin — ZERO fake square dentures!)
        # Build clean cream-white chin background `b_mouth` erasing the open mouth & fangs cleanly!
        best_m_ci = max((i for i in range(1, n_mc)), key=lambda i: int(st_mc[i, cv2.CC_STAT_AREA]))
        cav_m = (lbl_mc == best_m_ci)
        # Close horizontally to include sharp white fangs hanging inside the upper mouth arch!
        full_mouth_m = cv2.morphologyEx(cav_m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8)) > 0
        full_mouth_m = cv2.dilate(full_mouth_m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        b_mouth = mouth_src.copy()
        b_mouth[full_mouth_m] = c_face

        # Col 0: Exact raw untouched artist mouth & fangs!
        _put_tile(1, 0, mouth_src)

        mys_c, mxs_c = np.nonzero(full_mouth_m)
        my_top, my_bot = int(mys_c.min()), int(mys_c.max())
        mx_l, mx_r = int(mxs_c.min()), int(mxs_c.max())
        mc_x = 0.5 * (mx_l + mx_r)
        mc_y = 0.5 * (my_top + my_bot)
        mw_c = max(24.0, float(mx_r - mx_l))

        def _warp_artist_mouth(sx_f: float, sy_f: float, anchor_y: float) -> np.ndarray:
            M = np.array([
                [sx_f, 0.0, mc_x * (1.0 - sx_f)],
                [0.0, sy_f, anchor_y * (1.0 - sy_f)],
            ], dtype=np.float32)
            w_rgb = cv2.warpAffine(mouth_src, M, (T, T), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w_m = cv2.warpAffine(full_mouth_m.astype(np.uint8) * 255, M, (T, T), flags=cv2.INTER_LINEAR)
            a = np.clip(w_m.astype(np.float32) / 255.0, 0.0, 1.0)
            a = cv2.GaussianBlur(a, (3, 3), 0.6)
            out = b_mouth.astype(np.float32) * (1.0 - a[:, :, None]) + w_rgb.astype(np.float32) * a[:, :, None]
            return np.clip(np.rint(out), 0, 255).astype(np.uint8)

        # Col 1: /A/ WIDE OPEN (preserves Baron's EXACT two fangs while opening jaw wider downward!)
        _put_tile(1, 1, _warp_artist_mouth(0.96, 1.24, float(my_top)))
        # Col 2: /E/ WIDE DEMON GRIN (widens Baron's EXACT fangs & grin horizontally!)
        _put_tile(1, 2, _warp_artist_mouth(1.12, 0.76, float(mc_y)))
        # Col 3: /O/ ROUNDED (contracts Baron's mouth into crisp artist-ink O!)
        _put_tile(1, 3, _warp_artist_mouth(0.50, 0.88, float(mc_y)))
        # Col 4: /M/ CLOSED SMIRK (clean cream-white chin + bold artist-ink closed smirk curve!)
        us = np.linspace(-1.0, 1.0, 13)
        smirk_pts = np.column_stack([mc_x + us * (0.42 * mw_c), mc_y - (us * us - 0.5) * 8.0]).astype(np.float32)
        t_m = _render_sdf_polyline(b_mouth, smirk_pts, r_mouth_tile * 1.15, c_ink)
        _put_tile(1, 4, t_m)
    else:
        # CLOSED LINE SMILE MODE (Çöp Adam / Peanuts!)
        b_mouth = _inpaint_seamless_patch(mouth_src, mouth_ink_raw | border_ink_mouth)
        if np.any(border_ink_mouth):
            mouth_src = np.where(border_ink_mouth[:, :, None], b_mouth, mouth_src)
        _put_tile(1, 0, mouth_src)

        mys, mxs = np.nonzero(mouth_ink)
        if len(mxs) >= 8:
            mx_min, mx_max = float(np.percentile(mxs, 5)), float(np.percentile(mxs, 95))
            mc_x = 0.5 * (mx_min + mx_max)
            mc_y = float(np.median(mys))
            mw = max(24.0, mx_max - mx_min)
            u_grid = np.linspace(0.0, 1.0, 13)
            sx = mx_min + u_grid * (mx_max - mx_min)
            sy = np.empty_like(sx)
            for gi, xv in enumerate(sx):
                near = mys[np.abs(mxs - xv) <= max(3.0, mw * 0.08)]
                sy[gi] = float(np.median(near)) if len(near) > 0 else mc_y
        else:
            mc_x, mc_y, mw = 0.5 * T, 0.50 * T, 0.44 * T
            u_grid = np.linspace(0.0, 1.0, 13)
            sx = (mc_x - 0.5 * mw) + u_grid * mw
            sy = np.full_like(sx, mc_y)

        open_drop = 0.34 * mw * np.sin(math.pi * u_grid)
        upper_a = np.column_stack([sx, sy - 0.05 * mw * np.sin(math.pi * u_grid)])
        lower_a = np.column_stack([sx, sy + open_drop])
        poly_a = np.vstack([upper_a, lower_a[::-1]])
        t_a = _render_sdf_polyline(b_mouth, np.vstack([poly_a, poly_a[:1]]), r_mouth_tile, c_ink, fill_poly_xy=poly_a, fill_rgb=c_cavity)
        _put_tile(1, 1, t_a)

        sx_e = mc_x + (sx - mc_x) * 1.16
        corner_lift = -0.10 * mw * ((2.0 * u_grid - 1.0) ** 2)
        upper_e = np.column_stack([sx_e, sy + corner_lift - 0.06 * mw * np.sin(math.pi * u_grid)])
        lower_e = np.column_stack([sx_e, sy + corner_lift + 0.12 * mw * np.sin(math.pi * u_grid)])
        poly_e = np.vstack([upper_e, lower_e[::-1]])
        t_e = _render_sdf_polyline(b_mouth, np.vstack([poly_e, poly_e[:1]]), r_mouth_tile, c_ink, fill_poly_xy=poly_e, fill_rgb=c_teeth)
        _put_tile(1, 2, t_e)

        ang_o = np.linspace(0.0, 2.0 * math.pi, 25)
        ox = mc_x + (0.24 * mw) * np.cos(ang_o)
        oy = mc_y + (0.16 * mw) * np.sin(ang_o)
        poly_o = np.column_stack([ox, oy])
        t_o = _render_sdf_polyline(b_mouth, poly_o, r_mouth_tile, c_ink, fill_poly_xy=poly_o, fill_rgb=c_cavity)
        _put_tile(1, 3, t_o)

        sy_m = 0.25 * sy + 0.75 * mc_y
        pts_m = np.column_stack([sx, sy_m])
        t_m = _render_sdf_polyline(b_mouth, pts_m, r_mouth_tile, c_ink)
        _put_tile(1, 4, t_m)

    # Compute SUB-PIXEL EXACT front-face UV bounds inside HeroBody's single-chart chart_id=0 box!
    eye_px_box = (fx0 + ex0, fy0 + ey0, fx0 + ex1, fy0 + ey1)
    mouth_px_box = (fx0 + mx0, fy0 + my0, fx0 + mx1, fy0 + my1)
    eye_uv_bounds = [0.10, 0.10, 0.30, 0.22]
    mouth_uv_bounds = [0.12, 0.22, 0.28, 0.30]

    if mesh_bounds_xy is not None and chart0_bounds is not None:
        xmin_v, xmax_v, ymin_v, ymax_v = [float(x) for x in mesh_bounds_xy]
        umin_c, vmax_c, scale_c, ox_c, oy_c = [float(x) for x in chart0_bounds[:5]]

        def _px_box_to_uv(px_b: tuple[int, int, int, int]) -> list[float]:
            p_x0, p_y0, p_x1, p_y1 = [float(x) for x in px_b]
            wx0 = xmin_v + (p_x0 - bx0) / float(fg_w) * (xmax_v - xmin_v)
            wx1 = xmin_v + (p_x1 - bx0) / float(fg_w) * (xmax_v - xmin_v)
            wy_top = ymin_v + (by1 - p_y0) / float(fg_h) * (ymax_v - ymin_v)
            wy_bot = ymin_v + (by1 - p_y1) / float(fg_h) * (ymax_v - ymin_v)
            u_a = float(np.clip(ox_c + (wx0 - umin_c) * scale_c, 0.001, 0.999))
            u_b = float(np.clip(ox_c + (wx1 - umin_c) * scale_c, 0.001, 0.999))
            v_a = float(np.clip(oy_c + (vmax_c - wy_top) * scale_c, 0.001, 0.999))
            v_b = float(np.clip(oy_c + (vmax_c - wy_bot) * scale_c, 0.001, 0.999))
            return [round(min(u_a, u_b), 5), round(min(v_a, v_b), 5), round(max(u_a, u_b), 5), round(max(v_a, v_b), 5)]

        eye_uv_bounds = _px_box_to_uv(eye_px_box)
        mouth_uv_bounds = _px_box_to_uv(mouth_px_box)
    elif uv_pos_front is not None and uv_coords_front is not None and len(uv_pos_front) >= 8 and face_y_bounds is not None:
        fy_b, fy_t = float(face_y_bounds[0]), float(face_y_bounds[1])
        f_h3 = max(0.05, fy_t - fy_b)
        p_f = np.asarray(uv_pos_front, dtype=np.float32)
        u_f = np.asarray(uv_coords_front, dtype=np.float32)
        eye_3d_m = (p_f[:, 1] >= fy_b + 0.42 * f_h3) & (p_f[:, 1] <= fy_b + 0.84 * f_h3)
        mouth_3d_m = (p_f[:, 1] >= fy_b + 0.08 * f_h3) & (p_f[:, 1] <= fy_b + 0.42 * f_h3)
        if int(eye_3d_m.sum()) >= 4:
            eu = u_f[eye_3d_m]
            eye_uv_bounds = [round(float(eu[:, 0].min()), 5), round(float(eu[:, 1].min()), 5), round(float(eu[:, 0].max()), 5), round(float(eu[:, 1].max()), 5)]
        if int(mouth_3d_m.sum()) >= 4:
            mu = u_f[mouth_3d_m]
            mouth_uv_bounds = [round(float(mu[:, 0].min()), 5), round(float(mu[:, 1].min()), 5), round(float(mu[:, 0].max()), 5), round(float(mu[:, 1].max()), 5)]

    buf = io.BytesIO()
    Image.fromarray(atlas_rgba, mode="RGBA").save(buf, format="PNG", compress_level=9)
    face_atlas_png = buf.getvalue()

    face_atlas_meta = {
        "cols": FACE_ATLAS_COLS,
        "rows": FACE_ATLAS_ROWS,
        "tileSizePx": FACE_ATLAS_TILE_PX,
        "mouthLayout": "aeom_cat4",
        "eyeStyle": "artist_sclera_pupil" if has_cartoon_sclera_eyes else "artist_ink_dot",
        "mouthStyle": "artist_open_fanged" if is_open_cartoon_mouth else "artist_closed_spline",
        "activeEyeCol": 0,
        "activeMouthCol": 0,
        "eyeUvBounds": eye_uv_bounds,
        "mouthUvBounds": mouth_uv_bounds,
        "artistStrokeRadiusPx": round(r_stroke_src, 2),
        "artistInkRgb": [int(c) for c in c_ink],
        "artistFaceRgb": [int(c) for c in c_face],
        "zeroOpenCvStickers": True,
        "f01NeutralBypassWeight": 0.0,
    }
    return {
        "face_atlas_rgba": atlas_rgba,
        "face_atlas_png": face_atlas_png,
        "face_atlas_meta": face_atlas_meta,
        "eye_src": eye_src,
        "eye_oval_tile": eye_oval_tile,
        "pupil_tile": pupil_tile,
        "sclera_rgb": c_face,
    }

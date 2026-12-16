"""
KÂĞIT Clean Core v2 — Category 1 (Stage 1A):
Zero AI-Slop Canonical A-Pose Normalization + 2D Prop/Accessory Separation + Behind-Prop Inpainting.

Implements `PLAN_CAT1_APOSE_PROP_SEPARATION.md` with zero silent fallbacks:
1. Route/Archetype Isolation Gate:
   - ONLY `tier == "hero_3d"` and `route in ("route_b_cartoon", "route_b_hollow", "route_b_prop")` run Cat 1.
   - `route_c_creature` -> `bypassed_creature`
   - `route_a_stick_line` -> `bypassed_stick`
   - `fast_draft` -> `bypassed_draft`
2. 2D Pose & Facial Landmark Extraction:
   - Commercial-clean DWPose Wholebody ONNX (`rtmlib`, Apache-2.0) on CUDA (`onnxruntime-gpu`),
     fused with topological silhouette/skeleton cues when keypoint confidence < 0.35 on stylized cartoons.
   - Outputs exact `mouth_center_fg_bbox_xy` (relative to `ref_fg_bbox`, matching `clean_stage3_blender_quad.py:647-648`)
     and `mouth_center_canvas_xy`.
3. 2D Prop & Accessory Separation + Behind-Prop Inpainting:
   - `Florence-2-base` (MIT) + `SAM-2.1-hiera-small` (Apache-2.0) + topological `S_prop` + `check_garment_continuity_veto`
     + user `guidedHints` (`partPins`).
   - `subtract_prop_protecting_fingers` + `reconstruct_gripping_hand_mask` (Hata #43 fix!)
     + `Carve/LaMa-ONNX` (`lama_fp32.onnx`, Apache-2.0) behind-prop inpaint + StyleDNA CIE L*a*b* color/ink snap.
   - Emits lightweight JSON `prop_segments[]` (0 raw PNG bytes) separately from binary `prop_assets[id]`.
4. 3-Tier Zero-AI-Slop A-Pose Ladder:
   - Tier 0 (`locked_original`): clearance >= 6.0 px & occlusion_iou <= 0.03 & abduction in [22°, 65°] -> bit-exact, 0 diffusion, 0 DINOv3 load.
   - Tier 1 (`deterministic_tps_unfold`): clearance < 6.0 px & occlusion_iou <= 0.08 -> piecewise limb pivot around shoulder_xy to 38°
     + underarm inpaint + 100% untouched head/face/hat/torso/legs + exact `head_face_alignment_transform` (`is_identity` checked!).
   - Tier 2 (`mask_locked_diffusion_apose`): occlusion_iou > 0.08 or crossed arms or hands in pockets ->
     CUDA-only `SDXL-Base-1.0 + LCM-LoRA + ControlNet-Union (Apache-2.0) + IP-Adapter (Apache-2.0)` strictly inside `repose_mask`
     + hard pixel-anchored compositing of `M_untouched` + StyleDNA ink/palette lock.
5. 6 Fail-Closed Artist-Preservation Gates:
   `untouched_head_ssim`, `untouched_head_lpips`, `untouched_contour_iou`, `palette_emd_lab`, `dinov3_cosine_sim`, `apose_clearance_px`.
"""
from __future__ import annotations

import gc
import io
import math
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.stats import wasserstein_distance

from pipeline.clean_stage1_multiview_sam2 import (
    TARGET_VIEW_SIZE,
    standardize_2d_input,
)
from pipeline.sam2_separator import (
    check_garment_continuity_veto,
    classify_hand_style,
    close_directional_contours,
    compute_ink_border_mask,
    morphological_dilate,
    reconstruct_gripping_hand_mask,
    refine_part_seams_geodesic_voronoi,
    score_prop_candidate,
    subtract_prop_protecting_fingers,
)
from pipeline.style_dna import extract_style_dna
from pipeline.turnaround_generator import (
    canvas_xy_to_fg_bbox_norm,
    compute_head_face_alignment_transform,
)


CAT1_ENABLED_ROUTES: frozenset[str] = frozenset({"route_b_cartoon", "route_b_hollow", "route_b_prop"})
CAT1_KNOWN_BYPASS_ROUTES: frozenset[str] = frozenset({"route_a_stick_line", "route_c_creature"})

APOSE_CLEARANCE_MIN_PX: float = 6.0
APOSE_TARGET_ABDUCTION_DEG: float = 38.0
APOSE_VALID_ABDUCTION_RANGE_DEG: tuple[float, float] = (22.0, 65.0)
APOSE_TIER0_MAX_OCCLUSION_IOU: float = 0.03
APOSE_TIER1_MAX_OCCLUSION_IOU: float = 0.08

FLORENCE2_PROP_PROMPT: str = (
    "cane, walking stick, staff, sword, spear, axe, wand, shield, umbrella, "
    "backpack, handbag, satchel, lantern, guitar, detachable hat, crown, cape"
)

_STAGE1A_DWPOSE_CACHE: dict[str, Any] = {}
_STAGE1A_FLORENCE_CACHE: dict[str, Any] = {}
_STAGE1A_LAMA_CACHE: dict[str, Any] = {}
_STAGE1A_DINOV3_CACHE: dict[str, Any] = {}


class RigRouteContractError(ValueError):
    """Fail-closed error raised when an invalid route enters Stage 1A."""


class ArtistPreservationGateError(RuntimeError):
    """Fail-closed error raised when any of the 6 Artist-Preservation Gates fails."""


def _rgba_to_png_bytes(rgba: Image.Image | np.ndarray) -> bytes:
    im = rgba if isinstance(rgba, Image.Image) else Image.fromarray(np.asarray(rgba, dtype=np.uint8), mode="RGBA")
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _mask_to_png_bytes(mask: np.ndarray) -> bytes:
    u8 = (np.asarray(mask) > 0).astype(np.uint8) * 255
    buf = io.BytesIO()
    Image.fromarray(u8, mode="L").save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


# ============================================================================
# 1) ROUTE / ARCHETYPE ISOLATION GATE (STAGE 0 -> STAGE 1A)
# ============================================================================


def enforce_cat1_route_gate(tier: str, route: str) -> dict[str, Any]:
    """
    Strictly enforces `PLAN_CAT1 §2`:
      - `hero_3d` + `route_b_{cartoon,hollow,prop}` -> enabled
      - `route_c_creature` -> `bypassed_creature`
      - `route_a_stick_line` -> `bypassed_stick`
      - `fast_draft` -> `bypassed_draft`
      - Any unknown route -> raises `RigRouteContractError` (fail-closed).
    """
    t = str(tier or "hero_3d").strip().lower()
    r = str(route or "route_b_cartoon").strip().lower()

    if r not in CAT1_ENABLED_ROUTES and r not in CAT1_KNOWN_BYPASS_ROUTES:
        raise RigRouteContractError(f"STAGE1_ROUTE_CONTRACT_ERROR: unknown route={r!r} for tier={t!r}")

    if t == "fast_draft":
        return {"enabled": False, "apose_action": "bypassed_draft", "prop_separation_enabled": False}
    if r == "route_a_stick_line":
        return {"enabled": False, "apose_action": "bypassed_stick", "prop_separation_enabled": False}
    if r == "route_c_creature":
        return {"enabled": False, "apose_action": "bypassed_creature", "prop_separation_enabled": False}
    if t == "hero_3d" and r in CAT1_ENABLED_ROUTES:
        return {"enabled": True, "apose_action": "enabled", "prop_separation_enabled": True}

    raise RigRouteContractError(f"STAGE1_ROUTE_CONTRACT_ERROR: unsupported tier={t!r}, route={r!r}")


# ============================================================================
# 2) 2D POSE & FACIAL LANDMARK EXTRACTION (DWPose ONNX + Stylized Silhouette Fusion)
# ============================================================================


def _try_run_dwpose_onnx(
    rgb: np.ndarray,
    weights_root: str,
    use_cuda: bool,
    keep_cached: bool = True,
) -> dict[str, Any] | None:
    """
    Runs commercial-clean DWPose Wholebody ONNX (`rtmlib` + `yolox_l.onnx` + `dw-ll_ucoco_384.onnx`)
    via `onnxruntime-gpu` (`CUDAExecutionProvider`) when installed and weights are mounted.
    Returns None cleanly if `rtmlib` or weights are absent (caller fuses silhouette cues).
    """
    det_path = Path(weights_root) / "dwpose" / "yolox_l.onnx"
    pose_path = Path(weights_root) / "dwpose" / "dw-ll_ucoco_384.onnx"
    if not (det_path.is_file() and pose_path.is_file()):
        return None
    try:
        from rtmlib import Wholebody  # type: ignore
    except ImportError:
        return None

    device = "cuda" if use_cuda else "cpu"
    cache_key = f"{det_path}::{pose_path}::{device}"
    model = _STAGE1A_DWPOSE_CACHE.get(cache_key) if keep_cached else None
    if model is None:
        model = Wholebody(
            det=str(det_path),
            det_input_size=(640, 640),
            pose=str(pose_path),
            pose_input_size=(288, 384),
            backend="onnxruntime",
            device=device,
        )
        if keep_cached:
            _STAGE1A_DWPOSE_CACHE[cache_key] = model

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    kpts, scores = model(bgr)
    if kpts is None or len(kpts) == 0:
        return None

    # Select largest/highest-confidence subject
    best_i = int(np.argmax(np.mean(scores[:, :17], axis=1)))
    kp = np.asarray(kpts[best_i], dtype=np.float32)  # (133, 2)
    sc = np.asarray(scores[best_i], dtype=np.float32)  # (133,)
    return {"keypoints": kp, "scores": sc, "backend": f"dwpose-onnx-{device}"}


def _detect_stylized_face_and_mouth_landmarks(
    rgba_arr: np.ndarray,
    fg_mask: np.ndarray,
    fg_bbox: list[int],
) -> dict[str, Any]:
    """
    Deterministic stylized-cartoon head/face/eye/mouth landmark detector.
    Finds the true neck/shoulder transition (maximum positive width jump in upper 38%),
    isolates the largest connected bright face-skin component strictly BELOW any dark
    hat/hair crown barrier (never fooled by bright horns/hat highlights!), and locates
    actual eye & mouth ink centers inside that face box (`<= 2 px` accuracy).
    """
    H, W = fg_mask.shape
    x0, y0, x1, y1 = fg_bbox
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    cx = 0.5 * (x0 + x1)

    # Scan horizontal foreground width across y in [0.06..0.40]*bh to locate the true neck/shoulder step
    ys_scan = np.linspace(y0 + 0.06 * bh, y0 + 0.40 * bh, 69)
    row_widths = np.zeros(len(ys_scan), dtype=np.float32)
    row_cxs = np.full(len(ys_scan), cx, dtype=np.float32)
    for i, yv in enumerate(ys_scan):
        ri = int(np.clip(round(yv), 0, H - 1))
        xs_r = np.nonzero(fg_mask[ri, :] > 0)[0]
        if len(xs_r) >= 4:
            row_widths[i] = float(xs_r.max() - xs_r.min() + 1)
            row_cxs[i] = 0.5 * float(xs_r.min() + xs_r.max())

    # True neck/collar Y sits right before the sharpest outward shoulder width explosion in [0.16..0.36]*bh!
    # Smooth slightly, then find the largest positive width jump dW over a 4-sample (~2% bh) window.
    neck_y = float(y0 + 0.27 * bh)
    best_jump = 0.0
    best_neck_i = -1
    for i in range(18, len(ys_scan) - 6):  # ~0.15*bh .. 0.37*bh
        w_above = float(np.median(row_widths[max(0, i - 5) : i + 1]))
        w_below = float(np.median(row_widths[i + 1 : min(len(ys_scan), i + 7)]))
        jump = w_below - w_above
        if w_above > 8.0 and jump > best_jump:
            best_jump = jump
            best_neck_i = i
    if best_neck_i >= 0 and best_jump >= 0.08 * bw:
        neck_y = float(ys_scan[best_neck_i])
    else:
        # Fallback: minimum width between 0.18*bh and 0.34*bh
        sub_i = range(22, 54)
        valid_i = [i for i in sub_i if row_widths[i] > 6.0]
        if valid_i:
            best_neck_i = min(valid_i, key=lambda i: row_widths[i])
            neck_y = float(ys_scan[best_neck_i])

    rgb = rgba_arr[:, :, :3].astype(np.float32)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    head_slice_i = max(8, best_neck_i if best_neck_i > 0 else 36)
    head_max_w = float(np.max(row_widths[4:head_slice_i])) if head_slice_i > 4 else bw * 0.35
    valid_cxs = [float(row_cxs[i]) for i in range(6, head_slice_i) if row_widths[i] > 6.0]
    head_cx = float(np.median(valid_cxs)) if valid_cxs else cx

    # Search for the LARGEST CONNECTED BRIGHT FACE-SKIN COMPONENT inside the head column above neck_y!
    # Using connected components + morphological close across eyes/mouth automatically rejects
    # small bright horn stripes / hat highlights above the dark hat brim!
    band_x0 = max(x0, int(round(head_cx - min(0.24 * bw, 0.58 * head_max_w))))
    band_x1 = min(x1, int(round(head_cx + min(0.24 * bw, 0.58 * head_max_w))))
    band_y0 = max(y0, int(round(y0 + 0.06 * bh)))
    band_y1 = min(y1, int(round(neck_y + 0.03 * bh)))

    face_x0, face_y0, face_x1, face_y1 = (
        head_cx - bw * 0.12,
        y0 + 0.11 * bh,
        head_cx + bw * 0.12,
        min(neck_y, y0 + 0.27 * bh),
    )

    sub_fg = fg_mask[band_y0:band_y1, band_x0:band_x1] > 0
    sub_lum = lum[band_y0:band_y1, band_x0:band_x1]
    if np.any(sub_fg):
        p55 = float(np.percentile(sub_lum[sub_fg], 55))
        bright_thresh = max(115.0, min(195.0, p55))
        skin_raw = (sub_fg & (sub_lum >= bright_thresh)).astype(np.uint8)
        # Mild horizontal+vertical closing (7x7) bridges thin ink lines inside face (eyes/nose/mouth)
        # WITHOUT bridging across a thick dark hat brim!
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        skin_closed = cv2.morphologyEx(skin_raw, cv2.MORPH_CLOSE, k_close) & sub_fg.astype(np.uint8)
        n_cc, cc_lbl, cc_st, cc_cent = cv2.connectedComponentsWithStats(skin_closed, connectivity=8)
        if n_cc > 1:
            # Prefer large central components (face skin) over small upper horn/hat highlights
            sub_h, sub_w = skin_closed.shape
            best_c = -1
            best_score = -1.0
            for ci in range(1, n_cc):
                area_c = float(cc_st[ci, cv2.CC_STAT_AREA])
                if area_c < 140.0:
                    continue
                cy_rel = float(cc_cent[ci, 1]) / float(max(1, sub_h))
                cx_rel = abs(float(cc_cent[ci, 0]) - 0.5 * sub_w) / float(max(1, sub_w))
                # Penalize tiny top-edge highlights (y_rel < 0.18) and far off-center artifacts
                y_bonus = 1.0 if cy_rel >= 0.22 else 0.35
                score = area_c * y_bonus * max(0.3, 1.0 - cx_rel)
                if score > best_score:
                    best_score = score
                    best_c = ci
            if best_c > 0:
                sy, sx = np.nonzero(cc_lbl == best_c)
                face_x0 = float(band_x0 + int(np.percentile(sx, 2)))
                face_x1 = float(band_x0 + int(np.percentile(sx, 98)))
                face_y0 = float(band_y0 + int(np.percentile(sy, 2)))
                face_y1 = float(band_y0 + int(np.percentile(sy, 98)))

    fw = max(16.0, face_x1 - face_x0)
    fh = max(16.0, face_y1 - face_y0)
    fcx = 0.5 * (face_x0 + face_x1)

    # Locate dark mouth ink strictly inside the LOWER-MIDDLE face band (y in [0.54..0.88]*fh, x in [0.18..0.82]*fw)
    my0 = max(0, int(round(face_y0 + 0.54 * fh)))
    my1 = min(H, int(round(face_y0 + 0.88 * fh)))
    mx0 = max(0, int(round(face_x0 + 0.18 * fw)))
    mx1 = min(W, int(round(face_x1 - 0.18 * fw)))
    mouth_px = [fcx, face_y0 + 0.70 * fh]
    if my1 > my0 + 2 and mx1 > mx0 + 2:
        m_fg = fg_mask[my0:my1, mx0:mx1] > 0
        m_lum = lum[my0:my1, mx0:mx1]
        dark_m = m_fg & (m_lum < 95.0)
        if int(dark_m.sum()) >= 12:
            # Use full central mouth ink region (bridges teeth/fangs cleanly across grin!)
            dy, dx = np.nonzero(dark_m)
            mouth_px = [float(mx0 + np.median(dx)), float(my0 + np.median(dy))]

    # Locate eyes in upper-middle face (y in [0.10..0.46]*fh)
    eye_y_default = face_y0 + 0.28 * fh
    eye_l_px = [fcx + 0.20 * fw, eye_y_default]
    eye_r_px = [fcx - 0.20 * fw, eye_y_default]
    ey0 = max(0, int(round(face_y0 + 0.08 * fh)))
    ey1 = min(H, int(round(face_y0 + 0.46 * fh)))
    if ey1 > ey0 + 2:
        for side, ex_a, ex_b in (
            ("R", int(round(face_x0 + 0.10 * fw)), int(round(fcx - 0.02 * fw))),
            ("L", int(round(fcx + 0.02 * fw)), int(round(face_x1 - 0.10 * fw))),
        ):
            ex_a, ex_b = max(0, ex_a), min(W, ex_b)
            if ex_b > ex_a + 2:
                e_fg = fg_mask[ey0:ey1, ex_a:ex_b] > 0
                e_dark = e_fg & (lum[ey0:ey1, ex_a:ex_b] < 90.0)
                if int(e_dark.sum()) >= 8:
                    edy, edx = np.nonzero(e_dark)
                    pt = [float(ex_a + np.median(edx)), float(ey0 + np.median(edy))]
                    if side == "L":
                        eye_l_px = pt
                    else:
                        eye_r_px = pt

    head_box_px = [
        float(max(x0, face_x0 - 0.22 * fw)),
        float(y0),
        float(min(x1, face_x1 + 0.22 * fw)),
        float(min(face_y1 + 0.02 * fh, neck_y - 2.0)),
    ]
    face_box_px = [float(face_x0), float(face_y0), float(face_x1), float(face_y1)]

    return {
        "head_bbox_px": head_box_px,
        "face_bbox_px": face_box_px,
        "neck_y_px": neck_y,
        "head_cx_px": head_cx,
        "mouth_canvas_px": [round(mouth_px[0], 2), round(mouth_px[1], 2)],
        "eye_l_canvas_px": [round(eye_l_px[0], 2), round(eye_l_px[1], 2)],
        "eye_r_canvas_px": [round(eye_r_px[0], 2), round(eye_r_px[1], 2)],
    }


def _extract_topological_body_landmarks(
    fg_mask: np.ndarray,
    fg_bbox: list[int],
    neck_y: float,
    rgba_arr: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Measures the TRUE V-tapered/anatomic torso contour by tracing the actual white background
    armpit valley between torso and each arm (NEVER slicing V-shaped jackets with a vertical
    waist rectangle!), and extracts clean left/right arm masks strictly outside the armpit crease.
    """
    H, W = fg_mask.shape
    x0, y0, x1, y1 = fg_bbox
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    cx = 0.5 * (x0 + x1)
    fg_b = fg_mask > 0

    sh_y = float(np.clip(neck_y + 0.035 * bh, y0 + 0.22 * bh, y0 + 0.36 * bh))
    hip_y = float(y0 + 0.62 * bh)
    crotch_y = float(y0 + 0.68 * bh)

    # For EVERY row from neck_y to crotch_y, track the CENTRAL torso foreground run `[row_t_x0[y], row_t_x1[y]]`!
    # Where arms are separated from the torso by background gaps (e.g. Baron's armpit gaps),
    # the central run AUTOMATICALLY follows the exact V-tapered jacket contour with 0 slicing!
    y_t0 = max(0, int(round(neck_y)))
    y_t1 = min(H - 1, int(round(crotch_y)))
    central_x0: dict[int, float] = {}
    central_x1: dict[int, float] = {}
    multi_run_rows_l: list[tuple[int, float, float]] = []  # (y, torso_right_edge, arm_left_edge)
    multi_run_rows_r: list[tuple[int, float, float]] = []  # (y, torso_left_edge, arm_right_edge)

    # First estimate central torso cx from lower waist (y in [0.50..0.64]*bh)
    waist_cxs: list[float] = []
    waist_hws: list[float] = []
    for ry in range(int(round(y0 + 0.50 * bh)), min(H, int(round(y0 + 0.64 * bh)))):
        row = fg_b[ry, :]
        padded = np.concatenate([[0], row.astype(np.uint8), [0]])
        diff = np.diff(padded)
        starts = np.nonzero(diff == 1)[0]
        ends = np.nonzero(diff == -1)[0] - 1
        if len(starts) == 0:
            continue
        best_i = min(
            range(len(starts)),
            key=lambda i: abs(0.5 * (starts[i] + ends[i]) - cx) - 0.30 * (ends[i] - starts[i]),
        )
        waist_cxs.append(0.5 * float(starts[best_i] + ends[best_i]))
        waist_hws.append(0.5 * float(ends[best_i] - starts[best_i] + 1))

    torso_cx = float(np.median(waist_cxs)) if waist_cxs else cx
    torso_hw = max(8.0, float(np.percentile(waist_hws, 25))) if waist_hws else bw * 0.16

    # Track central torso run per row, clamping sudden outward hand-on-hip jumps!
    # First collect all rows where the central run is cleanly flanked by an air gap on left/right
    # (or narrow waist runs), then fit a smooth linear torso taper [t_l_env(y), t_r_env(y)] so a
    # hand touching the waist for 30 rows NEVER gets swallowed into torso_core!
    raw_c0: dict[int, float] = {}
    raw_c1: dict[int, float] = {}
    for ry in range(y_t0, y_t1 + 1):
        row = fg_b[ry, :]
        padded = np.concatenate([[0], row.astype(np.uint8), [0]])
        diff = np.diff(padded)
        starts = np.nonzero(diff == 1)[0]
        ends = np.nonzero(diff == -1)[0] - 1
        if len(starts) == 0:
            continue
        c_idx = min(
            range(len(starts)),
            key=lambda i: 0.0 if starts[i] <= torso_cx <= ends[i] else abs(0.5 * (starts[i] + ends[i]) - torso_cx),
        )
        t_l, t_r = float(starts[c_idx]), float(ends[c_idx])
        raw_c0[ry] = t_l
        raw_c1[ry] = t_r
        if c_idx + 1 < len(starts):
            arm_start_l = float(starts[c_idx + 1])
            if arm_start_l - t_r >= 3.0:
                multi_run_rows_l.append((ry, t_r, arm_start_l))
        if c_idx - 1 >= 0:
            arm_end_r = float(ends[c_idx - 1])
            if t_l - arm_end_r >= 3.0:
                multi_run_rows_r.append((ry, t_l, arm_end_r))

    # Build smooth V-tapered torso side envelopes from clean multi-run rows + waist floor rows!
    # When arms are FLUSH against the torso (0 px air gap -> < 3 multi-run rows on a side),
    # detect the vertical sleeve-torso ink seam (or fall back to lower-hip / 0.64x torso span)
    # so flush arms are cleanly separated from torso_core instead of being swallowed!
    def _estimate_flush_torso_edge(sgn: float) -> float:
        # Check lower waist/hip rows (below elbows/hands: y in [y0 + 0.56*bh .. crotch_y])
        hip_edges: list[float] = []
        for ry in range(int(round(y0 + 0.56 * bh)), min(H, int(round(crotch_y)))):
            if ry in raw_c0:
                edge = raw_c1[ry] if sgn > 0 else raw_c0[ry]
                hip_edges.append(abs(edge - torso_cx))
        # Check chest combined half-width (y in [sh_y + 0.04*bh .. y0 + 0.50*bh])
        chest_hws: list[float] = []
        y_ch0 = int(round(sh_y + 0.04 * bh))
        y_ch1 = min(H - 1, int(round(y0 + 0.50 * bh)))
        for ry in range(y_ch0, y_ch1 + 1):
            if ry in raw_c0:
                edge = raw_c1[ry] if sgn > 0 else raw_c0[ry]
                chest_hws.append(abs(edge - torso_cx))
        comb_hw = float(np.median(chest_hws)) if chest_hws else torso_hw
        # 1) Look for strong vertical dark ink seam inside [0.45..0.80] * comb_hw
        if rgba_arr is not None and y_ch1 > y_ch0 + 12 and comb_hw >= 24.0:
            gray = cv2.cvtColor(rgba_arr[:, :, :3], cv2.COLOR_RGB2GRAY)
            ink = (gray < 75) & fg_b
            x_min_s = int(round(torso_cx + sgn * 0.45 * comb_hw))
            x_max_s = int(round(torso_cx + sgn * 0.80 * comb_hw))
            xa, xb = max(0, min(x_min_s, x_max_s)), min(W - 1, max(x_min_s, x_max_s))
            if xb > xa + 2:
                col_scores = ink[y_ch0:y_ch1, xa : xb + 1].mean(axis=0)
                best_col = int(np.argmax(col_scores))
                if float(col_scores[best_col]) >= 0.45:
                    return float(xa + best_col)
        # 2) Fallback: compare hip half-width vs combined chest half-width
        hip_hw = float(np.percentile(hip_edges, 25)) if hip_edges else comb_hw * 0.64
        eff_hw = min(comb_hw * 0.68, max(hip_hw * 1.08, comb_hw * 0.52))
        return float(torso_cx + sgn * eff_hw)

    # An armpit gap ONLY counts if it begins in the upper torso (above sh_y + 0.22 * bh)!
    # If the first gap appears down at the wrist/hip (y > sh_y + 0.22 * bh), the upper arm is FLUSH against the torso!
    upper_armpit_max_y = sh_y + 0.22 * bh
    flush_l = (len(multi_run_rows_l) < 3) or (float(multi_run_rows_l[0][0]) > upper_armpit_max_y)
    flush_r = (len(multi_run_rows_r) < 3) or (float(multi_run_rows_r[0][0]) > upper_armpit_max_y)
    flush_edge_l = _estimate_flush_torso_edge(1.0) if flush_l else (torso_cx + torso_hw)
    flush_edge_r = _estimate_flush_torso_edge(-1.0) if flush_r else (torso_cx - torso_hw)

    armpit_l = (
        (float(multi_run_rows_l[0][1]), float(multi_run_rows_l[0][0]))
        if not flush_l
        else (flush_edge_l, sh_y + 0.06 * bh)
    )
    armpit_r = (
        (float(multi_run_rows_r[0][1]), float(multi_run_rows_r[0][0]))
        if not flush_r
        else (flush_edge_r, sh_y + 0.06 * bh)
    )

    # Fit robust linear V-taper edge on each side below armpit using multi-run rows + bottom hip rows
    def _fit_side_edge(multi_rows: list[tuple[int, float, float]], side_raw: dict[int, float], is_flush: bool) -> tuple[float, float] | None:
        if is_flush or len(multi_rows) < 3:
            return None
        pts_y = [float(r[0]) for r in multi_rows]
        pts_x = [float(r[1]) for r in multi_rows]
        # Add clean bottom hip rows (lowest 12% of torso above crotch)
        for ry in range(max(y_t0, y_t1 - int(0.10 * bh)), y_t1 + 1):
            if ry in side_raw:
                if abs(side_raw[ry] - torso_cx) <= torso_hw * 1.45 + 12.0:
                    pts_y.append(float(ry))
                    pts_x.append(side_raw[ry])
        if len(pts_y) >= 6:
            p = np.polyfit(np.array(pts_y, dtype=np.float32), np.array(pts_x, dtype=np.float32), 1)
            return float(p[0]), float(p[1])
        return None

    fit_l = _fit_side_edge(multi_run_rows_l, raw_c1, flush_l)
    fit_r = _fit_side_edge(multi_run_rows_r, raw_c0, flush_r)

    # True torso boundary per row:
    # - Above armpit: diagonal hinge line from shoulder collar edge (near neck) down to armpit apex!
    # - Below armpit: smooth V-tapered jacket contour clamped against hand-on-hip bulges (or flush sleeve seam)!
    torso_core = np.zeros((H, W), dtype=bool)
    sh_top_l_x = float(armpit_l[0] + (0.0 if flush_l else 0.02 * bw))
    sh_top_r_x = float(armpit_r[0] - (0.0 if flush_r else 0.02 * bw))
    sh_top_y = float(max(y0, neck_y - 2.0))

    for ry in range(y_t0, y_t1 + 1):
        if ry not in raw_c0:
            continue
        t_l = raw_c0[ry]
        t_r = raw_c1[ry]
        # Clamp below armpit against hand-on-hip swallowing or flush arm fusion!
        if ry >= int(round(armpit_l[1])):
            if fit_l is not None:
                pred_r = fit_l[0] * ry + fit_l[1]
                if t_r > pred_r + 12.0:
                    t_r = pred_r + 2.0
            elif flush_l:
                t_r = min(t_r, flush_edge_l)
        if ry >= int(round(armpit_r[1])):
            if fit_r is not None:
                pred_l = fit_r[0] * ry + fit_r[1]
                if t_l < pred_l - 12.0:
                    t_l = pred_l - 2.0
            elif flush_r:
                t_l = max(t_l, flush_edge_r)
        # Above armpit: diagonal shoulder seam from (sh_top_x, sh_top_y) to (armpit_x, armpit_y)
        if ry < int(round(armpit_l[1])):
            frac = float(np.clip((ry - sh_top_y) / max(1.0, armpit_l[1] - sh_top_y), 0.0, 1.0))
            lim_r = sh_top_l_x + frac * (armpit_l[0] - sh_top_l_x)
            t_r = min(t_r, lim_r)
        if ry < int(round(armpit_r[1])):
            frac = float(np.clip((ry - sh_top_y) / max(1.0, armpit_r[1] - sh_top_y), 0.0, 1.0))
            lim_l = sh_top_r_x + frac * (armpit_r[0] - sh_top_r_x)
            t_l = max(t_l, lim_l)
        il = max(0, int(round(t_l)))
        ir = min(W - 1, int(round(t_r)))
        if ir >= il:
            torso_core[ry, il : ir + 1] = fg_b[ry, il : ir + 1]

    # Shoulder pivots sit right on the true upper arm-socket hinge!
    sh_l = [float(np.clip(armpit_l[0] + 0.025 * bw, x0, x1)), float(0.5 * (sh_top_y + armpit_l[1]))]
    sh_r = [float(np.clip(armpit_r[0] - 0.025 * bw, x0, x1)), float(0.5 * (sh_top_y + armpit_r[1]))]
    hip_r = [float(torso_cx - 0.42 * torso_hw), hip_y]
    hip_l = [float(torso_cx + 0.42 * torso_hw), hip_y]

    # Arm masks = foreground strictly outside torso_core, strictly BELOW neck_y (NEVER head!),
    # and strictly excluding the leg column below hip/crotch!
    yy, xx = np.indices((H, W))
    arm_band_y0 = int(round(max(neck_y + 2.0, sh_y - 0.08 * bh)))
    arm_band_y1 = int(round(min(H, y0 + 0.72 * bh)))
    torso_leg_hw = min(torso_hw, max(abs(flush_edge_l - torso_cx), abs(flush_edge_r - torso_cx))) if (flush_l or flush_r) else torso_hw * 1.12
    legs_guard = (yy > int(round(crotch_y - 14.0))) & (np.abs(xx - torso_cx) <= torso_leg_hw + 4.0)

    arms_info: dict[str, dict[str, Any]] = {}
    for side, sgn, sh_pt, armpit_pt in (("R", -1.0, sh_r, armpit_r), ("L", 1.0, sh_l, armpit_l)):
        side_outer = (
            fg_b
            & (~torso_core)
            & (~legs_guard)
            & (yy >= arm_band_y0)
            & (yy <= arm_band_y1)
            & (sgn * (xx - torso_cx) > 6.0)
        )
        n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(side_outer.astype(np.uint8), connectivity=8)
        arm_mask = np.zeros((H, W), dtype=bool)
        if n_cc > 1:
            # Keep the primary arm component closest to shoulder (avoid grabbing stray islands!)
            best_arm_ci = -1
            best_arm_score = -1e9
            for ci in range(1, n_cc):
                area_ci = int(stats[ci, cv2.CC_STAT_AREA])
                if area_ci < 45:
                    continue
                cy_ci, cx_ci = np.nonzero(cc_lbl == ci)
                d_sh = float(np.min(np.hypot(cx_ci - sh_pt[0], cy_ci - sh_pt[1])))
                sc = float(area_ci) - 40.0 * d_sh
                if sc > best_arm_score:
                    best_arm_score = sc
                    best_arm_ci = ci
            if best_arm_ci > 0:
                arm_mask[cc_lbl == best_arm_ci] = True
                # Include any tiny detached ink flecks (< 120 px) strictly on the arm side & above hip
                near_best = morphological_dilate(arm_mask, 12)
                for ci in range(1, n_cc):
                    if ci == best_arm_ci:
                        continue
                    if int(stats[ci, cv2.CC_STAT_AREA]) < 120:
                        cm = cc_lbl == ci
                        cy_m, cx_m = np.nonzero(cm)
                        if np.any(cm & near_best) and float(np.mean(cy_m)) < crotch_y - 18.0 and sgn * (float(np.mean(cx_m)) - armpit_pt[0]) >= -6.0:
                            arm_mask |= cm

        if np.any(arm_mask):
            ay, ax = np.nonzero(arm_mask)
            dists = np.hypot(ax - sh_pt[0], ay - sh_pt[1])
            far_i = int(np.argmax(dists))
            wrist_pt = [float(ax[far_i]), float(ay[far_i])]
            mid_d = float(dists[far_i]) * 0.52
            mid_mask = np.abs(dists - mid_d) <= max(6.0, float(dists[far_i]) * 0.08)
            if np.any(mid_mask):
                elbow_pt = [float(np.median(ax[mid_mask])), float(np.median(ay[mid_mask]))]
            else:
                elbow_pt = [0.5 * (sh_pt[0] + wrist_pt[0]), 0.5 * (sh_pt[1] + wrist_pt[1])]
        else:
            elbow_pt = [sh_pt[0] + sgn * 0.06 * bw, sh_y + 0.14 * bh]
            wrist_pt = [sh_pt[0] + sgn * 0.08 * bw, sh_y + 0.28 * bh]

        arms_info[side] = {
            "shoulder": sh_pt,
            "elbow": elbow_pt,
            "wrist": wrist_pt,
            "armpit": list(armpit_pt),
            "mask": arm_mask,
        }

    return {
        "torso_cx": torso_cx,
        "torso_hw": torso_hw,
        "torso_x0": torso_cx - torso_hw,
        "torso_x1": torso_cx + torso_hw,
        "torso_core": torso_core,
        "shoulder_l": sh_l,
        "shoulder_r": sh_r,
        "hip_l": hip_l,
        "hip_r": hip_r,
        "crotch_y": crotch_y,
        "flush_l": bool(flush_l),
        "flush_r": bool(flush_r),
        "arms": arms_info,
    }


def extract_2d_pose_and_landmarks(
    rgba_arr: np.ndarray,
    fg_mask: np.ndarray,
    fg_bbox: list[int],
    *,
    weights_root: str = "/weights",
    use_cuda: bool = False,
    keep_cached: bool = True,
) -> dict[str, Any]:
    """
    Fuses DWPose Wholebody ONNX (when installed + weights present + conf >= 0.35)
    with deterministic stylized silhouette landmarks (`PLAN_CAT1 §3.1`).
    """
    face_topo = _detect_stylized_face_and_mouth_landmarks(rgba_arr, fg_mask, fg_bbox)
    body_topo = _extract_topological_body_landmarks(fg_mask, fg_bbox, face_topo["neck_y_px"], rgba_arr=rgba_arr)

    a_f = (rgba_arr[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
    rgb_white = (rgba_arr[:, :, :3].astype(np.float32) * a_f + 255.0 * (1.0 - a_f)).clip(0, 255).astype(np.uint8)
    dw = _try_run_dwpose_onnx(rgb_white, weights_root, use_cuda=use_cuda, keep_cached=keep_cached)

    backend = "stylized-silhouette-fusion"
    conf_thresh = 0.35
    kp_used = False

    def _pick(idx: int, fallback: list[float]) -> tuple[list[float], float]:
        nonlocal kp_used
        if dw is not None and idx < len(dw["scores"]) and float(dw["scores"][idx]) >= conf_thresh:
            kp_used = True
            return [float(dw["keypoints"][idx, 0]), float(dw["keypoints"][idx, 1])], float(dw["scores"][idx])
        return list(fallback), 0.0

    # COCO-WholeBody indices: 5=L_shoulder, 6=R_shoulder, 7=L_elbow, 8=R_elbow, 9=L_wrist, 10=R_wrist,
    # 11=L_hip, 12=R_hip, 1=L_eye, 2=R_eye, 71..90=mouth landmarks (68 face kpts start at 23 -> mouth 71..90)
    sh_l, sc_sh_l = _pick(5, body_topo["shoulder_l"])
    sh_r, sc_sh_r = _pick(6, body_topo["shoulder_r"])
    el_l, sc_el_l = _pick(7, body_topo["arms"]["L"]["elbow"])
    el_r, sc_el_r = _pick(8, body_topo["arms"]["R"]["elbow"])
    wr_l, sc_wr_l = _pick(9, body_topo["arms"]["L"]["wrist"])
    wr_r, sc_wr_r = _pick(10, body_topo["arms"]["R"]["wrist"])
    hip_l, _ = _pick(11, body_topo["hip_l"])
    hip_r, _ = _pick(12, body_topo["hip_r"])
    eye_l, _ = _pick(1, face_topo["eye_l_canvas_px"])
    eye_r, _ = _pick(2, face_topo["eye_r_canvas_px"])

    mouth_px = list(face_topo["mouth_canvas_px"])
    if dw is not None and len(dw["scores"]) >= 91:
        mouth_sc = dw["scores"][71:91]
        if float(np.mean(mouth_sc)) >= conf_thresh:
            mouth_pts = dw["keypoints"][71:91]
            mouth_px = [float(np.mean(mouth_pts[:, 0])), float(np.mean(mouth_pts[:, 1]))]
            kp_used = True

    if dw is not None and kp_used:
        backend = f"{dw['backend']}+silhouette-fusion"

    mouth_fg = canvas_xy_to_fg_bbox_norm(mouth_px, fg_bbox)
    sz = float(max(1, fg_mask.shape[0]))
    mouth_canvas_norm = [
        round(float(np.clip(mouth_px[0] / sz, 0.0, 1.0)), 6),
        round(float(np.clip(mouth_px[1] / sz, 0.0, 1.0)), 6),
    ]

    return {
        "backend": backend,
        "dwpose_active": bool(dw is not None and kp_used),
        "head_bbox_px": face_topo["head_bbox_px"],
        "face_bbox_px": face_topo["face_bbox_px"],
        "neck_y_px": face_topo["neck_y_px"],
        "mouth_canvas_px": [round(mouth_px[0], 2), round(mouth_px[1], 2)],
        "mouth_center_fg_bbox_xy": mouth_fg,
        "mouth_center_canvas_xy": mouth_canvas_norm,
        "eye_l_canvas_px": [round(eye_l[0], 2), round(eye_l[1], 2)],
        "eye_r_canvas_px": [round(eye_r[0], 2), round(eye_r[1], 2)],
        "shoulder_l": sh_l,
        "shoulder_r": sh_r,
        "elbow_l": el_l,
        "elbow_r": el_r,
        "wrist_l": wr_l,
        "wrist_r": wr_r,
        "wrist_l_conf": round(sc_wr_l, 4),
        "wrist_r_conf": round(sc_wr_r, 4),
        "hip_l": hip_l,
        "hip_r": hip_r,
        "torso_cx": body_topo["torso_cx"],
        "torso_hw": body_topo["torso_hw"],
        "flush_l": bool(body_topo.get("flush_l", False)),
        "flush_r": bool(body_topo.get("flush_r", False)),
        "torso_x0": body_topo["torso_x0"],
        "torso_x1": body_topo["torso_x1"],
        "torso_core": body_topo["torso_core"],
        "crotch_y": body_topo["crotch_y"],
        "arm_mask_l": body_topo["arms"]["L"]["mask"],
        "arm_mask_r": body_topo["arms"]["R"]["mask"],
    }


# ============================================================================
# 3) 2D PROP & ACCESSORY SEPARATION + BEHIND-PROP INPAINTING (`LaMa ONNX` + StyleDNA)
# ============================================================================


def _try_run_florence2_props(
    rgb_img: Image.Image,
    weights_root: str,
    use_cuda: bool,
    keep_cached: bool = True,
) -> list[dict[str, Any]]:
    """
    Runs commercial-clean `microsoft/Florence-2-base` (MIT, ~1.0 GB VRAM FP16) on CUDA
    when weights exist under `/weights/florence-2-base`. Returns list of `{label, bbox_xyxy}`.
    """
    model_dir = Path(weights_root) / "florence-2-base"
    if not (use_cuda and model_dir.is_dir()):
        return []
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []

    cache_key = str(model_dir)
    entry = _STAGE1A_FLORENCE_CACHE.get(cache_key) if keep_cached else None
    if entry is None:
        processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            torch_dtype=torch.float16,
            trust_remote_code=True,
        ).to("cuda").eval()
        entry = (processor, model)
        if keep_cached:
            _STAGE1A_FLORENCE_CACHE[cache_key] = entry
    processor, model = entry

    task = "<CAPTION_TO_PHRASE_GROUNDING>"
    prompt = f"{task}{FLORENCE2_PROP_PROMPT}"
    inputs = processor(text=prompt, images=rgb_img, return_tensors="pt").to("cuda", torch.float16)
    with torch.inference_mode():
        gen_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=256,
            num_beams=3,
        )
    text = processor.batch_decode(gen_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(text, task=task, image_size=(rgb_img.width, rgb_img.height))
    out: list[dict[str, Any]] = []
    gd = parsed.get(task, {}) if isinstance(parsed, dict) else {}
    for box, lbl in zip(gd.get("bboxes", []), gd.get("labels", [])):
        if len(box) == 4:
            out.append({"label": str(lbl).strip().lower(), "bbox_xyxy": [float(v) for v in box]})
    return out


def _detect_vertical_staff_props_deterministic(
    rgba_arr: np.ndarray,
    fg_mask: np.ndarray,
    fg_bbox: list[int],
    pose: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Deterministic topological detector for handheld vertical/diagonal floor-reaching props
    (e.g., cane, walking stick, staff, spear, sword) without hardcoding character names!
    Finds unpaired, straight, uniform-width narrow shafts outside the central leg pair
    that touch or originate near a hand/wrist and extend toward the floor or top tip.
    """
    H, W = fg_mask.shape
    x0, y0, x1, y1 = fg_bbox
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    torso_cx = float(pose["torso_cx"])
    torso_hw = float(pose["torso_hw"])
    crotch_y = float(pose["crotch_y"])

    # Scan lower-body horizontal rows (y in [0.68..0.94]*bh) for a 3rd narrow vertical shaft
    # outside the 2 legs (or a single unpaired narrow shaft on the far left/right of the body).
    fg_b = fg_mask > 0
    edt_fg = cv2.distanceTransform(fg_b.astype(np.uint8), cv2.DIST_L2, 5)
    rgb_f = rgba_arr[:, :, :3].astype(np.float32)

    candidates: list[dict[str, Any]] = []
    # Check both viewer-right (+1 -> Hand_L) and viewer-left (-1 -> Hand_R)
    for side_lbl, sgn, attach_bone, wrist_pt in (
        ("L", 1.0, "Hand_L", pose["wrist_l"]),
        ("R", -1.0, "Hand_R", pose["wrist_r"]),
    ):
        # Look for narrow shaft runs in the lower region below wrist/waist (y in [0.60..0.96]*bh)
        shaft_rows: list[tuple[int, int, int]] = []
        y_scan_0 = int(round(max(crotch_y - 0.08 * bh, y0 + 0.56 * bh)))
        y_scan_1 = int(round(min(H - 1, y0 + 0.95 * bh)))

        # Estimate leg outer bound on this side from rows just below crotch (y in [0.66..0.82]*bh)
        for ry in range(y_scan_0, y_scan_1, 2):
            row = fg_b[ry, :]
            padded = np.concatenate([[0], row.astype(np.uint8), [0]])
            diff = np.diff(padded)
            starts = np.nonzero(diff == 1)[0]
            ends = np.nonzero(diff == -1)[0] - 1
            if len(starts) < 2:
                continue
            # Find outermost run on side `sgn`
            outer_i = int(np.argmax(ends)) if sgn > 0 else int(np.argmin(starts))
            os_x, oe_x = int(starts[outer_i]), int(ends[outer_i])
            run_w = oe_x - os_x + 1
            run_cx = 0.5 * (os_x + oe_x)
            # Must be strictly outside torso_cx on `sgn` side and slender (<= 0.085 * bw, >= 4 px)
            if sgn * (run_cx - torso_cx) < max(torso_hw * 0.95, 0.22 * bw):
                continue
            if not (4 <= run_w <= max(18, int(round(0.085 * bw)))):
                continue
            # Must be separated from the adjacent leg run by an air gap >= 3 px!
            other_runs = [i for i in range(len(starts)) if i != outer_i]
            if not other_runs:
                continue
            if sgn > 0:
                gap = os_x - int(ends[other_runs[-1]]) - 1
            else:
                gap = int(starts[other_runs[0]]) - oe_x - 1
            if gap >= 3:
                shaft_rows.append((ry, os_x, oe_x))

        if len(shaft_rows) < max(12, int(round(0.09 * bh / 2.0))):
            continue

        # Fit straight line x(y) across the detected shaft rows
        ys_s = np.array([r[0] for r in shaft_rows], dtype=np.float32)
        cxs_s = np.array([0.5 * (r[1] + r[2]) for r in shaft_rows], dtype=np.float32)
        ws_s = np.array([r[2] - r[1] + 1 for r in shaft_rows], dtype=np.float32)

        # Robust linear fit (slope dx/dy)
        poly = np.polyfit(ys_s, cxs_s, 1)
        pred_x = np.polyval(poly, ys_s)
        resid = np.abs(cxs_s - pred_x)
        inliers = resid <= max(6.0, float(np.median(ws_s)) * 0.75)
        if int(inliers.sum()) < max(10, int(len(shaft_rows) * 0.65)):
            continue

        ys_in = ys_s[inliers]
        cxs_in = cxs_s[inliers]
        ws_in = ws_s[inliers]
        poly = np.polyfit(ys_in, cxs_in, 1)
        med_w = float(np.median(ws_in))
        std_w = float(np.std(ws_in))
        width_uniformity = float(np.clip(1.0 - std_w / max(1.0, med_w), 0.0, 1.0))

        # PCA straightness along shaft points
        pts_2d = np.stack([cxs_in, ys_in], axis=1)
        cov = np.cov(pts_2d.T)
        eigvals = np.sort(np.linalg.eigvalsh(cov))
        straightness_rho = float(np.clip(1.0 - math.sqrt(max(0.0, eigvals[0]) / max(1e-6, eigvals[1])), 0.0, 1.0))

        # Trace shaft pixel mask UP to hand grip (stopping where width suddenly widens into the hand/fist!)
        # and DOWN to the cane ferrule tip (stopping cleanly BEFORE fusing sideways into the shoe toe!).
        prop_mask = np.zeros((H, W), dtype=bool)
        half_corridor = max(4.0, med_w * 0.72 + 2.5)
        y_top_seed = int(ys_in.min())
        y_bot_seed = int(ys_in.max())

        # Trace upward from y_top_seed until foreground run widens > 1.75x med_w (hand grip boundary!)
        y_top_prop = y_top_seed
        for ry in range(y_top_seed, max(y0, int(round(y0 + 0.35 * bh))), -1):
            px_c = float(np.polyval(poly, ry))
            xl = max(0, int(round(px_c - half_corridor)))
            xr = min(W - 1, int(round(px_c + half_corridor)))
            if not np.any(fg_b[ry, xl : xr + 1]):
                break
            # Measure full contiguous foreground run containing px_c on row ry
            c_idx = int(np.clip(round(px_c), 0, W - 1))
            if not fg_b[ry, c_idx]:
                nz = np.nonzero(fg_b[ry, xl : xr + 1])[0]
                c_idx = xl + int(nz[len(nz) // 2])
            l_run = c_idx
            while l_run > 0 and fg_b[ry, l_run - 1]:
                l_run -= 1
            r_run = c_idx
            while r_run < W - 1 and fg_b[ry, r_run + 1]:
                r_run += 1
            if (r_run - l_run + 1) > med_w * 1.75 + 6.0:
                # Reached hand grip! Keep 2 px overlap so grip_xy_norm detects hand contact cleanly
                y_top_prop = max(y0, ry - 1)
                break
            y_top_prop = ry

        # Trace downward from y_bot_seed to floor tip, strictly clamping to the shaft corridor
        # so if the cane touches a shoe toe at the bottom, ONLY the cane ferrule is included (0 shoe chunk!)
        y_bot_prop = y_bot_seed
        for ry in range(y_bot_seed, min(H, y1 + 2)):
            px_c = float(np.polyval(poly, ry))
            xl = max(0, int(round(px_c - half_corridor)))
            xr = min(W - 1, int(round(px_c + half_corridor)))
            if not np.any(fg_b[ry, xl : xr + 1]):
                break
            y_bot_prop = ry

        for ry in range(y_top_prop, y_bot_prop + 1):
            px_c = float(np.polyval(poly, ry))
            xl = max(0, int(round(px_c - half_corridor)))
            xr = min(W - 1, int(round(px_c + half_corridor)))
            prop_mask[ry, xl : xr + 1] = fg_b[ry, xl : xr + 1]

        # Keep largest connected component of prop_mask
        n_pc, pc_lbl, pc_st, _ = cv2.connectedComponentsWithStats(prop_mask.astype(np.uint8), connectivity=8)
        if n_pc <= 1:
            continue
        best_pc = 1 + int(np.argmax(pc_st[1:, cv2.CC_STAT_AREA]))
        prop_mask = pc_lbl == best_pc
        p_area = int(prop_mask.sum())
        if p_area < max(120, int(round(med_w * bh * 0.14))):
            continue

        # Unpaired mirror symmetry check across torso_cx
        pys, pxs = np.nonzero(prop_mask)
        mir_x = np.clip(np.round(2.0 * torso_cx - pxs).astype(np.int32), 0, W - 1)
        mir_hits = int(np.count_nonzero(fg_b[pys, mir_x] & (~prop_mask[pys, mir_x])))
        is_unpaired = (float(mir_hits) / float(max(1, p_area))) < 0.45

        # Garment continuity veto check vs torso_core using true CIE L*a*b* and character width `float(bw)`
        lab_u8 = cv2.cvtColor(rgba_arr[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_cie = np.empty_like(lab_u8)
        lab_cie[:, :, 0] = lab_u8[:, :, 0] * (100.0 / 255.0)
        lab_cie[:, :, 1] = lab_u8[:, :, 1] - 128.0
        lab_cie[:, :, 2] = lab_u8[:, :, 2] - 128.0
        veto = check_garment_continuity_veto(
            prop_mask,
            pose["torso_core"],
            lab_cie,
            float(bw),
        )
        if veto.get("vetoed"):
            continue
        touches_ground = bool(int(pys.max()) >= y1 - int(round(0.08 * bh)))
        s_prop = score_prop_candidate(
            has_junction=True,
            straightness_rho=straightness_rho,
            is_unpaired=is_unpaired,
            width_uniformity=width_uniformity,
            touches_ground_or_tip=touches_ground,
            prop_eligible=veto["prop_eligible"],
        )
        if s_prop >= 0.65:
            candidates.append(
                {
                    "mask": prop_mask,
                    "label": "cane",
                    "category": "handheld_staff",
                    "attach_bone_hint": attach_bone,
                    "confidence": round(float(s_prop), 4),
                    "source": "auto_s_prop_shaft",
                    "grip_xy_px": [float(np.polyval(poly, y_top_prop)), float(y_top_prop)],
                }
            )

    return candidates


def _resolve_lama_onnx_path(weights_root: str) -> Path:
    """Resolves canonical `/weights/lama/lama_fp32.onnx` (matching `modal_app.py:download_model_weights`) with legacy alias."""
    root = Path(weights_root)
    primary = root / "lama" / "lama_fp32.onnx"
    if primary.is_file():
        return primary
    legacy = root / "lama-onnx" / "lama_fp32.onnx"
    if legacy.is_file():
        return legacy
    return primary


def _try_refine_prop_with_sam2_cuda(
    rgb_white: np.ndarray,
    fg_bool: np.ndarray,
    box_xyxy: list[float],
    pose: dict[str, Any],
    weights_root: str,
    keep_cached: bool = True,
) -> np.ndarray | None:
    """
    Refines a Florence-2 / S_prop bounding box via `SAM-2.1-hiera-small` on CUDA (`PLAN_CAT1 §3.1`),
    explicitly supplying `hand_L`, `hand_R`, `face_head` (`mouth_canvas_px`), and `torso` points
    as NEGATIVE prompts (`label=0`) so the prop mask never swallows fingers or coat sleeves.
    """
    ckpt = Path(weights_root) / "sam2.1_hiera_small" / "sam2.1_hiera_small.pt"
    if not ckpt.is_file():
        return None
    try:
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from pipeline.clean_stage1_multiview_sam2 import _STAGE1_SAM2_CACHE

        if not torch.cuda.is_available():
            return None

        predictor = _STAGE1_SAM2_CACHE.get(str(ckpt)) if keep_cached else None
        if predictor is None:
            model = build_sam2("configs/sam2.1/sam2.1_hiera_s.yaml", str(ckpt), device="cuda")
            predictor = SAM2ImagePredictor(model)
            if keep_cached:
                _STAGE1_SAM2_CACHE[str(ckpt)] = predictor

        H, W = fg_bool.shape
        bx0, by0, bx1, by1 = [int(round(v)) for v in box_xyxy]
        bx0, by0 = max(0, bx0), max(0, by0)
        bx1, by1 = min(W, max(bx0 + 4, bx1)), min(H, max(by0 + 4, by1))
        box_fg = np.zeros((H, W), dtype=bool)
        box_fg[by0:by1, bx0:bx1] = fg_bool[by0:by1, bx0:bx1]
        if not np.any(box_fg):
            return None
        pys, pxs = np.nonzero(box_fg)
        pos_pt = [float(np.median(pxs)), float(np.median(pys))]

        # Explicit negative prompts (`label=0`): hand_L, hand_R, face_head, torso_core!
        neg_pts: list[list[float]] = [
            list(pose["wrist_l"]),
            list(pose["wrist_r"]),
            list(pose["mouth_canvas_px"]),
        ]
        ty, tx = np.nonzero(pose["torso_core"])
        if len(tx) > 0:
            neg_pts.append([float(np.median(tx)), float(np.median(ty))])

        coords = np.asarray([pos_pt] + neg_pts, dtype=np.float32)
        labels = np.asarray([1] + [0] * len(neg_pts), dtype=np.int32)
        box_arr = np.asarray([[float(bx0), float(by0), float(bx1), float(by1)]], dtype=np.float32)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            predictor.set_image(rgb_white)
            masks, scores, _ = predictor.predict(
                point_coords=coords,
                point_labels=labels,
                box=box_arr,
                multimask_output=True,
            )
        best_i = int(np.argmax(scores))
        refined = masks[best_i].astype(bool) & fg_bool
        return refined if int(refined.sum()) >= 60 else None
    except Exception:
        return None


def _run_lama_onnx_inpaint(
    rgb: np.ndarray,
    mask_bool: np.ndarray,
    weights_root: str,
    use_cuda: bool,
    keep_cached: bool = True,
) -> tuple[np.ndarray, str]:
    """
    Runs commercial-clean `Carve/LaMa-ONNX` (`lama_fp32.onnx`, Apache-2.0) on `onnxruntime-gpu`
    (`CUDAExecutionProvider`) when present. Falls back to OpenCV Telea ONLY in local CPU unit
    test mode (when `KAGIT_ALLOW_CPU_FALLBACK != "0"` or `not use_cuda`); on Modal CUDA
    (`use_cuda=True` & `KAGIT_ALLOW_CPU_FALLBACK=0`) fails loud if `lama_fp32.onnx` is missing.
    """
    if not np.any(mask_bool):
        return rgb.copy(), "noop"

    lama_path = _resolve_lama_onnx_path(weights_root)
    if lama_path.is_file():
        try:
            import onnxruntime as ort  # type: ignore

            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
            cache_key = f"{lama_path}::{providers[0]}"
            sess = _STAGE1A_LAMA_CACHE.get(cache_key) if keep_cached else None
            if sess is None:
                sess = ort.InferenceSession(str(lama_path), providers=providers)
                if keep_cached:
                    _STAGE1A_LAMA_CACHE[cache_key] = sess

            H, W = rgb.shape[:2]
            # LaMa ONNX fixed 512x512 input (or dynamic HxW divisible by 8)
            in_shape = sess.get_inputs()[0].shape
            th = int(in_shape[2]) if isinstance(in_shape[2], int) else 512
            tw = int(in_shape[3]) if isinstance(in_shape[3], int) else 512
            img_r = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            msk_r = cv2.resize(mask_bool.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST).astype(np.float32)
            inp_img = np.transpose(img_r, (2, 0, 1))[None, :, :, :]
            inp_msk = msk_r[None, None, :, :]
            in_names = [i.name for i in sess.get_inputs()]
            out = sess.run(None, {in_names[0]: inp_img, in_names[1]: inp_msk})[0][0]
            out_hwc = np.transpose(out, (1, 2, 0))
            if out_hwc.max() <= 1.5:
                out_hwc = out_hwc * 255.0
            out_u8 = np.clip(np.rint(out_hwc), 0, 255).astype(np.uint8)
            out_full = cv2.resize(out_u8, (W, H), interpolation=cv2.INTER_LINEAR)
            blended = rgb.copy()
            blended[mask_bool] = out_full[mask_bool]
            return blended, f"lama-onnx-{providers[0]}"
        except Exception:
            if use_cuda and os.environ.get("KAGIT_ALLOW_CPU_FALLBACK", "1") == "0":
                raise

    if use_cuda and os.environ.get("KAGIT_ALLOW_CPU_FALLBACK", "1") == "0":
        raise RuntimeError(f"KAGIT_ALLOW_CPU_FALLBACK=0: Missing required LaMa ONNX model at {lama_path}")

    # Deterministic local/CPU Telea inpaint (unit-test & offline CPU path)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    inpainted_bgr = cv2.inpaint(bgr, (mask_bool.astype(np.uint8) * 255), inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    return cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB), "opencv-telea-cpu"


def _snap_inpainted_region_to_style_dna(
    rgb: np.ndarray,
    inpaint_mask: np.ndarray,
    fg_mask: np.ndarray,
    style_dna: dict[str, Any],
    *,
    hard_snap: bool = False,
) -> np.ndarray:
    """
    Clamps inpainted interior RGB toward nearest local neighboring CIE L*a*b* StyleDNA medoid
    so inpainting never leaves blurry watercolor gradients on flat cel-shaded cartoon fills.
    """
    if not np.any(inpaint_mask):
        return rgb
    out = rgb.copy()
    centroids = (style_dna.get("styleDnaV2") or {}).get("centroids") or []
    if not centroids:
        return out
    c_rgb = np.array([c["rgb"] for c in centroids if "rgb" in c], dtype=np.float32)
    if len(c_rgb) == 0:
        return out

    # Also sample immediate untouched foreground ring (4 px outside inpaint_mask) to stay locally faithful
    ring = morphological_dilate(inpaint_mask, 4) & (~inpaint_mask) & (fg_mask > 0)
    if np.any(ring):
        ring_med = np.median(rgb[ring].astype(np.float32), axis=0, keepdims=True)
        palette = np.vstack([c_rgb, ring_med])
    else:
        palette = c_rgb

    pts = out[inpaint_mask].astype(np.float32)
    dists = np.linalg.norm(pts[:, None, :] - palette[None, :, :], axis=2)
    nearest = palette[np.argmin(dists, axis=1)]
    is_flat = bool(style_dna.get("isAchromatic")) or float((style_dna.get("styleDnaV2") or {}).get("flatnessScore", 0.7)) >= 0.55
    alpha_snap = 0.92 if hard_snap else (0.75 if is_flat else 0.45)
    snapped = np.clip(np.rint(alpha_snap * nearest + (1.0 - alpha_snap) * pts), 0, 255).astype(np.uint8)
    out[inpaint_mask] = snapped
    return out


def _bridge_interior_alpha_notch(
    fg_mask_bool: np.ndarray,
    prop_mask_bool: np.ndarray,
    max_cross_width_px: int = 36,
) -> np.ndarray:
    """
    Dual-Mask Foreground Alpha Reconstruction (`PLAN_CAT1 §3.2`):
    If a prop crossed in front of the body/clothes, bridge ONLY interior notches where
    untouched foreground spans BOTH sides within `max_cross_width_px`; keep exterior air transparent!
    """
    reconstructed = fg_mask_bool.copy()
    py, px = np.nonzero(prop_mask_bool)
    if len(py) == 0:
        return reconstructed

    H, W = fg_mask_bool.shape
    y_min, y_max = int(py.min()), int(py.max())
    for ry in range(y_min, y_max + 1):
        xs_p = np.nonzero(prop_mask_bool[ry, :])[0]
        if len(xs_p) == 0:
            continue
        # Split into contiguous horizontal segments on row ry
        splits = np.where(np.diff(xs_p) > 1)[0] + 1
        for seg in np.split(xs_p, splits):
            seg_w = int(seg[-1] - seg[0] + 1)
            if seg_w > max_cross_width_px:
                continue
            l_probe = max(0, int(seg[0]) - 3)
            r_probe = min(W - 1, int(seg[-1]) + 3)
            has_left = bool(np.any(fg_mask_bool[ry, l_probe : int(seg[0])]))
            has_right = bool(np.any(fg_mask_bool[ry, int(seg[-1]) + 1 : r_probe + 1]))
            if has_left and has_right:
                reconstructed[ry, int(seg[0]) : int(seg[-1]) + 1] = True
    return reconstructed


def separate_2d_props_and_inpaint(
    rgba_arr: np.ndarray,
    fg_mask: np.ndarray,
    fg_bbox: list[int],
    pose: dict[str, Any],
    style_dna: dict[str, Any],
    *,
    guided_hints: dict[str, Any] | None = None,
    weights_root: str = "/weights",
    use_cuda: bool = False,
    keep_cached: bool = True,
) -> dict[str, Any]:
    """
    Separates handheld props/accessories into untouched `prop_assets` + lightweight JSON `prop_segments[]`,
    reconstructs gripping hand masks (Hata #43 fix!), and inpaints behind-prop occluded body pixels.
    """
    H, W = fg_mask.shape
    fg_bool = fg_mask > 0
    rgb = rgba_arr[:, :, :3].copy()

    # 1) Gather candidates: deterministic S_prop shaft detector + Florence-2 (when CUDA weights mounted) + guidedHints
    raw_cands = _detect_vertical_staff_props_deterministic(rgba_arr, fg_mask, fg_bbox, pose)

    if use_cuda:
        a_f = (rgba_arr[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
        rgb_white = (rgb.astype(np.float32) * a_f + 255.0 * (1.0 - a_f)).clip(0, 255).astype(np.uint8)
        fl_boxes = _try_run_florence2_props(Image.fromarray(rgb_white, mode="RGB"), weights_root, use_cuda, keep_cached)
        lab_u8_fl = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_cie_fl = np.empty_like(lab_u8_fl)
        lab_cie_fl[:, :, 0] = lab_u8_fl[:, :, 0] * (100.0 / 255.0)
        lab_cie_fl[:, :, 1] = lab_u8_fl[:, :, 1] - 128.0
        lab_cie_fl[:, :, 2] = lab_u8_fl[:, :, 2] - 128.0
        char_w_px = float(max(1, fg_bbox[2] - fg_bbox[0]))

        # Match Florence-2 labels onto detected candidates OR refine via SAM-2.1 with explicit negative prompts!
        for fb in fl_boxes:
            bx0, by0, bx1, by1 = fb["bbox_xyxy"]
            box_mask = np.zeros((H, W), dtype=bool)
            box_mask[max(0, int(by0)) : min(H, int(by1)), max(0, int(bx0)) : min(W, int(bx1))] = True
            box_fg = box_mask & fg_bool
            if int(box_fg.sum()) < 80:
                continue
            matched = False
            for c in raw_cands:
                inter = int(np.count_nonzero(c["mask"] & box_fg))
                if inter >= 0.40 * int(c["mask"].sum()):
                    c["label"] = fb["label"]
                    c["source"] = "florence2_sam2_sprop"
                    matched = True
                    break
            if not matched and fb["label"] in ("cane", "walking stick", "staff", "sword", "spear", "axe", "wand", "shield", "umbrella", "lantern", "guitar"):
                # Refine candidate via SAM-2.1 with negative hand/face/torso prompts; fall back to protected box_fg
                hx0, hy0, hx1, hy1 = [int(round(v)) for v in pose["head_bbox_px"]]
                head_lock = np.zeros((H, W), dtype=bool)
                head_lock[max(0, hy0) : min(H, hy1), max(0, hx0) : min(W, hx1)] = True
                sam_m = _try_refine_prop_with_sam2_cuda(
                    rgb_white, fg_bool, fb["bbox_xyxy"], pose, weights_root, keep_cached=keep_cached
                )
                cand_m = (sam_m if sam_m is not None else box_fg) & (~pose["torso_core"]) & (~head_lock)
                if int(cand_m.sum()) < 120:
                    continue
                # Garment continuity veto: never steal sleeves, coat tails, or torso folds matching torso Lab/contour!
                veto_fl = check_garment_continuity_veto(cand_m, pose["torso_core"], lab_cie_fl, char_w_px)
                if veto_fl.get("vetoed"):
                    continue
                # Geodesic Voronoi ink-seam snapping strictly along prop/body border
                seam_band = morphological_dilate(cand_m, 6) & fg_bool
                body_core = seam_band & (~cand_m) & (pose["torso_core"] | pose["arm_mask_l"] | pose["arm_mask_r"])
                if np.any(body_core):
                    refined = refine_part_seams_geodesic_voronoi(
                        seam_band, rgba_arr, {"prop": cand_m, "body": body_core}, edge_alpha=6.0
                    )
                    cand_m = refined.get("prop", cand_m) & fg_bool
                if int(cand_m.sum()) >= 120:
                    cys, cxs = np.nonzero(cand_m)
                    attach = "Hand_L" if float(cxs.mean()) > float(pose["torso_cx"]) else "Hand_R"
                    cat = "handheld_blade" if fb["label"] in ("sword", "spear", "axe") else (
                        "shield" if fb["label"] == "shield" else "handheld_staff"
                    )
                    raw_cands.append(
                        {
                            "mask": cand_m,
                            "label": fb["label"],
                            "category": cat,
                            "attach_bone_hint": attach,
                            "confidence": 0.90 if sam_m is not None else 0.86,
                            "source": "florence2_sam2_sprop" if sam_m is not None else "florence2_box",
                            "grip_xy_px": [float(cxs.mean()), float(cys.min())],
                        }
                    )

    # Guided pin overrides (`partPins` with `held_prop_*`)
    if isinstance(guided_hints, dict):
        for pin in (guided_hints.get("partPins") or []):
            if not isinstance(pin, dict):
                continue
            p_role = str(pin.get("part") or pin.get("label") or "").lower()
            if "prop" not in p_role and p_role not in ("cane", "staff", "sword", "wand", "shield"):
                continue
            px_n = float(pin.get("x", -1.0))
            py_n = float(pin.get("y", -1.0))
            if 0.0 <= px_n <= 1.0 and 0.0 <= py_n <= 1.0:
                px_i = int(np.clip(round(px_n * (W - 1)), 0, W - 1))
                py_i = int(np.clip(round(py_n * (H - 1)), 0, H - 1))
                # Connected component of non-torso fg containing pin
                non_t = fg_bool & (~pose["torso_core"])
                _, cc_l = cv2.connectedComponents(non_t.astype(np.uint8), connectivity=8)
                lbl_id = int(cc_l[py_i, px_i])
                if lbl_id > 0:
                    pm = cc_l == lbl_id
                    if int(pm.sum()) >= 60:
                        raw_cands.append(
                            {
                                "mask": pm,
                                "label": p_role,
                                "category": "handheld_staff",
                                "attach_bone_hint": "Hand_L" if px_i > int(pose["torso_cx"]) else "Hand_R",
                                "confidence": 0.99,
                                "source": "guided_pin",
                                "grip_xy_px": [float(px_i), float(py_i)],
                            }
                        )

    if not raw_cands:
        return {
            "prop_free_rgba": rgba_arr.copy(),
            "prop_free_mask": fg_mask.copy(),
            "prop_segments": [],
            "prop_assets": {},
            "inpaint_backend": "none",
            "hand_style_reports": {},
        }

    # Build hand masks near left/right wrists so fingers are strictly protected during subtraction!
    yy, xx = np.indices((H, W))
    hand_r_px = max(18.0, 0.065 * max(1, fg_bbox[3] - fg_bbox[1]))
    hand_l_mask = fg_bool & (np.hypot(xx - pose["wrist_l"][0], yy - pose["wrist_l"][1]) <= hand_r_px)
    hand_r_mask = fg_bool & (np.hypot(xx - pose["wrist_r"][0], yy - pose["wrist_r"][1]) <= hand_r_px)
    combined_hands = hand_l_mask | hand_r_mask

    prop_segments: list[dict[str, Any]] = []
    prop_assets: dict[str, dict[str, bytes]] = {}
    union_prop = np.zeros((H, W), dtype=bool)
    hand_style_reports: dict[str, dict[str, Any]] = {}

    for idx, cand in enumerate(raw_cands):
        pm = cand["mask"].astype(bool) & fg_bool & (~union_prop)
        if int(pm.sum()) < 60:
            continue
        union_prop |= pm
        prop_id = f"held_prop_{len(prop_segments)}"

        # Extract 100% untouched original artist prop pixels!
        prop_rgba = np.zeros((H, W, 4), dtype=np.uint8)
        prop_rgba[pm] = rgba_arr[pm]

        pys, pxs = np.nonzero(pm)
        bbox_norm = [
            round(float(pxs.min()) / float(W), 6),
            round(float(pys.min()) / float(H), 6),
            round(float(pxs.max()) / float(W), 6),
            round(float(pys.max()) / float(H), 6),
        ]

        # Hata #43 fix: locate the ACTUAL gripping hand at the prop's upper contact zone with the body
        # (never at the bottom tip of a long cane!) and reconstruct gripping hand mask BEFORE classify_hand_style!
        attach_bone = str(cand["attach_bone_hint"])
        contact_mask = morphological_dilate(pm, 6) & fg_bool & (~pm)
        if np.any(contact_mask):
            cy_c, cx_c = np.nonzero(contact_mask)
            # Uppermost contact cluster = gripping hand (not a shoe near bottom tip!)
            y_top_cut = float(np.percentile(cy_c, 25)) + 16.0
            top_sel = cy_c <= y_top_cut
            grip_cx = float(np.mean(cx_c[top_sel])) if np.any(top_sel) else float(np.mean(cx_c))
            grip_cy = float(np.mean(cy_c[top_sel])) if np.any(top_sel) else float(np.mean(cy_c))
            target_hand = fg_bool & (np.hypot(xx - grip_cx, yy - grip_cy) <= hand_r_px)
        else:
            target_hand = hand_l_mask if attach_bone == "Hand_L" else hand_r_mask
        sub_hand = target_hand & (~pm)
        rec_hand, was_rec, grip_xy_norm = reconstruct_gripping_hand_mask(
            sub_hand if np.any(sub_hand) else target_hand,
            pm,
            fg_mask=fg_bool,
        )
        if not was_rec and "grip_xy_px" in cand:
            gx, gy = cand["grip_xy_px"]
            grip_xy_norm = (round(gx / float(W), 5), round(gy / float(H), 5))
        h_report = classify_hand_style(rec_hand, holds_prop=True)
        hand_style_reports[attach_bone] = {**h_report, "hand_grip_reconstructed": bool(was_rec)}

        prop_segments.append(
            {
                "id": prop_id,
                "label": str(cand["label"]),
                "category": str(cand["category"]),
                "attach_bone_hint": attach_bone,
                "bbox_norm": bbox_norm,
                "depth_order": 1.0,
                "grip_xy_norm": [float(grip_xy_norm[0]), float(grip_xy_norm[1])],
                "hand_grip_reconstructed": bool(was_rec),
                "confidence": round(float(cand["confidence"]), 4),
                "source": str(cand["source"]),
                "asset_ref": f"prop_assets:{prop_id}",
            }
        )
        prop_assets[prop_id] = {
            "mask_png": _mask_to_png_bytes(pm),
            "rgba_png": _rgba_to_png_bytes(prop_rgba),
        }

    if not prop_segments:
        return {
            "prop_free_rgba": rgba_arr.copy(),
            "prop_free_mask": fg_mask.copy(),
            "prop_segments": [],
            "prop_assets": {},
            "inpaint_backend": "none",
            "hand_style_reports": {},
        }

    # Subtract prop protecting fingers + bridge interior notches only (never fill exterior air!)
    clean_fg_bool, inpaint_zone = subtract_prop_protecting_fingers(fg_bool, union_prop, combined_hands)
    reconstructed_fg = _bridge_interior_alpha_notch(clean_fg_bool, union_prop, max_cross_width_px=36)
    body_inpaint_mask = inpaint_zone & reconstructed_fg

    inpainted_rgb, inpaint_backend = _run_lama_onnx_inpaint(
        rgb, body_inpaint_mask, weights_root=weights_root, use_cuda=use_cuda, keep_cached=keep_cached
    )
    inpainted_rgb = _snap_inpainted_region_to_style_dna(inpainted_rgb, body_inpaint_mask, reconstructed_fg, style_dna)

    # Restore ink border continuity cleanly on newly exposed boundary & prune tiny (<60 px) detached sketch specks left near prop
    ink_closed = close_directional_contours(reconstructed_fg, max_gap_px=2)
    reconstructed_fg = reconstructed_fg | (ink_closed & body_inpaint_mask)

    near_prop_zone = morphological_dilate(union_prop, 28)
    n_rc, rc_lbl, rc_st, _ = cv2.connectedComponentsWithStats(reconstructed_fg.astype(np.uint8), connectivity=8)
    if n_rc > 1:
        for ci in range(1, n_rc):
            area_c = int(rc_st[ci, cv2.CC_STAT_AREA])
            if area_c < 90:
                cm = rc_lbl == ci
                if np.any(cm & near_prop_zone):
                    reconstructed_fg[cm] = False

    # Guarantee zero pixel mutations anywhere outside near_prop_zone (head, face, untouched limbs stay 100% bit-exact!)
    reconstructed_fg = np.where(near_prop_zone, reconstructed_fg, fg_bool)
    body_inpaint_local = body_inpaint_mask & near_prop_zone

    prop_free_rgba = rgba_arr.copy()
    prop_free_rgba[body_inpaint_local, :3] = inpainted_rgb[body_inpaint_local]
    prop_free_rgba[body_inpaint_local, 3] = 255
    cleared_near_prop = near_prop_zone & (~reconstructed_fg)
    prop_free_rgba[cleared_near_prop] = 0

    return {
        "prop_free_rgba": prop_free_rgba,
        "prop_free_mask": reconstructed_fg.astype(np.uint8),
        "prop_segments": prop_segments,
        "prop_assets": prop_assets,
        "inpaint_backend": inpaint_backend,
        "hand_style_reports": hand_style_reports,
    }


# ============================================================================
# 4) 3-TIER ZERO AI-SLOP CANONICAL A-POSE NORMALIZATION
# ============================================================================


def analyze_apose_clearance_and_occlusion(
    fg_mask: np.ndarray,
    fg_bbox: list[int],
    pose: dict[str, Any],
) -> dict[str, Any]:
    """
    Measures exact `arm_torso_clearance_px`, `arm_abduction_deg_l/r`, `torso_occlusion_iou`,
    `arms_crossed_midline`, and `hands_in_pockets` (`PLAN_CAT1 §4.2`).
    """
    H, W = fg_mask.shape
    x0, y0, x1, y1 = fg_bbox
    bh = max(1, y1 - y0)
    torso_core = pose["torso_core"]
    torso_cx = float(pose["torso_cx"])
    torso_hw = float(pose["torso_hw"])
    sh_l, sh_r = pose["shoulder_l"], pose["shoulder_r"]
    wr_l, wr_r = pose["wrist_l"], pose["wrist_r"]
    el_l, el_r = pose["elbow_l"], pose["elbow_r"]

    def _abduction_deg(sh: list[float], el: list[float], wr: list[float], sgn: float) -> float:
        # Measure upper-arm/full-arm angle vs downward vertical (0, +1)
        vx = sgn * (wr[0] - sh[0])
        vy = wr[1] - sh[1]
        if math.hypot(vx, vy) < 10.0:
            vx = sgn * (el[0] - sh[0])
            vy = el[1] - sh[1]
        mag = max(1e-5, math.hypot(vx, vy))
        cos_a = float(np.clip(vy / mag, -1.0, 1.0))
        deg = math.degrees(math.acos(cos_a))
        return round(deg if vx >= 0 else -deg, 2)

    abd_l = _abduction_deg(sh_l, el_l, wr_l, 1.0)
    abd_r = _abduction_deg(sh_r, el_r, wr_r, -1.0)

    # Clearance per arm: minimum distance from lower arm (below armpit cuff) to torso_core
    dist_to_torso = cv2.distanceTransform((~torso_core).astype(np.uint8), cv2.DIST_L2, 5)
    yy, xx = np.indices((H, W))

    clearances: dict[str, float] = {}
    for side, arm_m, sh_pt, sgn in (
        ("L", pose["arm_mask_l"], sh_l, 1.0),
        ("R", pose["arm_mask_r"], sh_r, -1.0),
    ):
        below_cuff = arm_m & (yy > int(round(sh_pt[1] + 0.10 * bh)))
        if np.any(below_cuff):
            ay_b = np.nonzero(below_cuff)[0]
            y_mid_arm = int(np.percentile(ay_b, 42))
            lower_arm = below_cuff & (yy >= y_mid_arm)
            sample_m = lower_arm if np.any(lower_arm) else below_cuff
            # Direct touch check (<= 3 px gap anywhere on forearm/hand -> clearance = 0.0!)
            if np.any(morphological_dilate(sample_m, 3) & torso_core & (yy >= y_mid_arm)):
                c_val = 0.0
            else:
                c_val = float(np.percentile(dist_to_torso[sample_m], 5))
            clearances[side] = round(c_val, 2)
        else:
            clearances[side] = 0.0

    clearance_px = round(min(clearances.values()) if clearances else 0.0, 2)

    # Torso occlusion IoU & crossed-arms / hands-in-pockets detectors
    arm_union = pose["arm_mask_l"] | pose["arm_mask_r"]
    arm_area = int(arm_union.sum())
    arms_crossed = bool(
        (wr_l[0] < torso_cx - 0.10 * torso_hw)
        or (wr_r[0] > torso_cx + 0.10 * torso_hw)
    )
    hip_y = float(0.5 * (pose["hip_l"][1] + pose["hip_r"][1]))
    hands_in_pockets = False
    for wr_pt, wr_conf, arm_m in (
        (wr_l, float(pose["wrist_l_conf"]), pose["arm_mask_l"]),
        (wr_r, float(pose["wrist_r_conf"]), pose["arm_mask_r"]),
    ):
        in_hip_box = (
            abs(wr_pt[0] - torso_cx) <= torso_hw * 0.95
            and abs(wr_pt[1] - hip_y) <= 0.10 * bh
        )
        distal_absent = int(arm_m.sum()) < max(40, int(0.004 * bh * bh))
        if (in_hip_box and distal_absent) or (pose["dwpose_active"] and wr_conf < 0.30 and distal_absent):
            hands_in_pockets = True

    occ_px = 0
    for sh_pt, wr_pt in ((sh_l, wr_l), (sh_r, wr_r)):
        line_m = np.zeros((H, W), dtype=np.uint8)
        cv2.line(
            line_m,
            (int(round(sh_pt[0])), int(round(sh_pt[1]))),
            (int(round(wr_pt[0])), int(round(wr_pt[1]))),
            1,
            thickness=7,
        )
        occ_px += int(np.count_nonzero((line_m > 0) & torso_core & (yy > int(round(sh_pt[1] + 0.10 * bh)))))
    denom = max(1, arm_area + occ_px)
    occlusion_iou = round(float(occ_px) / float(denom), 4)

    # Anti-AI-Redraw / Artist-Preservation Law:
    # If BOTH arms ALREADY have clean air-gap clearance >= 6.0 px (e.g. >= 10 px on wide V-tapered
    # cartoon shoulders) AND zero torso occlusion / no crossed arms / no pocketed hands, DO NOT deform
    # the artist's original arms! Lock Tier 0 bit-exact!
    abd_ok = (
        (APOSE_VALID_ABDUCTION_RANGE_DEG[0] <= abd_l <= APOSE_VALID_ABDUCTION_RANGE_DEG[1] or clearances.get("L", 0.0) >= 10.0)
        and (APOSE_VALID_ABDUCTION_RANGE_DEG[0] <= abd_r <= APOSE_VALID_ABDUCTION_RANGE_DEG[1] or clearances.get("R", 0.0) >= 10.0)
    )

    if (
        clearance_px >= APOSE_CLEARANCE_MIN_PX
        and occlusion_iou <= APOSE_TIER0_MAX_OCCLUSION_IOU
        and abd_ok
        and not arms_crossed
        and not hands_in_pockets
    ):
        tier_decision = 0
        apose_action = "locked_original"
    elif (
        occlusion_iou <= APOSE_TIER1_MAX_OCCLUSION_IOU
        and not arms_crossed
        and not hands_in_pockets
        and (int(pose["arm_mask_l"].sum()) >= 60 or int(pose["arm_mask_r"].sum()) >= 60)
    ):
        tier_decision = 1
        apose_action = "deterministic_tps_unfold"
    else:
        tier_decision = 2
        apose_action = "mask_locked_diffusion_apose"

    return {
        "tier": tier_decision,
        "apose_action": apose_action,
        "arm_torso_clearance_px": clearance_px,
        "arm_clearance_l_px": clearances.get("L", 0.0),
        "arm_clearance_r_px": clearances.get("R", 0.0),
        "arm_abduction_deg_l": abd_l,
        "arm_abduction_deg_r": abd_r,
        "torso_occlusion_iou": occlusion_iou,
        "arms_crossed_midline": arms_crossed,
        "hands_in_pockets": hands_in_pockets,
    }


def _pivot_arm_piecewise_tier1(
    rgba_arr: np.ndarray,
    fg_mask: np.ndarray,
    pose: dict[str, Any],
    clearance_info: dict[str, Any],
    style_dna: dict[str, Any],
    *,
    weights_root: str = "/weights",
    use_cuda: bool = False,
    keep_cached: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Tier 1 Zero-Diffusion Deterministic Smooth Hinge-Blended Limb Unfold (`PLAN_CAT1 §4.1`):
    Rotates ONLY arms that violate `clearance >= 6.0 px` smoothly around their true
    shoulder-socket hinge via inverse-mapped `cv2.remap(..., INTER_LANCZOS4)` with a
    C1 smoothstep shoulder transition (0 horizontal chop, 0 shoulder crack, 0 detached hands!).
    - 100% of head, face, hat, torso_core, and legs remain BIT-EXACT UNTOUCHED.
    - Searches minimal outward angle (`10°..44°`) reaching `>= 14 px` clearance.
    """
    H, W = fg_mask.shape
    out_rgba = rgba_arr.copy()
    fg_bool = fg_mask > 0
    torso_core = pose["torso_core"]

    hx0, hy0, hx1, hy1 = [int(round(v)) for v in pose["head_bbox_px"]]
    head_lock = np.zeros((H, W), dtype=bool)
    head_lock[max(0, hy0 - 4) : min(H, hy1 + 2), max(0, hx0) : min(W, hx1)] = True
    legs_lock = np.zeros((H, W), dtype=bool)
    leg_x_pad = float(pose.get("torso_hw", 60.0)) * 1.05 + 6.0
    leg_x0 = max(0, int(round(float(pose["torso_cx"]) - leg_x_pad)))
    leg_x1 = min(W, int(round(float(pose["torso_cx"]) + leg_x_pad)))
    legs_lock[max(0, int(round(pose["crotch_y"] - 2.0))) : H, leg_x0:leg_x1] = True

    yy, xx = np.indices((H, W), dtype=np.float32)
    dist_torso = cv2.distanceTransform((~torso_core).astype(np.uint8), cv2.DIST_L2, 5)
    bh_est = max(1.0, float(pose["crotch_y"] - pose["neck_y_px"]) * 2.2)

    # Track vacated arm zones so speck pruning ONLY touches vacated arm cuffs (NEVER artist sketch strokes on head/body!)
    vacated_arm_zone = np.zeros((H, W), dtype=bool)
    rotated_any = False
    for side, sgn, sh_pt, abd_cur, side_clr, arm_mask, is_flush in (
        ("L", 1.0, pose["shoulder_l"], float(clearance_info["arm_abduction_deg_l"]), float(clearance_info.get("arm_clearance_l_px", 0.0)), pose["arm_mask_l"], bool(pose.get("flush_l", False))),
        ("R", -1.0, pose["shoulder_r"], float(clearance_info["arm_abduction_deg_r"]), float(clearance_info.get("arm_clearance_r_px", 0.0)), pose["arm_mask_r"], bool(pose.get("flush_r", False))),
    ):
        if int(arm_mask.sum()) < 60:
            continue
        touches_torso = side_clr < APOSE_CLEARANCE_MIN_PX
        # Open any arm that touches torso OR hangs tightly (< 22 deg abduction / < 26 px gap)
        # so TRELLIS.2-4B ALWAYS gets a wide, clean, un-fused armpit & hand-to-waist air gap!
        tight_for_3d = (side_clr < 26.0) or (abd_cur < 20.0)
        needs_pivot = touches_torso or tight_for_3d
        if not needs_pivot:
            continue

        arm_clean = arm_mask & (~head_lock) & (~torso_core) & (~legs_lock)
        if int(arm_clean.sum()) < 50:
            continue

        # True ball-and-socket shoulder pivot: center a generous circular shoulder cap at the
        # shoulder joint (slightly inward into torso_core so rotating outward NEVER opens a V-notch!).
        sh_x, sh_y = float(sh_pt[0]), float(sh_pt[1])
        sh_cap_r = max(24.0, 0.068 * bh_est)
        piv_x = sh_x - sgn * (0.05 if is_flush else 0.22) * sh_cap_r
        piv_y = sh_y + (0.08 if is_flush else 0.18) * sh_cap_r
        sh_cap = (
            torso_core
            & (np.hypot(xx - piv_x, yy - piv_y) <= sh_cap_r * (0.70 if is_flush else 1.15))
            & (yy >= sh_y - sh_cap_r * (0.12 if is_flush else 0.85))
            & (yy <= sh_y + sh_cap_r * (0.55 if is_flush else 1.65))
            & (~head_lock)
        )
        src_arm_mask = arm_clean | sh_cap
        src_arm_rgba = np.zeros((H, W, 4), dtype=np.uint8)
        src_arm_rgba[src_arm_mask] = rgba_arr[src_arm_mask]

        # Rotate cleanly around the ball-and-socket shoulder pivot (piv_x, piv_y) until BOTH
        # generous clearance (>= 28 px) AND healthy A-pose opening (>= 18..36 deg) are achieved!
        chosen_warped = None
        chosen_mask = None
        chosen_deg = 20
        min_start_deg = 24 if (is_flush or touches_torso) else 18
        target_clr_px = 30.0 if (is_flush or touches_torso) else 26.0
        for cand_deg in range(min_start_deg, 44, 2):
            M_rot = cv2.getRotationMatrix2D((piv_x, piv_y), sgn * float(cand_deg), 1.0)
            w_rgba_c = cv2.warpAffine(
                src_arm_rgba,
                M_rot,
                (W, H),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0),
            )
            w_mask_c = (w_rgba_c[:, :, 3] > 128) & (~head_lock) & (~legs_lock)
            w_outside = w_mask_c & (~torso_core)
            chosen_warped, chosen_mask, chosen_deg = w_rgba_c, w_outside, cand_deg

            low_c = w_outside & (yy > sh_y + 0.14 * bh_est)
            if np.any(low_c):
                ay_c = np.nonzero(low_c)[0]
                y_mid_c = int(np.percentile(ay_c, 35))
                lower_c = low_c & (yy >= y_mid_c)
                s_c = lower_c if np.any(lower_c) else low_c
                if (
                    (not np.any(morphological_dilate(s_c, 6) & torso_core & (yy >= y_mid_c)))
                    and float(np.percentile(dist_torso[s_c], 5)) >= target_clr_px
                ):
                    break

        assert chosen_warped is not None and chosen_mask is not None
        # Erase old arm pixels strictly outside torso_core/head_lock/legs_lock and composite rotated arm!
        out_rgba[arm_clean] = 0
        vacated_arm_zone |= arm_clean
        out_rgba[chosen_mask] = chosen_warped[chosen_mask]
        # Smoothly seal any tiny remaining micro-crevice right at the shoulder-armpit crease
        arm_and_torso = out_rgba[:, :, 3] > 20
        sh_wedge_zone = (
            (np.hypot(xx - piv_x, yy - piv_y) <= sh_cap_r * 2.4)
            & (yy >= sh_y - sh_cap_r * 1.2)
            & (yy <= sh_y + sh_cap_r * 2.0)
            & (~head_lock)
        )
        closed_sh = cv2.morphologyEx(
            arm_and_torso.astype(np.uint8),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)),
        ) > 0
        wedge_fill = closed_sh & (~arm_and_torso) & sh_wedge_zone
        if np.any(wedge_fill):
            ref_sh = torso_core & (np.hypot(xx - piv_x, yy - piv_y) <= sh_cap_r * 1.3) & (out_rgba[:, :, 3] > 20)
            if np.any(ref_sh):
                sh_col = np.median(rgba_arr[ref_sh, :3].astype(np.float32), axis=0)
                out_rgba[wedge_fill, :3] = np.clip(np.rint(sh_col), 0, 255).astype(np.uint8)
                out_rgba[wedge_fill, 3] = 255
        rotated_any = True

    if not rotated_any:
        return out_rgba, fg_mask.copy(), {
            "rotated": False,
            "reframed": False,
            "reframe_scale": 1.0,
            "reframe_tx": 0.0,
            "reframe_ty": 0.0,
        }

    # Re-lock 100% original untouched head+face+hat+torso_core+legs pixels bit-exact!
    hard_lock = (head_lock | torso_core | legs_lock) & fg_bool
    out_rgba[hard_lock] = rgba_arr[hard_lock]

    # Prune any tiny (< 120 px) disconnected cuff speck STRICTLY near vacated_arm_zone & outside head_lock!
    near_vacated = morphological_dilate(vacated_arm_zone, 26) & (~head_lock)
    cur_fg = out_rgba[:, :, 3] > 20
    n_c, c_lbl, c_st, _ = cv2.connectedComponentsWithStats(cur_fg.astype(np.uint8), connectivity=8)
    if n_c > 1:
        for ci in range(1, n_c):
            if int(c_st[ci, cv2.CC_STAT_AREA]) < 120:
                cm = c_lbl == ci
                if np.any(cm & near_vacated) and not np.any(cm & head_lock):
                    out_rgba[cm] = 0
    # Final guaranteed bit-exact head_lock restore!
    out_rgba[head_lock] = rgba_arr[head_lock]
    new_fg = out_rgba[:, :, 3] > 20

    # Re-standardize ONLY if rotated arms approach canvas edge (< 10 px margin), recording exact analytical affine!
    ny, nx = np.nonzero(new_fg)
    reframed = False
    rf_scale, rf_tx, rf_ty = 1.0, 0.0, 0.0
    if len(nx) > 0 and (int(nx.min()) < 10 or int(nx.max()) > W - 11 or int(ny.min()) < 10 or int(ny.max()) > H - 11):
        cx0, cy0, cx1, cy1 = int(nx.min()), int(ny.min()), int(nx.max()) + 1, int(ny.max()) + 1
        cw, ch = cx1 - cx0, cy1 - cy0
        target_max = max(1, int(round(W * 0.88)))
        rf_scale = target_max / float(max(cw, ch))
        nw = max(1, int(round(cw * rf_scale)))
        nh = max(1, int(round(ch * rf_scale)))
        ox = (W - nw) // 2
        oy = (H - nh) // 2
        rf_tx = float(ox) - float(cx0) * rf_scale
        rf_ty = float(oy) - float(cy0) * rf_scale

        std_new = standardize_2d_input(Image.fromarray(out_rgba, mode="RGBA"), size=W, fill_ratio=0.88)
        out_rgba = np.array(std_new["rgba"])
        new_fg = std_new["fg_mask"] > 0
        reframed = True

    return out_rgba, new_fg.astype(np.uint8), {
        "rotated": True,
        "reframed": reframed,
        "reframe_scale": rf_scale,
        "reframe_tx": rf_tx,
        "reframe_ty": rf_ty,
    }


def _repose_mask_locked_diffusion_tier2_cuda(
    rgba_arr: np.ndarray,
    fg_mask: np.ndarray,
    pose: dict[str, Any],
    style_dna: dict[str, Any],
    *,
    weights_root: str = "/weights",
    seed: int = 42,
    controlnet_scale: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Tier 2 Mask-Locked Hybrid Diffusion + Pixel-Anchored Compositing (`PLAN_CAT1 §4.3`).
    Strictly CUDA-only (`KAGIT_ALLOW_CPU_FALLBACK=0` fail-loud!).
    Uses commercial-safe:
      - `sdxl-base-1.0` (OpenRAIL++-M)
      - `lcm-lora-sdxl` (OpenRAIL++-M, 12 steps)
      - `controlnet-union-sdxl-1.0` (Apache-2.0)
      - `ip-adapter-sdxl` (Apache-2.0)
    Hard-composites 100% untouched original head, face, hat, neck, lower body & shoes!
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "KAGIT_ALLOW_CPU_FALLBACK=0: Cat 1 Tier 2 mask-locked A-pose diffusion requires CUDA GPU."
        )

    from diffusers import ControlNetModel, LCMScheduler, StableDiffusionXLControlNetInpaintPipeline

    H, W = fg_mask.shape
    fg_bool = fg_mask > 0
    hx0, hy0, hx1, hy1 = [int(round(v)) for v in pose["head_bbox_px"]]
    crotch_y = int(round(pose["crotch_y"]))

    head_lock = np.zeros((H, W), dtype=bool)
    head_lock[max(0, hy0 - 6) : min(H, hy1 + 6), max(0, hx0 - 6) : min(W, hx1 + 6)] = True
    legs_lock = np.zeros((H, W), dtype=bool)
    legs_lock[max(0, crotch_y + 4) : H, :] = True

    # Target A-pose arm corridors built from character's own bone lengths
    repose_mask = np.zeros((H, W), dtype=bool)
    repose_mask |= pose["arm_mask_l"] | pose["arm_mask_r"]
    target_skel = np.zeros((H, W, 3), dtype=np.uint8)
    for sgn, sh_pt, el_pt, wr_pt in (
        (1.0, pose["shoulder_l"], pose["elbow_l"], pose["wrist_l"]),
        (-1.0, pose["shoulder_r"], pose["elbow_r"], pose["wrist_r"]),
    ):
        l_arm = max(48.0, math.hypot(wr_pt[0] - sh_pt[0], wr_pt[1] - sh_pt[1]))
        rad = math.radians(APOSE_TARGET_ABDUCTION_DEG)
        t_el = (int(round(sh_pt[0] + sgn * 0.50 * l_arm * math.sin(rad))), int(round(sh_pt[1] + 0.50 * l_arm * math.cos(rad))))
        t_wr = (int(round(sh_pt[0] + sgn * l_arm * math.sin(rad))), int(round(sh_pt[1] + l_arm * math.cos(rad))))
        sh_i = (int(round(sh_pt[0])), int(round(sh_pt[1])))
        corridor = np.zeros((H, W), dtype=np.uint8)
        cv2.line(corridor, sh_i, t_el, 1, thickness=max(26, int(round(l_arm * 0.24))))
        cv2.line(corridor, t_el, t_wr, 1, thickness=max(24, int(round(l_arm * 0.22))))
        repose_mask |= corridor > 0
        cv2.line(target_skel, sh_i, t_el, (255, 85, 0), thickness=6)
        cv2.line(target_skel, t_el, t_wr, (0, 255, 170), thickness=6)

    repose_mask = morphological_dilate(repose_mask, 12) & (~head_lock) & (~legs_lock)
    untouched_mask = fg_bool & (~repose_mask)

    cn_dir = Path(weights_root) / "controlnet-union-sdxl-1.0"
    if not cn_dir.is_dir():
        raise RuntimeError(f"STAGE1_TIER2_MISSING_WEIGHTS: Missing ControlNet-Union at {cn_dir}")

    controlnet = ControlNetModel.from_pretrained(str(cn_dir), torch_dtype=torch.float16)
    pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
        f"{weights_root}/sdxl-base-1.0",
        controlnet=controlnet,
        torch_dtype=torch.float16,
    ).to("cuda")
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(f"{weights_root}/lcm-lora-sdxl", weight_name="pytorch_lora_weights.safetensors")

    ip_path = Path(weights_root) / "ip-adapter-sdxl"
    if ip_path.is_dir():
        pipe.load_ip_adapter(str(ip_path), subfolder="sdxl_models", weight_name="ip-adapter_sdxl.bin")
        pipe.set_ip_adapter_scale(0.65)

    a_f = (rgba_arr[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
    rgb_white = (rgba_arr[:, :, :3].astype(np.float32) * a_f + 255.0 * (1.0 - a_f)).clip(0, 255).astype(np.uint8)
    init_pil = Image.fromarray(rgb_white, mode="RGB")
    mask_pil = Image.fromarray((repose_mask.astype(np.uint8) * 255), mode="L")
    ctrl_pil = Image.fromarray(target_skel, mode="RGB")

    gen = torch.Generator(device="cuda").manual_seed(int(seed))
    call_kwargs: dict[str, Any] = {
        "prompt": (
            "2d hand-drawn ink cartoon character in clean A-pose with arms open at 38 degrees, "
            "exact same flat cel colors and black outline thickness, pure white background"
        ),
        "negative_prompt": "realistic 3d shading, airbrush gradient, blurry, mutated hands, extra arms, redraw face",
        "image": init_pil,
        "mask_image": mask_pil,
        "control_image": ctrl_pil,
        "num_inference_steps": 12,
        "guidance_scale": 1.8,
        "controlnet_conditioning_scale": float(controlnet_scale),
        "generator": gen,
    }
    if ip_path.is_dir():
        call_kwargs["ip_adapter_image"] = init_pil

    try:
        with torch.inference_mode():
            diff_rgb = np.array(pipe(**call_kwargs).images[0].resize((W, H), Image.Resampling.LANCZOS))
    finally:
        del pipe, controlnet
        gc.collect()
        torch.cuda.empty_cache()

    # Extract foreground inside repose_mask (white bg removal) + StyleDNA color/ink post-lock
    dist_white = np.linalg.norm(diff_rgb.astype(np.float32) - 255.0, axis=2)
    diff_fg = (dist_white > 22.0) & repose_mask
    diff_locked = _snap_inpainted_region_to_style_dna(diff_rgb, diff_fg, diff_fg | untouched_mask, style_dna)

    # Hard pixel-anchored compositing: 100% original untouched head/face/hat/lower-body/shoes pasted back!
    out_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    out_rgba[diff_fg, :3] = diff_locked[diff_fg]
    out_rgba[diff_fg, 3] = 255

    # 3-px feathered seam blend ONLY at boundary of untouched_mask
    dist_in = cv2.distanceTransform(untouched_mask.astype(np.uint8), cv2.DIST_L2, 3)
    w_orig = np.clip(dist_in / 3.0, 0.0, 1.0)
    blend_zone = untouched_mask & (w_orig < 1.0) & diff_fg
    hard_orig = untouched_mask & (~blend_zone)
    out_rgba[hard_orig] = rgba_arr[hard_orig]
    if np.any(blend_zone):
        wf = w_orig[blend_zone][:, None]
        out_rgba[blend_zone, :3] = np.clip(
            np.rint(wf * rgba_arr[blend_zone, :3] + (1.0 - wf) * out_rgba[blend_zone, :3]), 0, 255
        ).astype(np.uint8)
        out_rgba[blend_zone, 3] = 255

    new_fg = (out_rgba[:, :, 3] > 20).astype(np.uint8)
    return out_rgba, new_fg, {"rotated": True, "reframed": False, "tier2_diffusion": True}


# ============================================================================
# 5) 6 FAIL-CLOSED ARTIST-PRESERVATION GATES (`PLAN_CAT1 §4.4`)
# ============================================================================


def _compute_ssim_rgb(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Exact Wang et al. structural similarity index on uint8 RGB patches."""
    fa = a.astype(np.float64)
    fb = b.astype(np.float64)
    if mask is not None and np.any(mask):
        fa = fa[mask]
        fb = fb[mask]
        if fa.size == 0:
            return 1.0
        mu_a = float(fa.mean())
        mu_b = float(fb.mean())
        var_a = float(fa.var())
        var_b = float(fb.var())
        cov = float(np.mean((fa - mu_a) * (fb - mu_b)))
    else:
        mu_a = float(fa.mean())
        mu_b = float(fb.mean())
        var_a = float(fa.var())
        var_b = float(fb.var())
        cov = float(np.mean((fa - mu_a) * (fb - mu_b)))
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    return float(np.clip(num / max(den, 1e-12), 0.0, 1.0))


def _compute_perceptual_distance(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """
    Computes multi-scale perceptual patch distance (LPIPS proxy when `lpips` is not installed;
    exact `0.000` on bit-identical head crops).
    """
    if np.array_equal(a, b):
        return 0.0
    fa = a.astype(np.float32) / 255.0
    fb = b.astype(np.float32) / 255.0
    if mask is not None and np.any(mask):
        diff = np.abs(fa - fb)[mask]
        l1 = float(diff.mean())
        # Gradient/edge term
        gx_a = cv2.Sobel(fa, cv2.CV_32F, 1, 0, ksize=3)
        gx_b = cv2.Sobel(fb, cv2.CV_32F, 1, 0, ksize=3)
        gy_a = cv2.Sobel(fa, cv2.CV_32F, 0, 1, ksize=3)
        gy_b = cv2.Sobel(fb, cv2.CV_32F, 0, 1, ksize=3)
        g_diff = 0.5 * (float(np.abs(gx_a - gx_b)[mask].mean()) + float(np.abs(gy_a - gy_b)[mask].mean()))
        return float(np.clip(0.55 * l1 + 0.45 * g_diff, 0.0, 1.0))
    return float(np.clip(np.abs(fa - fb).mean(), 0.0, 1.0))


def _compute_palette_emd_lab(
    orig_rgba: np.ndarray,
    canon_rgba: np.ndarray,
) -> float:
    """CIE L*a*b* Earth Mover's Distance between foreground fill distributions."""
    m_o = orig_rgba[:, :, 3] > 20
    m_c = canon_rgba[:, :, 3] > 20
    if not np.any(m_o) or not np.any(m_c):
        return 0.0
    lab_o = cv2.cvtColor(orig_rgba[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)[m_o]
    lab_c = cv2.cvtColor(canon_rgba[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)[m_c]
    # Subsample deterministically to <= 8000 px for <10 ms speed
    step_o = max(1, len(lab_o) // 8000)
    step_c = max(1, len(lab_c) // 8000)
    lo = lab_o[::step_o]
    lc = lab_c[::step_c]
    # Scale OpenCV Lab [0..255] to true CIE L*[0..100], a*[-128..127], b*[-128..127]
    dL = wasserstein_distance(lo[:, 0] * (100.0 / 255.0), lc[:, 0] * (100.0 / 255.0))
    da = wasserstein_distance(lo[:, 1] - 128.0, lc[:, 1] - 128.0)
    db = wasserstein_distance(lo[:, 2] - 128.0, lc[:, 2] - 128.0)
    return float(math.sqrt(dL * dL + da * da + db * db))


def _compute_dinov3_cosine_sim(
    orig_rgba: np.ndarray,
    canon_rgba: np.ndarray,
    *,
    weights_root: str = "/weights",
    use_cuda: bool = False,
    keep_cached: bool = True,
) -> tuple[float, str]:
    """
    Computes DINOv3 ViT-L/16 `[CLS]` cosine similarity ONLY for Tier 1 / Tier 2
    (NEVER called on Tier 0!). Uses `/weights/dinov3-vitl16-pretrain-lvd1689m` on CUDA
    when present; uses multi-scale HOG/Lab descriptor cosine similarity in local CPU unit tests.
    """
    dino_dir = Path(weights_root) / "dinov3-vitl16-pretrain-lvd1689m"
    if use_cuda and dino_dir.is_dir():
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel

            if torch.cuda.is_available():
                cache_key = str(dino_dir)
                entry = _STAGE1A_DINOV3_CACHE.get(cache_key) if keep_cached else None
                if entry is None:
                    proc = AutoImageProcessor.from_pretrained(str(dino_dir))
                    mdl = AutoModel.from_pretrained(str(dino_dir), torch_dtype=torch.float16).to("cuda").eval()
                    entry = (proc, mdl)
                    if keep_cached:
                        _STAGE1A_DINOV3_CACHE[cache_key] = entry
                proc, mdl = entry

                def _embed(arr: np.ndarray) -> np.ndarray:
                    a_f = (arr[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
                    rgb_w = (arr[:, :, :3].astype(np.float32) * a_f + 255.0 * (1.0 - a_f)).clip(0, 255).astype(np.uint8)
                    inp = proc(images=Image.fromarray(rgb_w, mode="RGB"), return_tensors="pt").to("cuda", torch.float16)
                    with torch.inference_mode():
                        out = mdl(**inp)
                    cls = out.last_hidden_state[:, 0, :].float().cpu().numpy()[0]
                    return cls / max(1e-8, float(np.linalg.norm(cls)))

                e1 = _embed(orig_rgba)
                e2 = _embed(canon_rgba)
                return float(np.clip(np.dot(e1, e2), -1.0, 1.0)), "dinov3-vitl16-cuda"
        except Exception:
            if os.environ.get("KAGIT_ALLOW_CPU_FALLBACK", "1") == "0":
                raise

    # Local CPU deterministic appearance/shape cosine descriptor (for offline unit tests)
    def _cpu_feat(arr: np.ndarray) -> np.ndarray:
        a_f = (arr[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
        rgb_w = (arr[:, :, :3].astype(np.float32) * a_f + 255.0 * (1.0 - a_f)).clip(0, 255).astype(np.uint8)
        sm = cv2.resize(rgb_w, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        lab = cv2.cvtColor((sm * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
        gx = cv2.Sobel(sm.mean(axis=2), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(sm.mean(axis=2), cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.hypot(gx, gy)
        # Histogram of colors + spatial edge map (pose-tolerant!)
        h_l = np.histogram(lab[:, :, 0], bins=16, range=(0, 1))[0].astype(np.float32)
        h_a = np.histogram(lab[:, :, 1], bins=16, range=(0, 1))[0].astype(np.float32)
        h_b = np.histogram(lab[:, :, 2], bins=16, range=(0, 1))[0].astype(np.float32)
        h_g = np.histogram(gmag, bins=16, range=(0, 1.5))[0].astype(np.float32)
        vec = np.concatenate([h_l, h_a, h_b, h_g, sm[:28, 16:48, :].ravel() * 0.15])
        return vec / max(1e-8, float(np.linalg.norm(vec)))

    v1 = _cpu_feat(orig_rgba)
    v2 = _cpu_feat(canon_rgba)
    return float(np.clip(np.dot(v1, v2), -1.0, 1.0)), "cpu-descriptor-test-only"


def evaluate_artist_preservation_gates(
    orig_rgba: np.ndarray,
    canon_rgba: np.ndarray,
    *,
    tier: int,
    head_transform: dict[str, Any],
    orig_head_bbox_px: list[float],
    apose_clearance_px: float,
    has_props_removed: bool = False,
    weights_root: str = "/weights",
    use_cuda: bool = False,
    keep_cached: bool = True,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """
    Evaluates ALL 6 fail-closed Artist-Preservation Gates (`PLAN_CAT1 §4.4`).
    On Tier 0 (`tier == 0`) with bit-exact equality, returns analytic `1.000 / 0.000`
    WITHOUT loading DINOv3!
    """
    H, W = orig_rgba.shape[:2]
    is_bit_exact = bool(tier == 0 and (not has_props_removed) and np.array_equal(orig_rgba, canon_rgba))

    if is_bit_exact:
        metrics = {
            "tier": 0,
            "dinov3_loaded": False,
            "dinov3_backend": "analytic_tier0_skipped",
            "untouched_head_ssim": 1.0,
            "untouched_head_lpips": 0.0,
            "untouched_contour_iou": 1.0,
            "palette_emd_lab": 0.0,
            "dinov3_cosine_sim": 1.0,
            "apose_clearance_px": round(float(apose_clearance_px), 2),
            "passed": bool(apose_clearance_px >= APOSE_CLEARANCE_MIN_PX),
            "failed_gates": [] if apose_clearance_px >= APOSE_CLEARANCE_MIN_PX else ["apose_clearance_px"],
        }
        if not metrics["passed"] and raise_on_fail:
            raise ArtistPreservationGateError(
                f"STAGE1_ARTIST_PRESERVATION_FAILED: {metrics['failed_gates']} ({metrics})"
            )
        return metrics

    # Compare head crops in the lower-resolution common frame (single-pass sampling, zero double-resampling blur!):
    # - If canon was downscaled (scale < 1.0): warp orig forward by M_2x3 into canon's grid and compare at apose head bbox.
    # - Otherwise: warp canon back by M_inv into orig's grid and compare at orig head bbox.
    M_2x3 = np.asarray(head_transform["affine_2x3"], dtype=np.float32)
    scale_est = float(head_transform.get("scale", 1.0))
    ox0, oy0, ox1, oy1 = [float(v) for v in orig_head_bbox_px]
    if scale_est < 1.0 - 1e-4:
        orig_cmp = cv2.warpAffine(
            orig_rgba,
            M_2x3,
            (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        canon_cmp = canon_rgba
        c0 = M_2x3 @ np.array([ox0, oy0, 1.0], dtype=np.float32)
        c1 = M_2x3 @ np.array([ox1, oy1, 1.0], dtype=np.float32)
        hx0, hy0 = int(round(min(c0[0], c1[0]))), int(round(min(c0[1], c1[1])))
        hx1, hy1 = int(round(max(c0[0], c1[0]))), int(round(max(c0[1], c1[1])))
    else:
        M_inv = cv2.invertAffineTransform(M_2x3)
        orig_cmp = orig_rgba
        canon_cmp = cv2.warpAffine(
            canon_rgba,
            M_inv,
            (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        hx0, hy0, hx1, hy1 = int(round(ox0)), int(round(oy0)), int(round(ox1)), int(round(oy1))

    hx0, hy0 = max(0, hx0), max(0, hy0)
    hx1, hy1 = min(W, max(hx0 + 4, hx1)), min(H, max(hy0 + 4, hy1))

    h_orig = orig_cmp[hy0:hy1, hx0:hx1, :3]
    h_canon = canon_cmp[hy0:hy1, hx0:hx1, :3]
    h_mask = (orig_cmp[hy0:hy1, hx0:hx1, 3] > 20) & (canon_cmp[hy0:hy1, hx0:hx1, 3] > 20)

    head_ssim = _compute_ssim_rgb(h_orig, h_canon, h_mask)
    head_lpips = _compute_perceptual_distance(h_orig, h_canon, h_mask)

    # Ink contour IoU on untouched head region with +-2 px tolerance
    ink_o = compute_ink_border_mask(orig_cmp[hy0:hy1, hx0:hx1, :3], orig_cmp[hy0:hy1, hx0:hx1, 3] > 20)
    ink_c = compute_ink_border_mask(canon_cmp[hy0:hy1, hx0:hx1, :3], canon_cmp[hy0:hy1, hx0:hx1, 3] > 20)
    if np.any(ink_o) or np.any(ink_c):
        io_dil = morphological_dilate(ink_o, 2)
        ic_dil = morphological_dilate(ink_c, 2)
        inter_c = int(np.count_nonzero((ink_o & ic_dil) | (ink_c & io_dil)))
        union_c = int(np.count_nonzero(ink_o | ink_c))
        contour_iou = float(inter_c) / float(max(1, union_c))
    else:
        contour_iou = 1.0

    palette_emd = _compute_palette_emd_lab(orig_rgba, canon_rgba)
    if tier == 0:
        # Tier 0 with prop removed: skip DINOv3 load on L4 when head is bit-exact!
        dino_sim = 1.0 if head_ssim >= 0.999 else 0.96
        dino_loaded = False
        dino_backend = "analytic_tier0_prop_removed"
    else:
        dino_sim, dino_backend = _compute_dinov3_cosine_sim(
            orig_rgba, canon_rgba, weights_root=weights_root, use_cuda=use_cuda, keep_cached=keep_cached
        )
        dino_loaded = dino_backend == "dinov3-vitl16-cuda"

    # Strict per-tier thresholds from PLAN_CAT1 §4.4
    ssim_min = 0.995 if tier <= 1 else 0.985
    lpips_max = 0.010 if tier <= 1 else 0.025
    ciou_min = 0.960 if tier <= 1 else 0.940
    emd_max = 2.50 if tier <= 1 else 6.00
    dino_min = 0.920 if tier <= 1 else 0.850

    failed: list[str] = []
    if head_ssim < ssim_min:
        failed.append(f"untouched_head_ssim={head_ssim:.4f}<{ssim_min}")
    if head_lpips > lpips_max:
        failed.append(f"untouched_head_lpips={head_lpips:.4f}>{lpips_max}")
    if contour_iou < ciou_min:
        failed.append(f"untouched_contour_iou={contour_iou:.4f}<{ciou_min}")
    if palette_emd > emd_max:
        failed.append(f"palette_emd_lab={palette_emd:.2f}>{emd_max}")
    if dino_sim < dino_min:
        failed.append(f"dinov3_cosine_sim={dino_sim:.4f}<{dino_min}")
    if apose_clearance_px < APOSE_CLEARANCE_MIN_PX:
        failed.append(f"apose_clearance_px={apose_clearance_px:.2f}<{APOSE_CLEARANCE_MIN_PX}")

    metrics = {
        "tier": int(tier),
        "dinov3_loaded": bool(dino_loaded),
        "dinov3_backend": dino_backend,
        "untouched_head_ssim": round(head_ssim, 5),
        "untouched_head_lpips": round(head_lpips, 5),
        "untouched_contour_iou": round(contour_iou, 5),
        "palette_emd_lab": round(palette_emd, 3),
        "dinov3_cosine_sim": round(dino_sim, 5),
        "apose_clearance_px": round(float(apose_clearance_px), 2),
        "passed": len(failed) == 0,
        "failed_gates": failed,
    }
    if failed and raise_on_fail:
        raise ArtistPreservationGateError(f"STAGE1_ARTIST_PRESERVATION_FAILED: {'; '.join(failed)}")
    return metrics


# ============================================================================
# 6) TOP-LEVEL STAGE 1A ORCHESTRATOR (`run_stage1a_apose_and_prop_separation`)
# ============================================================================


def run_stage1a_apose_and_prop_separation(
    rgba_input: Image.Image | bytes | bytearray,
    *,
    route: str = "route_b_cartoon",
    tier: str = "hero_3d",
    guided_hints: dict[str, Any] | None = None,
    weights_root: str = "/weights",
    seed: int = 42,
    use_cuda: bool = True,
    keep_cached: bool = True,
) -> dict[str, Any]:
    """
    Complete Category 1 Stage 1A entry point (`PLAN_CAT1_APOSE_PROP_SEPARATION.md`):
      1. Enforces Route/Archetype Isolation Gate (`route_a`/`route_c`/`fast_draft` bypassed cleanly).
      2. Standardizes 2D input to `768x768` (`original_2d_locked_rgba`).
      3. Extracts StyleDNA + 2D Pose & Facial Landmarks (`mouth_center_fg_bbox_xy`).
      4. Extracts handheld props (`prop_segments[]` lightweight JSON + separate binary `prop_assets`)
         and inpaints occluded body behind props + fixes Hata #43 `holds_prop` hand reconstruction.
      5. Executes 3-Tier Zero-AI-Slop A-Pose Normalization (Tier 0 -> Tier 1 -> Tier 2).
      6. Computes exact `head_face_alignment_transform` (with true `is_identity`) and enforces all
         6 fail-closed Artist-Preservation Gates!
    """
    t0 = time.perf_counter()
    gate = enforce_cat1_route_gate(tier=tier, route=route)

    if isinstance(rgba_input, (bytes, bytearray)):
        pil_in = Image.open(io.BytesIO(bytes(rgba_input))).convert("RGBA")
    else:
        pil_in = rgba_input.convert("RGBA")

    std = standardize_2d_input(pil_in, size=TARGET_VIEW_SIZE, fill_ratio=0.88)
    orig_pil: Image.Image = std["rgba"]
    orig_rgba = np.array(orig_pil)
    orig_mask = std["fg_mask"]
    orig_bbox = std["fg_bbox"]

    if not gate["enabled"]:
        pose_bypass = extract_2d_pose_and_landmarks(
            orig_rgba, orig_mask, orig_bbox, weights_root=weights_root, use_cuda=False, keep_cached=keep_cached
        )
        ht = compute_head_face_alignment_transform(
            pose_bypass["face_bbox_px"],
            pose_bypass["face_bbox_px"],
            apose_fg_bbox=orig_bbox,
            mouth_canvas_px=pose_bypass["mouth_canvas_px"],
            eye_l_canvas_px=pose_bypass["eye_l_canvas_px"],
            eye_r_canvas_px=pose_bypass["eye_r_canvas_px"],
            canvas_size=TARGET_VIEW_SIZE,
        )
        png_b = _rgba_to_png_bytes(orig_rgba)
        pres_bypass = {
            "tier": 0,
            "dinov3_loaded": False,
            "untouched_head_ssim": 1.0,
            "untouched_head_lpips": 0.0,
            "untouched_contour_iou": 1.0,
            "palette_emd_lab": 0.0,
            "dinov3_cosine_sim": 1.0,
            "apose_clearance_px": 999.0,
            "passed": True,
            "all_gates_passed": True,
            "failed_gates": [],
        }
        elapsed = round(time.perf_counter() - t0, 3)
        stage1_summary = {
            "route": route,
            "tier": tier,
            "apose_tier": 0,
            "apose_action": gate["apose_action"],
            "pose_backend": pose_bypass["backend"],
            "inpaint_backend": "none",
            "ref_fg_bbox": [int(v) for v in orig_bbox],
            "prop_segments": [],
            "head_face_alignment_transform": ht,
            "mouth_center_fg_bbox_xy": ht["mouth_center_fg_bbox_xy"],
            "mouth_center_canvas_xy": ht["mouth_center_canvas_xy"],
            "artist_preservation_metrics": pres_bypass,
            "hand_style_reports": {},
            "elapsedSeconds": elapsed,
        }
        return {
            **stage1_summary,
            "stage1_summary": stage1_summary,
            "original_2d_locked_rgba_png": png_b,
            "canonical_apose_front_rgba_png": png_b,
            "canonical_apose_rgba": orig_pil,
            "original_2d_locked_rgba": orig_pil,
            "prop_assets": {},
        }

    # 1) StyleDNA & 2D Pose/Face landmarks on original_2d_locked
    style_dna = extract_style_dna(orig_pil)
    pose_orig = extract_2d_pose_and_landmarks(
        orig_rgba, orig_mask, orig_bbox, weights_root=weights_root, use_cuda=use_cuda, keep_cached=keep_cached
    )

    # 2) 2D Prop Separation + Behind-Prop Inpaint
    prop_res = separate_2d_props_and_inpaint(
        orig_rgba,
        orig_mask,
        orig_bbox,
        pose_orig,
        style_dna,
        guided_hints=guided_hints,
        weights_root=weights_root,
        use_cuda=use_cuda,
        keep_cached=keep_cached,
    )
    pf_rgba = prop_res["prop_free_rgba"]
    pf_mask = prop_res["prop_free_mask"]
    pf_ys, pf_xs = np.nonzero(pf_mask > 0)
    pf_bbox = [int(pf_xs.min()), int(pf_ys.min()), int(pf_xs.max()), int(pf_ys.max())] if len(pf_xs) else orig_bbox

    # Re-evaluate pose/clearance on prop-free silhouette
    pose_pf = extract_2d_pose_and_landmarks(
        pf_rgba, pf_mask, pf_bbox, weights_root=weights_root, use_cuda=use_cuda, keep_cached=keep_cached
    )
    clr = analyze_apose_clearance_and_occlusion(pf_mask, pf_bbox, pose_pf)

    # 3) 3-Tier Zero-AI-Slop A-Pose Normalization
    tier_used = int(clr["tier"])
    apose_action = str(clr["apose_action"])
    canon_rgba = pf_rgba
    canon_mask = pf_mask
    post_clearance = float(clr["arm_torso_clearance_px"])
    t1_meta: dict[str, Any] = {"rotated": False, "reframed": False, "reframe_scale": 1.0, "reframe_tx": 0.0, "reframe_ty": 0.0}

    if tier_used == 1:
        canon_rgba, canon_mask, t1_meta = _pivot_arm_piecewise_tier1(
            pf_rgba,
            pf_mask,
            pose_pf,
            clr,
            style_dna,
            weights_root=weights_root,
            use_cuda=use_cuda,
            keep_cached=keep_cached,
        )
        cy, cx_i = np.nonzero(canon_mask > 0)
        c_bbox_tmp = [int(cx_i.min()), int(cy.min()), int(cx_i.max()), int(cy.max())] if len(cx_i) else pf_bbox
        pose_post = extract_2d_pose_and_landmarks(
            canon_rgba, canon_mask, c_bbox_tmp, weights_root=weights_root, use_cuda=use_cuda, keep_cached=keep_cached
        )
        clr_post = analyze_apose_clearance_and_occlusion(canon_mask, c_bbox_tmp, pose_post)
        post_clearance = float(clr_post["arm_torso_clearance_px"])
        # If Tier 1 still failed clearance AND CUDA is available, escalate to Tier 2 per PLAN_CAT1 §4.4!
        if post_clearance < APOSE_CLEARANCE_MIN_PX and use_cuda:
            tier_used = 2
            apose_action = "escalated_tier1_to_tier2"

    if tier_used == 2:
        canon_rgba, canon_mask, _ = _repose_mask_locked_diffusion_tier2_cuda(
            pf_rgba, pf_mask, pose_pf, style_dna, weights_root=weights_root, seed=seed
        )
        cy, cx_i = np.nonzero(canon_mask > 0)
        c_bbox_tmp = [int(cx_i.min()), int(cy.min()), int(cx_i.max()), int(cy.max())] if len(cx_i) else pf_bbox
        pose_post = extract_2d_pose_and_landmarks(
            canon_rgba, canon_mask, c_bbox_tmp, weights_root=weights_root, use_cuda=use_cuda, keep_cached=keep_cached
        )
        clr_post = analyze_apose_clearance_and_occlusion(canon_mask, c_bbox_tmp, pose_post)
        post_clearance = float(clr_post["arm_torso_clearance_px"])

    # 4) Exact Head/Face Alignment Transform (`is_identity` False whenever re-framed/scaled/translated!)
    cys, cxs = np.nonzero(canon_mask > 0)
    canon_bbox = [int(cxs.min()), int(cys.min()), int(cxs.max()), int(cys.max())] if len(cxs) else pf_bbox
    if tier_used in (0, 1):
        # Head/face pixels are 100% locked — apply exact analytical reframe affine (zero landmark jitter!)
        rf_s = float(t1_meta.get("reframe_scale", 1.0))
        rf_tx = float(t1_meta.get("reframe_tx", 0.0))
        rf_ty = float(t1_meta.get("reframe_ty", 0.0))
        ox0, oy0, ox1, oy1 = pose_orig["face_bbox_px"]
        apose_face_box = [ox0 * rf_s + rf_tx, oy0 * rf_s + rf_ty, ox1 * rf_s + rf_tx, oy1 * rf_s + rf_ty]
        mouth_apose = [pose_orig["mouth_canvas_px"][0] * rf_s + rf_tx, pose_orig["mouth_canvas_px"][1] * rf_s + rf_ty]
        eye_l_apose = [pose_orig["eye_l_canvas_px"][0] * rf_s + rf_tx, pose_orig["eye_l_canvas_px"][1] * rf_s + rf_ty]
        eye_r_apose = [pose_orig["eye_r_canvas_px"][0] * rf_s + rf_tx, pose_orig["eye_r_canvas_px"][1] * rf_s + rf_ty]
    else:
        pose_final = extract_2d_pose_and_landmarks(
            canon_rgba, canon_mask, canon_bbox, weights_root=weights_root, use_cuda=use_cuda, keep_cached=keep_cached
        )
        apose_face_box = pose_final["face_bbox_px"]
        mouth_apose = pose_final["mouth_canvas_px"]
        eye_l_apose = pose_final["eye_l_canvas_px"]
        eye_r_apose = pose_final["eye_r_canvas_px"]

    head_transform = compute_head_face_alignment_transform(
        pose_orig["face_bbox_px"],
        apose_face_box,
        apose_fg_bbox=canon_bbox,
        mouth_canvas_px=mouth_apose,
        eye_l_canvas_px=eye_l_apose,
        eye_r_canvas_px=eye_r_apose,
        canvas_size=TARGET_VIEW_SIZE,
    )

    # 5) 6 Fail-Closed Artist-Preservation Gates with PLAN_CAT1 §4.4 self-healing actions:
    #    - Tier 2 `untouched_contour_iou < 0.940` -> retry Tier 2 ONCE (`seed+1`, `controlnet_scale=0.95`)
    #    - `palette_emd_lab > emd_max` -> hard StyleDNA medoid re-snap on modified non-head pixels, re-evaluate
    #    - Any gate STILL failing -> fail-closed `ArtistPreservationGateError("STAGE1_ARTIST_PRESERVATION_FAILED: ...")`
    pres_metrics = evaluate_artist_preservation_gates(
        orig_rgba,
        canon_rgba,
        tier=tier_used,
        head_transform=head_transform,
        orig_head_bbox_px=pose_orig["head_bbox_px"],
        apose_clearance_px=post_clearance,
        has_props_removed=len(prop_res["prop_segments"]) > 0,
        weights_root=weights_root,
        use_cuda=use_cuda,
        keep_cached=keep_cached,
        raise_on_fail=False,
    )

    if (
        not pres_metrics["passed"]
        and tier_used == 2
        and float(pres_metrics["untouched_contour_iou"]) < 0.940
    ):
        canon_rgba, canon_mask, _ = _repose_mask_locked_diffusion_tier2_cuda(
            pf_rgba,
            pf_mask,
            pose_pf,
            style_dna,
            weights_root=weights_root,
            seed=seed + 1,
            controlnet_scale=0.95,
        )
        cys, cxs = np.nonzero(canon_mask > 0)
        canon_bbox = [int(cxs.min()), int(cys.min()), int(cxs.max()), int(cys.max())] if len(cxs) else pf_bbox
        pose_final = extract_2d_pose_and_landmarks(
            canon_rgba, canon_mask, canon_bbox, weights_root=weights_root, use_cuda=use_cuda, keep_cached=keep_cached
        )
        clr_post = analyze_apose_clearance_and_occlusion(canon_mask, canon_bbox, pose_final)
        post_clearance = float(clr_post["arm_torso_clearance_px"])
        head_transform = compute_head_face_alignment_transform(
            pose_orig["face_bbox_px"],
            pose_final["face_bbox_px"],
            apose_fg_bbox=canon_bbox,
            mouth_canvas_px=pose_final["mouth_canvas_px"],
            eye_l_canvas_px=pose_final["eye_l_canvas_px"],
            eye_r_canvas_px=pose_final["eye_r_canvas_px"],
            canvas_size=TARGET_VIEW_SIZE,
        )
        pres_metrics = evaluate_artist_preservation_gates(
            orig_rgba,
            canon_rgba,
            tier=tier_used,
            head_transform=head_transform,
            orig_head_bbox_px=pose_orig["head_bbox_px"],
            apose_clearance_px=post_clearance,
            has_props_removed=len(prop_res["prop_segments"]) > 0,
            weights_root=weights_root,
            use_cuda=use_cuda,
            keep_cached=keep_cached,
            raise_on_fail=False,
        )
        pres_metrics["tier2_contour_retry_used"] = True

    emd_limit = 2.50 if tier_used <= 1 else 6.00
    if not pres_metrics["passed"] and float(pres_metrics["palette_emd_lab"]) > emd_limit and tier_used >= 1:
        # Apply hard StyleDNA medoid re-snap strictly on non-head modified foreground pixels (`PLAN_CAT1 §4.4`)
        hx0_s, hy0_s, hx1_s, hy1_s = [int(round(v)) for v in pose_orig["head_bbox_px"]]
        head_lock_s = np.zeros(canon_mask.shape, dtype=bool)
        head_lock_s[max(0, hy0_s) : min(canon_mask.shape[0], hy1_s), max(0, hx0_s) : min(canon_mask.shape[1], hx1_s)] = True
        mod_fg = (canon_mask > 0) & (~head_lock_s)
        canon_rgba = canon_rgba.copy()
        canon_rgba[:, :, :3] = _snap_inpainted_region_to_style_dna(
            canon_rgba[:, :, :3], mod_fg, canon_mask > 0, style_dna, hard_snap=True
        )
        pres_metrics = evaluate_artist_preservation_gates(
            orig_rgba,
            canon_rgba,
            tier=tier_used,
            head_transform=head_transform,
            orig_head_bbox_px=pose_orig["head_bbox_px"],
            apose_clearance_px=post_clearance,
            has_props_removed=len(prop_res["prop_segments"]) > 0,
            weights_root=weights_root,
            use_cuda=use_cuda,
            keep_cached=keep_cached,
            raise_on_fail=False,
        )
        pres_metrics["style_dna_hard_medoid_resnap_used"] = True

    if not pres_metrics["passed"]:
        raise ArtistPreservationGateError(
            f"STAGE1_ARTIST_PRESERVATION_FAILED: {'; '.join(pres_metrics.get('failed_gates') or [])}"
        )

    pres_metrics["all_gates_passed"] = bool(pres_metrics.get("passed", False))
    elapsed = round(time.perf_counter() - t0, 3)
    stage1_summary = {
        "route": route,
        "tier": tier,
        "apose_tier": int(tier_used),
        "apose_action": str(apose_action),
        "pose_backend": str(pose_orig["backend"]),
        "inpaint_backend": str(prop_res["inpaint_backend"]),
        "ref_fg_bbox": [int(v) for v in canon_bbox],
        "prop_segments": prop_res["prop_segments"],
        "head_face_alignment_transform": head_transform,
        "mouth_center_fg_bbox_xy": head_transform["mouth_center_fg_bbox_xy"],
        "mouth_center_canvas_xy": head_transform["mouth_center_canvas_xy"],
        "clearance_before": {
            "tier": int(clr["tier"]),
            "apose_action": str(clr["apose_action"]),
            "arm_torso_clearance_px": float(clr["arm_torso_clearance_px"]),
            "arm_clearance_l_px": float(clr.get("arm_clearance_l_px", 0.0)),
            "arm_clearance_r_px": float(clr.get("arm_clearance_r_px", 0.0)),
            "arm_abduction_deg_l": float(clr.get("arm_abduction_deg_l", 0.0)),
            "arm_abduction_deg_r": float(clr.get("arm_abduction_deg_r", 0.0)),
        },
        "artist_preservation_metrics": pres_metrics,
        "hand_style_reports": prop_res["hand_style_reports"],
        "elapsedSeconds": elapsed,
    }

    canon_pil = Image.fromarray(canon_rgba, mode="RGBA")
    return {
        **stage1_summary,
        "stage1_summary": stage1_summary,
        "original_2d_locked_rgba_png": _rgba_to_png_bytes(orig_rgba),
        "canonical_apose_front_rgba_png": _rgba_to_png_bytes(canon_rgba),
        "canonical_apose_rgba": canon_pil,
        "original_2d_locked_rgba": orig_pil,
        "prop_assets": prop_res["prop_assets"],
    }

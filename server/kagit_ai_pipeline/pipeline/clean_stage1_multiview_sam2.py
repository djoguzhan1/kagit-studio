"""
KÂĞIT V2 Clean Core — Stage 1: 2D Input Standardization, Plücker Multi-View Turnaround & SAM-2.1 Part Separation.

Sıfırdan, tek sorumluluklu, sıfır-fallback tasarım:
- KAGIT_ALLOW_CPU_FALLBACK=0 (GPU zorunlu; sessiz CPU fallback YOK)
- Resmi MV-Adapter get_orthogonal_camera + get_plucker_embeds_from_cameras_ortho (sahte .repeat() Plücker YOK)
- 0° görüntüsü doğrudan kullanıcının orijinal çizimidir (oran korunarak kare kanvasa pad edilir, ezilmez)
- Her açının kendi fg_bbox'ı hesaplanır ve tüm açılar ortak dikey Y eksenine <= 1.5 px toleransla kilitlenir
- İki üretim seti:
  1) cel_views: 6 açı [0, 45, 90, 180, 270, 315] keskin 2D cel albedo projeksiyonu için
  2) geo_views: 30° / 45° 3/4 hacimli 3D figür referansı (TRELLIS.2-4B'nin kağıt kesime düşmemesi için)
- SAM-2.1 (CUDA) maske noktaları doğrudan ön-plan alfa maskesinden otomatik çıkarılır; holds_prop erken vetosu YOK
"""
from __future__ import annotations

import gc
import io
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


TARGET_VIEW_SIZE = 768
MAX_VERTICAL_ALIGN_ERROR_PX = 1.5


def standardize_2d_input(rgba_img: Image.Image, size: int = TARGET_VIEW_SIZE, fill_ratio: float = 0.88) -> dict[str, Any]:
    """
    2D çizimi en-boy oranını %100 koruyarak temiz kare kanvasa yerleştirir.
    Şeffaf arka plan yoksa köşe flood-fill ile temiz maske çıkarır.
    """
    im = rgba_img.convert("RGBA")
    arr = np.array(im)
    alpha = arr[:, :, 3]

    # Eğer tamamen opak bir çizim geldiyse (alfa kanalı hep 255) köşelerden arka planı ayır
    if int(alpha.min()) >= 250:
        rgb = arr[:, :, :3]
        corners = np.concatenate([
            rgb[:8, :8].reshape(-1, 3),
            rgb[:8, -8:].reshape(-1, 3),
            rgb[-8:, :8].reshape(-1, 3),
            rgb[-8:, -8:].reshape(-1, 3),
        ], axis=0)
        bg = np.median(corners, axis=0).astype(np.float32)
        dist = np.linalg.norm(rgb.astype(np.float32) - bg[None, None, :], axis=2)
        bg_cand = (dist < 24.0).astype(np.uint8)
        _, labels = cv2.connectedComponents(bg_cand, connectivity=4)
        border = set(np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])))
        border.discard(0)
        alpha = ((~np.isin(labels, list(border))).astype(np.uint8)) * 255
        arr[:, :, 3] = alpha
        im = Image.fromarray(arr, mode="RGBA")

    ys, xs = np.where(alpha > 20)
    if len(ys) == 0 or len(xs) == 0:
        raise ValueError("Girdi 2D çizimde ön-plan (foreground) pikseli bulunamadı.")

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = im.crop((x0, y0, x1, y1))
    cw, ch = crop.size
    target_max = max(1, int(round(size * fill_ratio)))
    scale = target_max / float(max(cw, ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    crop_resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    canvas.paste(crop_resized, (ox, oy))

    c_arr = np.array(canvas)
    fg_mask = (c_arr[:, :, 3] > 20).astype(np.uint8)
    fy, fx = np.where(fg_mask > 0)
    fg_bbox = [int(fx.min()), int(fy.min()), int(fx.max()), int(fy.max())]

    return {
        "rgba": canvas,
        "fg_mask": fg_mask,
        "fg_bbox": fg_bbox,  # [x0, y0, x1, y1]
        "size": size,
        "orig_size": [int(rgba_img.width), int(rgba_img.height)],
    }


def extract_foreground_from_gray_bg(rgb_img: Image.Image, thresh: float = 20.0) -> tuple[Image.Image, np.ndarray, list[int]]:
    """MV-Adapter'ın %50 gri arka planından her açıya özel temiz RGBA + kendi fg_bbox'ını çıkarır."""
    arr = np.array(rgb_img.convert("RGB"))
    h, w = arr.shape[:2]
    corners = np.concatenate([
        arr[:10, :10].reshape(-1, 3),
        arr[:10, -10:].reshape(-1, 3),
        arr[-10:, :10].reshape(-1, 3),
        arr[-10:, -10:].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(corners, axis=0).astype(np.float32)
    dist = np.linalg.norm(arr.astype(np.float32) - bg_med[None, None, :], axis=2)

    bg_cand = (dist < thresh).astype(np.uint8)
    _, labels = cv2.connectedComponents(bg_cand, connectivity=4)
    border = set(np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])))
    border.discard(0)
    bg_mask = np.isin(labels, list(border))

    # Kol-gövde arası veya bacak-baston arası gibi dıştan kapalı iç arka plan deliklerini de temizle:
    # bg_med'e çok yakın (dist < 13.0) ve nötr gri (chroma < 10) kapalı boşluklar gerçek arka plandır.
    chroma = np.max(arr, axis=2).astype(np.int16) - np.min(arr, axis=2).astype(np.int16)
    interior_bg = (~bg_mask) & (dist < 13.0) & (chroma < 10)
    if np.any(interior_bg):
        n_ib, ib_lbl, ib_stats, _ = cv2.connectedComponentsWithStats(interior_bg.astype(np.uint8), connectivity=4)
        for idx in range(1, n_ib):
            if int(ib_stats[idx, cv2.CC_STAT_AREA]) >= 80:
                bg_mask[ib_lbl == idx] = True

    fg_mask = (~bg_mask).astype(np.uint8)
    # Dış silüet kenarındaki 2px açık gri/beyaz arka plan anti-alias halesini temizle (ince uzuvları eritmeden!)
    bg_dil = cv2.dilate(bg_mask.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    border_ring = (fg_mask > 0) & bg_dil
    if np.any(border_ring):
        ring_halo = border_ring & (chroma < 16) & ((dist < thresh + 14.0) | (arr.mean(axis=2) > 215.0))
        fg_mask[ring_halo] = 0

    # 1px mikro gürültü temizliği (ince parmak ve bastonu eritmeden!)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Yalnızca ana karakteri ve yakın parçalarını (baston vb.) tut; kenardaki kopuk <30px tozları at
    n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    clean_mask = np.zeros_like(fg_mask)
    for idx in range(1, n_cc):
        if int(stats[idx, cv2.CC_STAT_AREA]) >= 40:
            clean_mask[cc_lbl == idx] = 1

    ys, xs = np.where(clean_mask > 0)
    if len(ys) == 0:
        raise RuntimeError("Üretilen çok-açılı görüntüde ön-plan ayrıştırılamadı.")
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

    # Yumuşak anti-alias kenar alfa
    alpha = (clean_mask * 255).astype(np.uint8)
    rgba = Image.fromarray(np.dstack([arr, alpha]), mode="RGBA")
    return rgba, clean_mask, bbox


def align_view_to_vertical_reference(
    rgba_img: Image.Image,
    ref_y0: int,
    ref_y1: int,
    size: int = TARGET_VIEW_SIZE,
) -> tuple[Image.Image, np.ndarray, list[int], float]:
    """
    Üretilen açıyı kendi fg_bbox'ı üzerinden yatayda ortalar ve dikeyde referans [ref_y0, ref_y1]
    bandına (tepe ve taban <= 1.0 px hata) kilitler. En-boy oranı %100 korunur.
    """
    arr = np.array(rgba_img.convert("RGBA"))
    ys, xs = np.where(arr[:, :, 3] > 20)
    if len(ys) == 0:
        raise RuntimeError("Hizalanacak açı görüntüsü boş.")
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    crop = rgba_img.crop((x0, y0, x1, y1))
    cw, ch = crop.size

    ref_h = max(1, ref_y1 - ref_y0 + 1)
    scale = ref_h / float(max(1, ch))
    nw = max(1, min(size - 4, int(round(cw * scale))))
    nh = max(1, min(size - 4, int(round(ch * scale))))
    # Eğer genişlik sığmıyorsa uniform küçült (eksen bozulması yok)
    if int(round(cw * scale)) > size - 4:
        scale2 = (size - 4) / float(cw)
        nw = size - 4
        nh = max(1, int(round(ch * scale2)))
    crop_r = crop.resize((nw, nh), Image.Resampling.LANCZOS)

    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ox = (size - nw) // 2
    oy = max(0, min(size - nh, int(round(ref_y0 + (ref_h - nh) * 0.5))))
    out.paste(crop_r, (ox, oy))

    o_arr = np.array(out)
    mask = (o_arr[:, :, 3] > 20).astype(np.uint8)
    oy_pts, ox_pts = np.where(mask > 0)
    new_bbox = [int(ox_pts.min()), int(oy_pts.min()), int(ox_pts.max()), int(oy_pts.max())]
    err_px = float(max(abs(new_bbox[1] - ref_y0), abs(new_bbox[3] - ref_y1)))
    return out, mask, new_bbox, err_px


def _ensure_mvadapter_imports() -> None:
    """matplotlib eksikliğinden kaynaklanan mvadapter.utils.saving import hatasını temizce izole eder."""
    if "mvadapter.utils.saving" not in sys.modules:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            fake = types.ModuleType("mvadapter.utils.saving")
            fake.make_image_grid = lambda imgs, rows=1: imgs[0]
            fake.tensor_to_image = lambda x: x
            fake.image_to_tensor = lambda x: x
            sys.modules["mvadapter.utils.saving"] = fake
    for p in ("/opt/MV-Adapter", "/opt/MV-Adapter/scripts"):
        if p not in sys.path:
            sys.path.insert(0, p)


_STAGE1_MVA_CACHE: dict[str, Any] = {}
_STAGE1_SAM2_CACHE: dict[str, Any] = {}


def run_stage1a_apose_and_prop_separation_cuda(
    rgba_input: Image.Image | bytes | bytearray,
    *,
    route: str = "route_b_cartoon",
    tier: str = "hero_3d",
    guided_hints: dict[str, Any] | None = None,
    weights_root: str = "/weights",
    seed: int = 42,
    keep_cached: bool = True,
) -> dict[str, Any]:
    """
    Category 1 Stage 1A CUDA wrapper (`PLAN_CAT1 §7`):
    Enforces `KAGIT_ALLOW_CPU_FALLBACK=0` (CUDA required on Modal L4), runs DWPose + Florence-2
    + SAM-2.1 + `S_prop` + LaMa ONNX + 3-Tier Zero-AI-Slop A-Pose Normalization + 6 fail-closed
    Artist-Preservation Gates, returning lightweight JSON `stage1_summary` separately from binary
    `prop_assets` (`mask_png`, `rgba_png`) and PNG bytes.
    """
    import torch
    from pipeline.clean_stage1_apose_prop import run_stage1a_apose_and_prop_separation

    if not torch.cuda.is_available():
        raise RuntimeError("KAGIT_ALLOW_CPU_FALLBACK=0: Stage 1A A-Pose & Prop Separation requires CUDA GPU.")

    return run_stage1a_apose_and_prop_separation(
        rgba_input,
        route=route,
        tier=tier,
        guided_hints=guided_hints,
        weights_root=weights_root,
        seed=seed,
        use_cuda=True,
        keep_cached=keep_cached,
    )


def generate_stage1_multiviews_cuda(
    rgba_input: Image.Image,
    weights_root: str = "/weights",
    seed: int = 42,
    keep_cached: bool = False,
    preloaded_pipe: Any = None,
    *,
    canonical_apose_rgba: Image.Image | None = None,
    original_2d_locked_rgba: Image.Image | None = None,
    apose_tier: int = 0,
    enable_torch_compile: bool = True,
) -> dict[str, Any]:
    """
    GPU üzerinde resmi MV-Adapter (gerçek Plücker ray!) ile:
      - Cel-Shaded Albedo için 6 açılı turnaround (0°=canonical A-pose veya orijinal çizim kilitli,
        45/90/180/270/315 hizalı <= 1.5 px)
    üretir (`BF16` + `channels_last` + `torch.compile(mode="reduce-overhead")`, LCM-LoRA 12 adım;
    TeaCache 12-adım LCM üzerinde KESİNLİKLE kapalıdır!).
    Sessiz CPU fallback KESİNLİKLE YASAK.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("KAGIT_ALLOW_CPU_FALLBACK=0: Stage 1 MV-Adapter requires CUDA GPU.")

    _ensure_mvadapter_imports()
    from diffusers import LCMScheduler
    from inference_i2mv_sdxl import prepare_pipeline, run_pipeline
    from mvadapter.schedulers.scheduling_shift_snr import ShiftSNRScheduler

    t_start = time.perf_counter()
    active_front_in = canonical_apose_rgba if canonical_apose_rgba is not None else rgba_input
    std = standardize_2d_input(active_front_in, size=TARGET_VIEW_SIZE, fill_ratio=0.88)
    std_orig = (
        standardize_2d_input(original_2d_locked_rgba, size=TARGET_VIEW_SIZE, fill_ratio=0.88)
        if original_2d_locked_rgba is not None
        else std
    )
    ref_rgba: Image.Image = std["rgba"]
    ref_bbox = std["fg_bbox"]
    ref_y0, ref_y1 = ref_bbox[1], ref_bbox[3]

    use_bf16 = bool(torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    compile_allowed = bool(enable_torch_compile and os.environ.get("KAGIT_ENABLE_TORCH_COMPILE", "1") != "0")

    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    cache_key = f"{weights_root}::lcm12::{'bf16' if use_bf16 else 'fp16'}"
    pipe = preloaded_pipe if preloaded_pipe is not None else (_STAGE1_MVA_CACHE.get(cache_key) if keep_cached else None)
    compiled_unet = False
    if pipe is None:
        pipe = prepare_pipeline(
            base_model=f"{weights_root}/sdxl-base-1.0",
            vae_model=None,
            unet_model=None,
            lora_model=None,
            adapter_path=f"{weights_root}/mv_adapter",
            scheduler="ddpm",
            num_views=6,
            device="cuda",
            dtype=compute_dtype,
        )
        if hasattr(pipe, "upcast_vae"):
            pipe.upcast_vae()
        # Doğrudan LCM-LoRA 12 adım scheduler yükle (NO TeaCache on 12-step LCM!)
        pipe.scheduler = ShiftSNRScheduler.from_scheduler(
            pipe.scheduler, shift_mode="interpolated", shift_scale=8.0, scheduler_class=LCMScheduler
        )
        pipe.load_lora_weights(f"{weights_root}/lcm-lora-sdxl", weight_name="pytorch_lora_weights.safetensors")
        if hasattr(pipe, "unet") and pipe.unet is not None:
            pipe.unet.to(memory_format=torch.channels_last)
            if compile_allowed and hasattr(torch, "compile"):
                try:
                    pipe.unet = torch.compile(pipe.unet, mode="reduce-overhead", fullgraph=False)
                    compiled_unet = True
                except Exception:
                    compiled_unet = False
        if keep_cached:
            _STAGE1_MVA_CACHE[cache_key] = pipe
    t_load = time.perf_counter() - t_load0

    # ------------------------------------------------------------------
    # SET A (LCM-LoRA 12 adım — ultra-keskin 2D cel-shaded albedo turnaround!)
    # 0° açısı %100 kullanıcının orijinal çizimiyle kilitlenir.
    # ------------------------------------------------------------------
    t_cel0 = time.perf_counter()
    cel_azimuths = [0, 45, 90, 180, 270, 315]
    cel_raw_imgs, _ = run_pipeline(
        pipe=pipe,
        num_views=6,
        text=(
            "2d hand-drawn ink cartoon character turnaround, crisp flat cel shading, solid consistent colors, "
            "consistent dark clothing and hat from front side and back, clean black outlines, neutral gray background"
        ),
        image=ref_rgba,
        height=TARGET_VIEW_SIZE,
        width=TARGET_VIEW_SIZE,
        num_inference_steps=12,
        guidance_scale=1.8,
        seed=seed,
        remove_bg_fn=None,
        reference_conditioning_scale=1.0,
        negative_prompt="watermark, blurry, noisy, white patch on back of head, realistic 3d shading, gradients, cut off, extra limbs",
        lora_scale=1.0,
        device="cuda",
        azimuth_deg=cel_azimuths,
    )
    torch.cuda.synchronize()
    t_cel = time.perf_counter() - t_cel0
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

    cel_views: dict[int, dict[str, Any]] = {}
    max_align_err = 0.0
    front_view_source = "canonical_apose_locked" if int(apose_tier) > 0 else "original_2d_locked"
    for deg, im in zip(cel_azimuths, cel_raw_imgs):
        if deg == 0:
            # 0° KESİNLİKLE orijinal 2D veya Category 1 kanonik A-pose çizimiyle kilitlenir!
            cel_views[0] = {
                "rgba": ref_rgba,
                "mask": std["fg_mask"],
                "fg_bbox": ref_bbox,
                "raw_fg_bbox": ref_bbox,
                "vertical_error_px": 0.0,
                "source": front_view_source,
            }
        else:
            rgba_v, mask_v, bbox_v = extract_foreground_from_gray_bg(im)
            aligned_rgba, aligned_mask, aligned_bbox, err_px = align_view_to_vertical_reference(
                rgba_v, ref_y0, ref_y1, TARGET_VIEW_SIZE
            )
            max_align_err = max(max_align_err, err_px)
            cel_views[deg] = {
                "rgba": aligned_rgba,
                "mask": aligned_mask,
                "fg_bbox": aligned_bbox,
                "raw_fg_bbox": bbox_v,
                "vertical_error_px": round(err_px, 2),
                "source": "mv_adapter_lcm12_plucker",
            }

    # Bellek temizliği (ayrı Stage 1 L4 konteynerinde keep_cached=True veya preloaded_pipe ise sıcak tutulur)
    if not keep_cached and preloaded_pipe is None:
        del pipe
        gc.collect()
        torch.cuda.empty_cache()

    if max_align_err > MAX_VERTICAL_ALIGN_ERROR_PX:
        raise RuntimeError(
            f"Stage 1 alignment gate failed: maxVerticalAlignErrorPx={max_align_err:.2f} > {MAX_VERTICAL_ALIGN_ERROR_PX}"
        )

    return {
        "std_input": std,
        "std_original": std_orig,
        "cel_views": cel_views,
        "geo_views": {},
        "metrics": {
            "backend": "mv-adapter-sdxl-plucker-cuda",
            "dtype": "bfloat16" if use_bf16 else "float16",
            "channels_last": True,
            "torch_compile_enabled": bool(compiled_unet),
            "teacache_enabled": False,
            "apose_tier": int(apose_tier),
            "front_view_source": front_view_source,
            "load_sec": round(t_load, 2),
            "geo_ddpm28_sec": 0.0,
            "geo_ddpm28_removed": True,
            "cel_lcm12_sec": round(t_cel, 2),
            "total_sec": round(time.perf_counter() - t_start, 2),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "max_vertical_align_error_px": round(max_align_err, 2),
            "alignment_locked": max_align_err <= MAX_VERTICAL_ALIGN_ERROR_PX,
            "ref_fg_bbox": ref_bbox,
        },
    }


def _pick_foreground_point_in_band(fg_mask: np.ndarray, bbox: list[int], x_frac_range: tuple[float, float], y_frac_range: tuple[float, float]) -> np.ndarray | None:
    """
    Sabit koordinat tahmin etmek yerine, verilen anatomik bant içinde GERÇEK ön-plan maskesinin
    en kalın (distance transform maksimumu) iç noktasını seçer. Böylece nokta ASLA boşluğa düşmez!
    """
    x0, y0, x1, y1 = bbox
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    rx0 = max(0, int(round(x0 + bw * x_frac_range[0])))
    rx1 = min(fg_mask.shape[1], int(round(x0 + bw * x_frac_range[1])))
    ry0 = max(0, int(round(y0 + bh * y_frac_range[0])))
    ry1 = min(fg_mask.shape[0], int(round(y0 + bh * y_frac_range[1])))
    if rx1 <= rx0 or ry1 <= ry0:
        return None
    sub = fg_mask[ry0:ry1, rx0:rx1]
    if not np.any(sub > 0):
        return None
    dist = cv2.distanceTransform(sub.astype(np.uint8), cv2.DIST_L2, 5)
    flat_idx = int(np.argmax(dist))
    py, px = np.unravel_index(flat_idx, dist.shape)
    return np.array([[float(rx0 + px), float(ry0 + py)]], dtype=np.float32)


def _pick_hand_extremity_point(
    fg_mask: np.ndarray,
    bbox: list[int],
    side: str,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    El bölgesini dirsek/omuz yerine uzvun el ucundan yakalar:
    band içindeki ön-plan piksellerinden gövde merkez ekseninden uzak ve alt yarıda olan
    el bölgesinin ağırlık merkezini + sınırlayıcı kutusunu döndürür.
    """
    x0, y0, x1, y1 = bbox
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    if side == "right":
        rx0, rx1 = int(round(x0 + bw * 0.02)), int(round(x0 + bw * 0.36))
    else:
        rx0, rx1 = int(round(x0 + bw * 0.64)), int(round(x0 + bw * 0.98))
    ry0, ry1 = int(round(y0 + bh * 0.50)), int(round(y0 + bh * 0.70))
    rx0, rx1 = max(0, rx0), min(fg_mask.shape[1], rx1)
    ry0, ry1 = max(0, ry0), min(fg_mask.shape[0], ry1)
    sub = fg_mask[ry0:ry1, rx0:rx1]
    if not np.any(sub > 0):
        return None, None
    dist = cv2.distanceTransform(sub.astype(np.uint8), cv2.DIST_L2, 5)
    # Alt-orta el bilek/avuç içini tercih et (dirsek üstte kalır)
    yy, xx = np.indices(sub.shape)
    y_weight = 0.55 + 0.45 * (yy / float(max(1, sub.shape[0] - 1)))
    score_map = dist * y_weight
    py, px = np.unravel_index(int(np.argmax(score_map)), score_map.shape)
    pt = np.array([[float(rx0 + px), float(ry0 + py)]], dtype=np.float32)
    box = np.array([float(rx0), float(ry0), float(rx1), float(ry1)], dtype=np.float32)
    return pt, box


def run_stage1_sam2_separation_cuda(
    std_rgba: Image.Image,
    fg_mask: np.ndarray,
    fg_bbox: list[int],
    weights_root: str = "/weights",
    keep_cached: bool = False,
    preloaded_predictor: Any = None,
) -> dict[str, Any]:
    """
    Gerçek SAM-2.1 (CUDA) ile karakterin anatomik bölgelerini (şapka/üst-baş, yüz/baş, gövde,
    sağ el, sol el, bacaklar) box + pozitif/negatif nokta kısıtıyla (gövdeye taşma = 0!)
    ve ince çizgi iskeletini (Zhang-Suen thinning — çöp adam koruması) ayrıştırır.
    """
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from skimage.morphology import skeletonize

    if not torch.cuda.is_available():
        raise RuntimeError("KAGIT_ALLOW_CPU_FALLBACK=0: SAM-2.1 requires CUDA GPU.")

    arr = np.array(std_rgba.convert("RGBA"))
    a_f = (arr[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
    rgb = (arr[:, :, :3].astype(np.float32) * a_f + 255.0 * (1.0 - a_f)).clip(0, 255).astype(np.uint8)

    fg_bool = fg_mask > 0
    skeleton = skeletonize(fg_bool).astype(np.uint8)
    dist_all = cv2.distanceTransform(fg_mask.astype(np.uint8), cv2.DIST_L2, 5)
    median_half_width_px = float(np.median(dist_all[skeleton > 0])) if np.any(skeleton > 0) else 0.0
    is_thin_line_drawing = median_half_width_px < 12.0

    x0, y0, x1, y1 = fg_bbox
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)

    def _box(xf: tuple[float, float], yf: tuple[float, float]) -> np.ndarray:
        return np.array([
            float(x0 + bw * xf[0]),
            float(y0 + bh * yf[0]),
            float(x0 + bw * xf[1]),
            float(y0 + bh * yf[1]),
        ], dtype=np.float32)

    torso_pt = _pick_foreground_point_in_band(fg_mask, fg_bbox, (0.40, 0.60), (0.38, 0.56))
    hat_pt = _pick_foreground_point_in_band(fg_mask, fg_bbox, (0.38, 0.62), (0.01, 0.11))
    face_pt = _pick_foreground_point_in_band(fg_mask, fg_bbox, (0.40, 0.60), (0.13, 0.27))
    legs_pt = _pick_foreground_point_in_band(fg_mask, fg_bbox, (0.30, 0.70), (0.74, 0.94))
    r_hand_pt, r_hand_box = _pick_hand_extremity_point(fg_mask, fg_bbox, "right")
    l_hand_pt, l_hand_box = _pick_hand_extremity_point(fg_mask, fg_bbox, "left")

    # Her bölgeye (pozitif nokta, negatif noktalar, kısıt kutusu, max_fg_ratio)
    specs: dict[str, tuple[np.ndarray | None, list[np.ndarray], np.ndarray | None, float]] = {
        "head_top_hat": (hat_pt, [p for p in (face_pt, torso_pt) if p is not None], _box((0.28, 0.72), (0.00, 0.14)), 0.20),
        "face_head": (face_pt, [p for p in (torso_pt, hat_pt) if p is not None], _box((0.32, 0.68), (0.10, 0.32)), 0.25),
        "torso": (torso_pt, [p for p in (face_pt, legs_pt) if p is not None], _box((0.18, 0.82), (0.24, 0.70)), 0.75),
        "right_limb_hand": (r_hand_pt, [p for p in (torso_pt,) if p is not None], r_hand_box, 0.18),
        "left_limb_hand": (l_hand_pt, [p for p in (torso_pt,) if p is not None], l_hand_box, 0.18),
        "lower_legs": (legs_pt, [p for p in (torso_pt,) if p is not None], _box((0.20, 0.82), (0.66, 1.00)), 0.45),
    }

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    ckpt = f"{weights_root}/sam2.1_hiera_small/sam2.1_hiera_small.pt"
    predictor = preloaded_predictor if preloaded_predictor is not None else (_STAGE1_SAM2_CACHE.get(ckpt) if keep_cached else None)
    model = None
    if predictor is None:
        model = build_sam2("configs/sam2.1/sam2.1_hiera_s.yaml", ckpt, device="cuda")
        predictor = SAM2ImagePredictor(model)
        if keep_cached:
            _STAGE1_SAM2_CACHE[ckpt] = predictor

    total_fg_area = float(max(1, fg_bool.sum()))
    parts: dict[str, dict[str, Any]] = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictor.set_image(rgb)
        for name, (pos_pt, neg_pts, box, max_ratio) in specs.items():
            if pos_pt is None:
                continue
            pts_list = [pos_pt] + neg_pts
            coords = np.concatenate(pts_list, axis=0)
            labels = np.array([1] + [0] * len(neg_pts), dtype=np.int32)
            masks, scores, _ = predictor.predict(
                point_coords=coords,
                point_labels=labels,
                box=box[None, :] if box is not None else None,
                multimask_output=True,
            )
            best_idx = 0
            best_val = -1e9
            for i in range(len(scores)):
                m_i = masks[i].astype(bool) & fg_bool
                area_i = int(m_i.sum())
                if area_i < 20:
                    continue
                ratio_i = area_i / total_fg_area
                penalty = 2.0 * max(0.0, ratio_i - max_ratio)
                val = float(scores[i]) - penalty
                if val > best_val:
                    best_val = val
                    best_idx = i
            part_mask = (masks[best_idx].astype(bool) & fg_bool).astype(np.uint8)
            py, px = np.where(part_mask > 0)
            parts[name] = {
                "mask": part_mask,
                "score": round(float(scores[best_idx]), 4),
                "prompt_xy": [round(float(pos_pt[0, 0]), 1), round(float(pos_pt[0, 1]), 1)],
                "area_px": int(part_mask.sum()),
                "fg_ratio": round(float(part_mask.sum()) / total_fg_area, 4),
                "centroid_xy": [round(float(px.mean()), 1), round(float(py.mean()), 1)] if len(px) else [0.0, 0.0],
            }

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

    if not keep_cached and preloaded_predictor is None:
        del predictor, model
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "parts": parts,
        "skeleton": skeleton,
        "metrics": {
            "backend": "sam2.1-hiera-small-cuda",
            "total_sec": round(dt, 2),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "median_half_width_px": round(median_half_width_px, 2),
            "is_thin_line_drawing": is_thin_line_drawing,
            "part_count": len(parts),
            "part_scores": {k: v["score"] for k, v in parts.items()},
            "part_ratios": {k: v["fg_ratio"] for k, v in parts.items()},
            "part_prompts": {k: v["prompt_xy"] for k, v in parts.items()},
        },
    }


def render_stage1_contact_sheets(mv_res: dict[str, Any], sam_res: dict[str, Any]) -> dict[str, bytes]:
    """read_file görsel doğrulaması için 3 net kanıt görseli üretir."""
    ref_bbox = mv_res["metrics"]["ref_fg_bbox"]
    y0, y1 = ref_bbox[1], ref_bbox[3]

    def _make_strip(views_dict: dict[int, dict[str, Any]], label_prefix: str) -> bytes:
        panel_sz = 384
        scale = panel_sz / float(TARGET_VIEW_SIZE)
        ly0 = int(round(y0 * scale))
        ly1 = int(round(y1 * scale))
        degs = sorted(views_dict.keys())
        panels = []
        for deg in degs:
            rgba = views_dict[deg]["rgba"].resize((panel_sz, panel_sz), Image.Resampling.LANCZOS)
            arr = np.array(rgba)
            a = (arr[:, :, 3:4].astype(np.float32) / 255.0)
            # Nötr açık-gri fon (siyah ve beyaz konturlar ikisi de cam gibi görünsün!)
            comp = (arr[:, :, :3].astype(np.float32) * a + 150.0 * (1.0 - a)).clip(0, 255).astype(np.uint8)
            bgr = cv2.cvtColor(comp, cv2.COLOR_RGB2BGR)
            # Dikey hizalama referans çizgileri (tepe & taban)
            cv2.line(bgr, (0, ly0), (panel_sz - 1, ly0), (0, 220, 80), 1)
            cv2.line(bgr, (0, ly1), (panel_sz - 1, ly1), (0, 220, 80), 1)
            err = views_dict[deg]["vertical_error_px"]
            cv2.putText(bgr, f"{label_prefix} {deg}deg (err={err:.1f}px)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 2, cv2.LINE_AA)
            cv2.putText(bgr, f"{label_prefix} {deg}deg (err={err:.1f}px)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 160), 1, cv2.LINE_AA)
            panels.append(bgr)
        ok, enc = cv2.imencode(".png", np.concatenate(panels, axis=1))
        assert ok
        return enc.tobytes()

    # SAM-2 overlay
    ref_rgba = mv_res["std_input"]["rgba"]
    arr = np.array(ref_rgba)
    a = (arr[:, :, 3:4].astype(np.float32) / 255.0)
    vis = (arr[:, :, :3].astype(np.float32) * a + 235.0 * (1.0 - a)).clip(0, 255).astype(np.uint8)
    palette = {
        "head_top_hat": (245, 175, 45),
        "face_head": (55, 215, 145),
        "torso": (70, 130, 240),
        "right_limb_hand": (245, 70, 115),
        "left_limb_hand": (185, 75, 240),
        "lower_legs": (75, 195, 225),
    }
    for name, pdata in sam_res["parts"].items():
        col = palette.get(name, (200, 200, 80))
        m = pdata["mask"] > 0
        vis[m] = (vis[m].astype(np.float32) * 0.45 + np.array(col, dtype=np.float32) * 0.55).astype(np.uint8)
        px, py = int(round(pdata["prompt_xy"][0])), int(round(pdata["prompt_xy"][1]))
        cv2.circle(vis, (px, py), 8, (0, 0, 0), -1)
        cv2.circle(vis, (px, py), 6, col, -1)
        cv2.putText(vis, f"{name}({pdata['score']:.2f})", (max(4, px - 50), max(18, py - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(vis, f"{name}({pdata['score']:.2f})", (max(4, px - 50), max(18, py - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    ok_sam, enc_sam = cv2.imencode(".png", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    assert ok_sam

    out_sheets: dict[str, bytes] = {
        "cel_contact_sheet_png": _make_strip(mv_res["cel_views"], "CEL"),
        "sam2_masks_png": enc_sam.tobytes(),
    }
    if mv_res.get("geo_views"):
        out_sheets["geo_contact_sheet_png"] = _make_strip(mv_res["geo_views"], "GEO")
    return out_sheets

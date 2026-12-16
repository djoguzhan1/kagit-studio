"""
KÂĞIT V2 Clean Core — Stage 2: TRELLIS.2-4B Pure 3D Geometry Synthesis & Canonical Front Yaw Alignment.

Sıfırdan, tek sorumluluklu, sıfır-fallback tasarım:
- KAGIT_ALLOW_CPU_FALLBACK=0 (GPU zorunlu; TripoSG veya başka modele sessiz fallback KESİNLİKLE YASAK)
- Yapay geometri hilesi KESİNLİKLE YASAK (z_boost=1.0, uniform ölçekleme)
- flash_attn + flex_gemm zorunlu aktif; yasaklı RMBG-2.0 / Hunyuan3D YÜKLENMEZ (rembg_model=None)
- Lokal /weights/TRELLIS.2-4B + /weights/dinov3-vitl16-pretrain-lvd1689m
- Otomatik 0° Ön Siluet Yaw Kilidi: 3D mesh'in +Z ön projeksiyonunu orijinal 2D 0° maskesiyle maksimum IoU'ya hizalar
- Sert kalite kapıları: boundsMm.z >= 220.0 (uniform 1700 mm boyda), z_boost == 1.0, backend == 'trellis2-4b-1024-cascade'
"""
from __future__ import annotations

import gc
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


MIN_NATURAL_DEPTH_MM = 220.0
CANONICAL_HEIGHT_MM = 1700.0
DEFAULT_RELIGHT_STRENGTH = 0.58


_STAGE2_RELIGHT_CACHE: dict[str, Any] = {}
_STAGE2_T2_CACHE: dict[str, Any] = {}


def relight_2d_to_3d_clay_cuda(
    ref_0deg_rgba: Image.Image,
    weights_root: str = "/weights",
    strength: float = DEFAULT_RELIGHT_STRENGTH,
    seed: int = 42,
    keep_cached: bool = False,
    preloaded_pipe: Any = None,
    use_lcm_lora: bool = False,
) -> dict[str, Any]:
    """
    2D düz mürekkep çizimini, orijinal siluetini (alfa maskesiyle) %100 koruyarak
    yalnızca GEOMETRİ SENTEZİ için 3D stüdyo-ışıklı Pixar/Blender figür render'ına çevirir (~7.5 sn L4).
    Bu adım TRELLIS.2-4B'nin düz 2D çizimi kağıt kesim (86 mm) sanmasını kökten önler (sıfır z_boost!).
    """
    import torch
    from diffusers import StableDiffusionXLImg2ImgPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("KAGIT_ALLOW_CPU_FALLBACK=0: Stage 2 3D-relight requires CUDA GPU.")

    ref_rgba = ref_0deg_rgba.convert("RGBA").resize((1024, 1024), Image.Resampling.LANCZOS)
    ref_arr = np.array(ref_rgba)
    alpha = ref_arr[:, :, 3]
    a_f = (alpha.astype(np.float32) / 255.0)[:, :, None]

    # Tamamen siyah (0,0,0) kıyafet bölgelerinde 3D ışık-gölge oluşabilmesi için dinamik aralık kaldırılır
    fg_lifted = np.clip(ref_arr[:, :, :3].astype(np.float32) * 0.78 + 42.0, 0, 255)
    init_rgb = (fg_lifted * a_f + 220.0 * (1.0 - a_f)).clip(0, 255).astype(np.uint8)
    init_pil = Image.fromarray(init_rgb, mode="RGB")

    t0 = time.perf_counter()
    lcm_dir = Path(weights_root) / "lcm-lora-sdxl"
    lcm_active = bool(use_lcm_lora and lcm_dir.exists())
    cache_key = f"{weights_root}::lcm={lcm_active}"
    pipe = preloaded_pipe if preloaded_pipe is not None else (_STAGE2_RELIGHT_CACHE.get(cache_key) if keep_cached else None)
    if pipe is None:
        pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            f"{weights_root}/sdxl-base-1.0",
            torch_dtype=torch.float16,
            use_safetensors=True,
        ).to("cuda")
        if lcm_active:
            from diffusers import LCMScheduler
            pipe.load_lora_weights(str(lcm_dir))
            pipe.fuse_lora()
            pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        if hasattr(pipe, "upcast_vae"):
            pipe.upcast_vae()
        if keep_cached:
            _STAGE2_RELIGHT_CACHE[cache_key] = pipe
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    n_steps = 10 if lcm_active else 24
    g_scale = 1.8 if lcm_active else 7.5
    out_img = pipe(
        prompt=(
            "3d stylized Pixar vinyl toy figurine sculpture of this exact cartoon character, "
            "smooth rounded 3d clay volumes, strong soft studio key light and rim lighting, "
            "deep ambient occlusion shading on suit face hat horns hands and cane, "
            "Blender Cycles 3d render, matte satin plastic material, clean light studio background"
        ),
        negative_prompt="flat 2d drawing, paper cutout, cardboard, silhouette, line art only, comic ink, blurry, deformed, extra limbs",
        image=init_pil,
        strength=float(strength),
        num_inference_steps=n_steps,
        guidance_scale=g_scale,
        generator=gen,
    ).images[0]
    torch.cuda.synchronize()
    t_inf = time.perf_counter() - t1

    dil_alpha = cv2.dilate(alpha, np.ones((3, 3), np.uint8), iterations=1)
    out_rgba = Image.fromarray(np.dstack([np.array(out_img.resize((1024, 1024))), dil_alpha]), mode="RGBA")

    if not keep_cached and preloaded_pipe is None:
        del pipe
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "relight_rgba": out_rgba,
        "metrics": {
            "load_sec": round(t_load, 2),
            "infer_sec": round(t_inf, 2),
            "strength": float(strength),
            "lcm_lora": lcm_active,
            "steps": n_steps,
        },
    }


def _prep_trellis2_image(rgba_img: Image.Image, bg_val: float = 0.0, size: int = 1024) -> Image.Image:
    """Orantıyı %100 koruyarak temiz RGBA görüntüyü TRELLIS.2 DINOv3 girişine hazırlar."""
    im = rgba_img.convert("RGBA")
    arr = np.array(im)
    ys, xs = np.where(arr[:, :, 3] > 20)
    if len(ys) == 0:
        raise ValueError("TRELLIS.2 girdi görüntüsünde ön-plan yok.")
    crop = im.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    cw, ch = crop.size
    side = int(max(cw, ch) * 1.08)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(crop, ((side - cw) // 2, (side - ch) // 2))
    canvas = canvas.resize((size, size), Image.Resampling.LANCZOS)
    c_np = np.array(canvas).astype(np.float32) / 255.0
    a = c_np[:, :, 3:4]
    rgb = c_np[:, :, :3] * a + (1.0 - a) * float(bg_val)
    return Image.fromarray((rgb * 255.0).clip(0, 255).astype(np.uint8))


def _project_silhouette_mask(verts_yup: np.ndarray, yaw_deg: float, grid_sz: int = 160) -> np.ndarray:
    """Mesh vertexlerini verilen Y-yaw açısında ortografik +Z düzlemine projekte edip ikili maske döndürür."""
    rad = np.deg2rad(yaw_deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    x = verts_yup[:, 0] * c + verts_yup[:, 2] * s
    y = verts_yup[:, 1]
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    span = max(xmax - xmin, ymax - ymin, 1e-6)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    # %88 dolulukla grid_sz x grid_sz kareye yerleştir
    scale = (grid_sz * 0.88) / span
    px = np.clip(((x - cx) * scale + grid_sz * 0.5).astype(np.int32), 0, grid_sz - 1)
    py = np.clip((grid_sz * 0.5 - (y - cy) * scale).astype(np.int32), 0, grid_sz - 1)
    mask = np.zeros((grid_sz, grid_sz), dtype=np.uint8)
    mask[py, px] = 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return mask > 0


def align_mesh_front_to_0deg_silhouette(
    verts_yup: np.ndarray,
    ref_0deg_rgba: Image.Image,
    search_deg_range: tuple[float, float] = (-90.0, 90.0),
) -> tuple[np.ndarray, float, float]:
    """
    3D mesh'in hangi Y-rotasyon açısında orijinal 2D 0° çiziminin siluetiyle en yüksek IoU'yu
    verdiğini bulur ve mesh'i +Z = 0° ön eksenine kilitler. (180° arka yüzü karıştırmamak için
    [-90°, +90°] ön yarımkürede arar.)
    """
    grid_sz = 160
    ref_arr = np.array(ref_0deg_rgba.convert("RGBA"))
    ys, xs = np.where(ref_arr[:, :, 3] > 20)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    crop_a = ref_arr[y0:y1, x0:x1, 3]
    ch, cw = crop_a.shape
    span = max(cw, ch)
    t_sz = max(1, int(round(grid_sz * 0.88)))
    nw = max(1, int(round(cw * t_sz / span)))
    nh = max(1, int(round(ch * t_sz / span)))
    rs = cv2.resize(crop_a, (nw, nh), interpolation=cv2.INTER_AREA)
    ref_mask = np.zeros((grid_sz, grid_sz), dtype=np.uint8)
    ox = (grid_sz - nw) // 2
    oy = (grid_sz - nh) // 2
    ref_mask[oy : oy + nh, ox : ox + nw] = rs
    ref_bool = ref_mask > 20

    # Hız için 60k vertex örnekle (siluet için fazlasıyla yoğun)
    step = max(1, len(verts_yup) // 60000)
    v_sub = verts_yup[::step]

    best_deg = 0.0
    best_iou = -1.0
    for deg in np.linspace(search_deg_range[0], search_deg_range[1], 37):  # 5° adım
        m = _project_silhouette_mask(v_sub, float(deg), grid_sz)
        inter = float(np.logical_and(m, ref_bool).sum())
        union = float(np.logical_or(m, ref_bool).sum()) + 1e-6
        iou = inter / union
        if iou > best_iou:
            best_iou = iou
            best_deg = float(deg)

    # İnce arama (±5°, 1° adım)
    for deg in np.linspace(best_deg - 5.0, best_deg + 5.0, 11):
        m = _project_silhouette_mask(v_sub, float(deg), grid_sz)
        inter = float(np.logical_and(m, ref_bool).sum())
        union = float(np.logical_or(m, ref_bool).sum()) + 1e-6
        iou = inter / union
        if iou > best_iou:
            best_iou = iou
            best_deg = float(deg)

    rad = np.deg2rad(best_deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    aligned = (verts_yup @ rot.T).astype(np.float32)
    return aligned, round(best_deg, 2), round(best_iou, 4)


def load_trellis2_shape_pipeline_cuda(
    weights_root: str = "/weights",
    *,
    include_1024_cascade: bool = False,
    low_vram: bool | None = None,
    keep_cached: bool = False,
):
    """
    TRELLIS.2-4B shape-only pipeline'ını flash_attn + flex_gemm ile yükler.
    Yasaklı RMBG-2.0 ve gereksiz texture modelleri yüklenmez.
    48 GB L40S üzerinde otomatik low_vram=False (0 CPU<->GPU swap gecikmesi!).
    """
    os.environ["ATTN_BACKEND"] = "flash_attn"
    os.environ["SPARSE_ATTN_BACKEND"] = "flash_attn"
    os.environ["HF_HOME"] = f"{weights_root}/hf_cache"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("KAGIT_ALLOW_CPU_FALLBACK=0: TRELLIS.2-4B requires CUDA GPU.")

    if "/opt/TRELLIS.2" not in sys.path:
        sys.path.insert(0, "/opt/TRELLIS.2")

    import trellis2.models as t2_models
    from trellis2.modules import image_feature_extractor
    from trellis2.pipelines import samplers as t2_samplers
    from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline

    if low_vram is None:
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
        low_vram = total_vram_gb < 36.0

    t2_key = f"{weights_root}::{include_1024_cascade}::{bool(low_vram)}"
    if keep_cached and t2_key in _STAGE2_T2_CACHE:
        return _STAGE2_T2_CACHE[t2_key]

    cfg_path = Path(weights_root) / "TRELLIS.2-4B" / "pipeline.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    args = cfg["args"]
    shape_model_keys = [
        "sparse_structure_decoder",
        "sparse_structure_flow_model",
        "shape_slat_decoder",
        "shape_slat_flow_model_512",
    ]
    if include_1024_cascade:
        shape_model_keys.append("shape_slat_flow_model_1024")
    loaded_models = {}
    for k in shape_model_keys:
        rel = args["models"][k]
        local_cand = Path(weights_root) / "TRELLIS.2-4B" / rel
        if (local_cand.parent / (local_cand.name + ".json")).exists() or local_cand.exists():
            mpath = str(local_cand)
        else:
            mpath = rel
        loaded_models[k] = t2_models.from_pretrained(mpath)
        loaded_models[k].eval()

    dinov3 = image_feature_extractor.DinoV3FeatureExtractor(
        model_name=f"{weights_root}/dinov3-vitl16-pretrain-lvd1689m"
    )
    ss_sampler = getattr(t2_samplers, args["sparse_structure_sampler"]["name"])(**args["sparse_structure_sampler"]["args"])
    shape_sampler = getattr(t2_samplers, args["shape_slat_sampler"]["name"])(**args["shape_slat_sampler"]["args"])

    t2_pipe = Trellis2ImageTo3DPipeline(
        models=loaded_models,
        sparse_structure_sampler=ss_sampler,
        shape_slat_sampler=shape_sampler,
        tex_slat_sampler=None,
        sparse_structure_sampler_params=args["sparse_structure_sampler"]["params"],
        shape_slat_sampler_params=args["shape_slat_sampler"]["params"],
        tex_slat_sampler_params=None,
        shape_slat_normalization=args["shape_slat_normalization"],
        tex_slat_normalization=None,
        image_cond_model=dinov3,
        rembg_model=None,
        low_vram=bool(low_vram),
        default_pipeline_type="1024_cascade" if include_1024_cascade else "512",
    )
    t2_pipe.to(torch.device("cuda"))
    if keep_cached:
        _STAGE2_T2_CACHE[t2_key] = t2_pipe
    return t2_pipe


def synthesize_stage2_geometry_cuda(
    t2_pipe: Any,
    driving_3_4_rgba: Image.Image,
    ref_0deg_rgba: Image.Image,
    *,
    bg_val: float = 0.0,
    seed: int = 42,
    pipeline_type: str = "512",
    max_num_tokens: int = 49152,
    enforce_depth_gate: bool = True,
    fill_raw_holes: bool = False,
) -> dict[str, Any]:
    """
    TRELLIS.2-4B (varsayılan '512' — 512 > 425 voksel @ 0.0040m, bozuk CuMesh simplify OLMADAN
    doğrudan tek-kabuklu manifold ham mesh, ~20 sn L4!) ile saf 3D geometri (z_boost=1.0) üretir,
    Y-up + 1700 mm uniform boyda normalize eder ve +Z ön yönünü orijinal 0° çizimine kilitler.
    """
    import torch

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pil_rgb = _prep_trellis2_image(driving_3_4_rgba, bg_val=bg_val, size=1024)

    torch.manual_seed(seed)
    with torch.no_grad():
        cond_512 = t2_pipe.get_cond([pil_rgb], 512)
        coords = t2_pipe.sample_sparse_structure(cond_512, 32, 1, {})
        if pipeline_type == "512":
            shape_slat = t2_pipe.sample_shape_slat(
                cond_512, t2_pipe.models["shape_slat_flow_model_512"], coords, {}
            )
            res_out = 512
        else:
            cond_1024 = t2_pipe.get_cond([pil_rgb], 1024)
            shape_slat, res_out = t2_pipe.sample_shape_slat_cascade(
                cond_512,
                cond_1024,
                t2_pipe.models["shape_slat_flow_model_512"],
                t2_pipe.models["shape_slat_flow_model_1024"],
                512,
                1024,
                coords,
                {},
                max_num_tokens,
            )
        meshes, _ = t2_pipe.decode_shape_slat(shape_slat, res_out)
        m = meshes[0]
        if fill_raw_holes:
            m.fill_holes()
        # KÖKTEN KURAL: CuMesh m.simplify() 451k kopuk/çift üçgen çorbası ürettiği için KULLANILMAZ!
        # Stage 3 solidify_trellis_shell_0040m zaten VOXEL_SIZE_HERO_M=0.0040'da %100 su geçirmez dış kabuk üretir.
        verts = m.vertices.detach().cpu().numpy().astype(np.float32)
        faces = m.faces.detach().cpu().numpy().astype(np.int32)
    torch.cuda.synchronize()
    infer_sec = time.perf_counter() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

    # Z-up -> Y-up dönüşümü (uniform, sıfır çarpıtma!)
    raw_ext = verts.max(axis=0) - verts.min(axis=0)
    if int(np.argmax(raw_ext)) == 2:
        verts_yup = np.stack([verts[:, 0], verts[:, 2], -verts[:, 1]], axis=1).astype(np.float32)
    else:
        verts_yup = verts

    # Otomatik 0° ön siluet Yaw kilidi (+Z = ön!)
    verts_aligned, aligned_yaw_deg, front_iou = align_mesh_front_to_0deg_silhouette(verts_yup, ref_0deg_rgba)

    # Uniform ölçekle gerçek dünya 1.70 m (1700 mm) boyuna ve taban Y=0'a oturt (z_boost=1.0!)
    vmin = verts_aligned.min(axis=0)
    vmax = verts_aligned.max(axis=0)
    ext = vmax - vmin
    height_m = float(ext[1])
    if height_m <= 1e-6:
        raise RuntimeError("TRELLIS.2 üretilen mesh yüksekliği sıfır.")
    scale_m = (CANONICAL_HEIGHT_MM / 1000.0) / height_m
    cx = 0.5 * float(vmin[0] + vmax[0])
    cz = 0.5 * float(vmin[2] + vmax[2])
    verts_m = np.empty_like(verts_aligned, dtype=np.float32)
    verts_m[:, 0] = (verts_aligned[:, 0] - cx) * scale_m
    verts_m[:, 1] = (verts_aligned[:, 1] - float(vmin[1])) * scale_m
    verts_m[:, 2] = (verts_aligned[:, 2] - cz) * scale_m

    ext_mm = (verts_m.max(axis=0) - verts_m.min(axis=0)) * 1000.0
    bounds_mm = {
        "x": round(float(ext_mm[0]), 2),
        "y": round(float(ext_mm[1]), 2),
        "z": round(float(ext_mm[2]), 2),
    }
    p95_depth_mm = round(float((np.percentile(verts_m[:, 2], 95) - np.percentile(verts_m[:, 2], 5)) * 1000.0), 2)

    if enforce_depth_gate and bounds_mm["z"] < MIN_NATURAL_DEPTH_MM:
        raise RuntimeError(
            f"Stage 2 depth gate failed (zero z_boost): boundsMm.z={bounds_mm['z']} < {MIN_NATURAL_DEPTH_MM} mm"
        )

    return {
        "verts_m": verts_m,
        "faces": faces,
        "metrics": {
            "backend": f"trellis2-4b-{pipeline_type}",
            "attn_backend": "flash_attn",
            "z_boost": 1.0,
            "infer_sec": round(infer_sec, 2),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "num_verts": int(len(verts_m)),
            "num_faces": int(len(faces)),
            "face_to_vert_ratio": round(float(len(faces)) / max(1, len(verts_m)), 2),
            "aligned_yaw_deg": aligned_yaw_deg,
            "front_silhouette_iou": front_iou,
            "bounds_mm": bounds_mm,
            "p95_depth_mm": p95_depth_mm,
            "depth_gate_passed": bounds_mm["z"] >= MIN_NATURAL_DEPTH_MM,
        },
    }


def render_clay_turnaround_png(verts_m: np.ndarray, faces: np.ndarray, angles=(0, 45, 90, 180), img_size: int = 480, title_prefix: str = "") -> bytes:
    """Saf NumPy/OpenCV dolu üçgen clay renderer (+Y yukarı, +Z ön)."""
    v = np.asarray(verts_m, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    vmin, vmax = v.min(axis=0), v.max(axis=0)
    center = 0.5 * (vmin + vmax)
    extent = float(np.max(vmax - vmin)) or 1.0
    v_norm = (v - center) / extent * 1.68

    v0, v1, v2 = v_norm[f[:, 0]], v_norm[f[:, 1]], v_norm[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12)

    l1 = np.array([0.35, 0.55, 0.76], dtype=np.float32); l1 /= np.linalg.norm(l1)
    l2 = np.array([-0.55, 0.25, 0.45], dtype=np.float32); l2 /= np.linalg.norm(l2)

    panels = []
    for deg in angles:
        rad = np.deg2rad(deg)
        c, s = float(np.cos(rad)), float(np.sin(rad))
        rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
        vr = v_norm @ rot.T
        nr = fn @ rot.T
        vis = nr[:, 2] > -0.05
        f_vis, nr_vis = f[vis], nr[vis]
        tz = (vr[f_vis[:, 0], 2] + vr[f_vis[:, 1], 2] + vr[f_vis[:, 2], 2]) / 3.0
        order = np.argsort(tz)
        f_ord, nr_ord = f_vis[order], nr_vis[order]
        px = ((vr[:, 0] + 1.0) * 0.5 * (img_size - 1)).astype(np.int32)
        py = ((1.0 - (vr[:, 1] + 1.0) * 0.5) * (img_size - 1)).astype(np.int32)
        shade = np.clip(0.18 + 0.72 * np.clip(nr_ord @ l1, 0, 1) + 0.18 * np.clip(nr_ord @ l2, 0, 1), 0, 1)
        img = np.full((img_size, img_size, 3), (34, 30, 28), dtype=np.uint8)
        pts = np.stack([
            np.stack([px[f_ord[:, 0]], py[f_ord[:, 0]]], axis=1),
            np.stack([px[f_ord[:, 1]], py[f_ord[:, 1]]], axis=1),
            np.stack([px[f_ord[:, 2]], py[f_ord[:, 2]]], axis=1),
        ], axis=1)
        for i in range(len(f_ord)):
            sh = float(shade[i])
            cv2.fillConvexPoly(img, pts[i], (int(sh * 196), int(sh * 212), int(sh * 228)))

        lbl = f"{title_prefix} {deg}deg".strip()
        cv2.putText(img, lbl, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(img, lbl, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 240, 255), 1, cv2.LINE_AA)
        panels.append(img)

    ok, enc = cv2.imencode(".png", np.concatenate(panels, axis=1))
    assert ok
    return enc.tobytes()

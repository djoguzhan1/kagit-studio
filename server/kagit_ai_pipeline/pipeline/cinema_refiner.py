"""
KÂĞIT Phase 5 — Real GPU (RTX CUDA / OpenCV) + Gemini Neural Cinema Frame Refiner.
Upgrades 2.5D rendered frames with authentic animation studio finishing while strictly
locking the character's pose, silhouette & Style-DNA:
  - ghibli-watercolor : Edge-preserving bilateral watercolor wash + crisp ink + warm halation
  - klaus-3d-cel      : Directional normal-aware volumetric key/rim light + painterly shadows
  - anime-makoto      : High-clarity luminous bloom (lamps/fireflies/sky) + Makoto cinema contrast
  - noir-35mm         : Dramatic 35mm shadow-highlight split tone + halation + analog film grain
"""

from __future__ import annotations

import base64
import concurrent.futures
import io
import math
import os
import time
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, UnidentifiedImageError

MAX_IMAGE_PIXELS = 25_000_000
MAX_IMAGE_DIMENSION = 8192
GEMINI_TIMEOUT_SEC = 15.0

# Hard decompression-bomb lock (overrides Pillow default ~89.5 MP ceiling)
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import torch  # type: ignore

    HAS_CUDA = bool(torch.cuda.is_available())
except ImportError:
    HAS_CUDA = False


CINEMA_LOOKS = {
    "ghibli-watercolor": "Studio Ghibli hand-painted watercolor & warm sunlit halation",
    "klaus-3d-cel": "SPA Studios Klaus 2.5D volumetric painted lighting & crisp brush shadows",
    "anime-makoto": "Makoto Shinkai luminous cinema bloom & crystal-clear cel line-art",
    "noir-35mm": "35mm dramatic graphic novel cinema grade with teal-amber split & film grain",
}

_LOOK_ALIASES = {
    "watercolor": "ghibli-watercolor",
    "vintage-ink": "klaus-3d-cel",
    "vibrant-anime": "anime-makoto",
    "cinema-35mm": "noir-35mm",
    "natural": "ghibli-watercolor",
}

_FORBIDDEN_TEXT_SIGNATURES = (
    b"<svg",
    b"<?xml",
    b"<!doctype",
    b"<html",
    b"<script",
    b"#extm3u",
    b"ffconcat",
)


def _clamp_finite(val: Any, default: float, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    fval = float(val)
    if not math.isfinite(fval):
        return default
    return max(lo, min(hi, fval))


def _sanitize_grain_seed(grain_seed: int | float | None) -> int:
    if grain_seed is None or isinstance(grain_seed, bool):
        return int(time.time_ns() & 0x7FFFFFFF)
    try:
        fseed = float(grain_seed)
    except (TypeError, ValueError):
        return int(time.time_ns() & 0x7FFFFFFF)
    if not math.isfinite(fseed):
        return int(time.time_ns() & 0x7FFFFFFF)
    return int(abs(int(fseed)) & 0x7FFFFFFF)


def _parse_hex_rgb01(hex_str: Any, default: tuple[float, float, float] = (0.08, 0.07, 0.06)) -> tuple[float, float, float]:
    if not isinstance(hex_str, str):
        return default
    clean = hex_str.strip().lstrip("#")
    if len(clean) == 3:
        clean = "".join(ch * 2 for ch in clean)
    if len(clean) != 6:
        return default
    try:
        r = int(clean[0:2], 16) / 255.0
        g = int(clean[2:4], 16) / 255.0
        b = int(clean[4:6], 16) / 255.0
        return (r, g, b)
    except ValueError:
        return default


def resolve_gemini_aspect_ratio(width: int, height: int) -> str:
    ratio = float(width) / float(max(1, height))
    if ratio < 0.8:
        return "9:16"
    if abs(ratio - 1.0) <= 0.15:
        return "1:1"
    return "16:9"


def _sanitize_style_dna(style_dna: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(style_dna, dict):
        return {}
    safe: dict[str, Any] = {}
    raw_tag = style_dna.get("styleTag")
    if isinstance(raw_tag, str):
        safe["styleTag"] = "".join(ch for ch in raw_tag[:64] if ch.isprintable()).strip() or "ink-watercolor"
    raw_ink = style_dna.get("inkColor")
    if isinstance(raw_ink, str) and len(raw_ink.strip()) <= 16:
        safe["inkColor"] = raw_ink.strip()
    raw_palette = style_dna.get("palette")
    if isinstance(raw_palette, list):
        clean_pal: list[str] = []
        for item in raw_palette[:8]:
            if isinstance(item, str) and len(item) <= 16 and item.isprintable():
                clean_pal.append(item.strip())
        safe["palette"] = clean_pal
    for num_key, (dflt, lo, hi) in (
        ("depth", (0.5, 0.0, 2.0)),
        ("depthStrength", (0.5, 0.0, 2.0)),
        ("lightIntensity", (1.0, 0.0, 3.0)),
        ("bloomStrength", (0.5, 0.0, 2.0)),
        ("lineWeightPx", (2.5, 0.5, 16.0)),
        ("warmTemp", (0.0, -1.0, 1.0)),
        ("contrast", (0.65, 0.0, 1.0)),
    ):
        if num_key in style_dna:
            safe[num_key] = _clamp_finite(style_dna.get(num_key), dflt, lo, hi)
    return safe


def _has_valid_raster_magic(raw: bytes) -> bool:
    if len(raw) < 12:
        return False
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return True
    if raw[:3] == b"\xff\xd8\xff":
        return True
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return True
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        return True
    if raw[:2] == b"BM":
        return True
    return False


def load_validated_raster_image(raw: bytes) -> Image.Image:
    """
    Validates raw image upload bytes against 0-byte, SVG/XML, magic-byte & pixel-bomb attacks.
    Checks binary raster magic bytes FIRST (VETO-S2-07) so ISO 16684-1 Adobe XMP segments
    (`http://ns.adobe.com/xap/1.0/` / `<?xpacket` / `<?xml`) inside genuine JPEG/PNG/WebP
    images are never false-positively rejected.
    """
    if not isinstance(raw, (bytes, bytearray)) or len(raw) == 0:
        raise ValueError("Image payload is empty (0 bytes)")

    if not _has_valid_raster_magic(bytes(raw[:16])):
        head = bytes(raw[:1024]).lstrip(b"\xef\xbb\xbf \t\r\n").lower()
        for sig in _FORBIDDEN_TEXT_SIGNATURES:
            if head.startswith(sig) or sig in head[:256]:
                raise ValueError("SVG/XML or script payloads are forbidden")
        raise ValueError("Unsupported or corrupt raster image signature")

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        probe = Image.open(io.BytesIO(raw))
        fmt = (probe.format or "").upper()
        if fmt in ("", "SVG", "XML", "EPS", "PS", "PDF"):
            raise ValueError("Unsupported image container format")
        w, h = probe.size
        if w < 1 or h < 1 or w > MAX_IMAGE_DIMENSION or h > MAX_IMAGE_DIMENSION:
            raise ValueError(f"Image dimensions ({w}x{h}) exceed {MAX_IMAGE_DIMENSION}px limit")
        if w * h > MAX_IMAGE_PIXELS:
            raise ValueError(f"Image pixel count ({w * h}) exceeds {MAX_IMAGE_PIXELS} limit")
        probe.verify()

        img = Image.open(io.BytesIO(raw))
        img.load()
    except ValueError:
        raise
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, SyntaxError, OverflowError) as exc:
        raise ValueError("Corrupt or unsafe image stream") from exc

    if img.width < 1 or img.height < 1 or img.width > MAX_IMAGE_DIMENSION or img.height > MAX_IMAGE_DIMENSION:
        raise ValueError("Decoded image dimensions exceed allowed bounds")
    if img.width * img.height > MAX_IMAGE_PIXELS:
        raise ValueError("Decoded image exceeds pixel budget")
    return img


def _validate_image_input(img_or_bytes: Image.Image | bytes | bytearray) -> Image.Image:
    if isinstance(img_or_bytes, (bytes, bytearray)):
        return load_validated_raster_image(bytes(img_or_bytes))
    if not isinstance(img_or_bytes, Image.Image):
        raise ValueError("Expected a valid PIL Image or raster bytes")
    fmt = (getattr(img_or_bytes, "format", None) or "").upper()
    if fmt in ("SVG", "XML", "EPS", "PS", "PDF"):
        raise ValueError("Vector or document image formats are forbidden")
    w, h = img_or_bytes.size
    if w < 1 or h < 1 or w > MAX_IMAGE_DIMENSION or h > MAX_IMAGE_DIMENSION:
        raise ValueError(f"Image dimensions ({w}x{h}) exceed {MAX_IMAGE_DIMENSION}px limit")
    if w * h > MAX_IMAGE_PIXELS:
        raise ValueError(f"Image pixel count ({w * h}) exceeds {MAX_IMAGE_PIXELS} limit")
    try:
        img_or_bytes.load()
    except (Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError("Corrupt PIL image buffer") from exc
    return img_or_bytes


def _img_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _refine_with_gpu_opencv(
    img: Image.Image,
    look: str = "ghibli-watercolor",
    light_angle_deg: float = 22.0,
    style_dna: dict[str, Any] | None = None,
    grain_seed: int | None = None,
) -> tuple[Image.Image, str]:
    safe_angle = _clamp_finite(light_angle_deg, 22.0, -360.0, 360.0)
    safe_dna = _sanitize_style_dna(style_dna)
    bloom_gain = _clamp_finite(safe_dna.get("bloomStrength", 1.0), 1.0, 0.2, 1.5)
    warm_temp = _clamp_finite(safe_dna.get("warmTemp", 0.0), 0.0, -1.0, 1.0)
    line_weight_px = _clamp_finite(safe_dna.get("lineWeightPx", 2.5), 2.5, 0.5, 16.0)
    style_tag = str(safe_dna.get("styleTag", "ink-watercolor"))
    ink_rgb = _parse_hex_rgb01(safe_dna.get("inkColor"))
    dna_palette = safe_dna.get("palette") or []
    palette_tint = _parse_hex_rgb01(dna_palette[0], (1.0, 1.0, 1.0)) if dna_palette else (1.0, 1.0, 1.0)

    # Style-DNA calibrated multipliers shared identically by CUDA and CPU paths
    warm_dna = (
        1.0 + 0.05 * warm_temp + (palette_tint[0] - 0.5) * 0.02,
        1.0,
        1.0 - 0.05 * warm_temp + (palette_tint[2] - 0.5) * 0.02,
    )
    ink_scale = max(0.75, min(1.35, 0.85 + (line_weight_px / 10.0)))
    if style_tag == "sketch":
        ink_scale = min(1.45, ink_scale * 1.12)
    elif style_tag == "storybook":
        warm_dna = (warm_dna[0] * 1.02, warm_dna[1], warm_dna[2] * 0.98)

    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w, _ = arr.shape

    # 1. Edge-Preserving Painterly Bilateral Smoothing + Ink Edge Extraction
    if HAS_CV2:
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if look == "ghibli-watercolor":
            smooth = cv2.bilateralFilter(bgr, d=9, sigmaColor=52, sigmaSpace=52)
            smooth = cv2.bilateralFilter(smooth, d=7, sigmaColor=38, sigmaSpace=38)
        elif look == "klaus-3d-cel":
            smooth = cv2.bilateralFilter(bgr, d=9, sigmaColor=64, sigmaSpace=44)
        elif look == "anime-makoto":
            smooth = cv2.bilateralFilter(bgr, d=5, sigmaColor=30, sigmaSpace=30)
        else:
            smooth = cv2.bilateralFilter(bgr, d=5, sigmaColor=24, sigmaSpace=24)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 55, 145)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
        edge_mask = (edges.astype(np.float32) / 255.0)[:, :, None]
        base_rgb = cv2.cvtColor(smooth, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Extract bright emissive highlights (lamps, fireflies, lightning, glowing letter) for real anamorphic bloom!
        lum = 0.299 * base_rgb[:, :, 0] + 0.587 * base_rgb[:, :, 1] + 0.114 * base_rgb[:, :, 2]
        bright = np.clip((lum - 0.62) / 0.38, 0.0, 1.0)[:, :, None] * base_rgb
        bloom_s = cv2.GaussianBlur(bright, (0, 0), sigmaX=14, sigmaY=14)
        bloom_l = cv2.GaussianBlur(bright, (0, 0), sigmaX=34, sigmaY=34)
        bloom = (bloom_s * 0.65 + bloom_l * 0.55) * bloom_gain
    else:
        base_rgb = np.asarray(rgb.filter(ImageFilter.SMOOTH_MORE), dtype=np.float32) / 255.0
        edge_mask = np.zeros((h, w, 1), dtype=np.float32)
        bloom = np.asarray(rgb.filter(ImageFilter.GaussianBlur(10)), dtype=np.float32) / 255.0 * (0.18 * bloom_gain)

    np.nan_to_num(base_rgb, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    np.nan_to_num(bloom, copy=False, nan=0.0, posinf=1.0, neginf=0.0)

    # 2. GPU CUDA Tensor Finishing (Directional Klaus Wash + Split Toning + Organic 35mm Grain!)
    engine_tag = "opencv-cpu-refiner"
    rad = math.radians(safe_angle)
    lx, ly = float(math.cos(rad)), float(math.sin(rad))
    active_seed = _sanitize_grain_seed(grain_seed)

    if HAS_CUDA:
        import torch  # type: ignore

        dev = torch.device("cuda")
        t_img = torch.from_numpy(base_rgb).to(dev)
        t_bloom = torch.from_numpy(bloom).to(dev)
        t_edge = torch.from_numpy(edge_mask).to(dev)

        yy = torch.linspace(-1.0, 1.0, h, device=dev).view(h, 1, 1)
        xx = torch.linspace(-1.0, 1.0, w, device=dev).view(1, w, 1)
        dir_grad = torch.clamp((xx * lx + yy * ly) * 0.5 + 0.5, 0.0, 1.0)
        vignette = torch.clamp(1.0 - (xx * xx + yy * yy) * 0.22, 0.62, 1.0)

        if look == "ghibli-watercolor":
            warm = torch.tensor([1.06 * warm_dna[0], 1.02 * warm_dna[1], 0.94 * warm_dna[2]], device=dev)
            out = t_img * warm + t_bloom * torch.tensor([0.52, 0.42, 0.28], device=dev)
            out = out * (0.94 + 0.12 * dir_grad)
            ink_strength = min(0.65, 0.26 * ink_scale)
            grain_amt = 0.022
        elif look == "klaus-3d-cel":
            warm_key = torch.tensor([1.10 * warm_dna[0], 1.03 * warm_dna[1], 0.92 * warm_dna[2]], device=dev)
            cool_sh = torch.tensor([0.86, 0.92, 1.08], device=dev)
            tint = cool_sh * (1.0 - dir_grad) + warm_key * dir_grad
            out = t_img * tint + t_bloom * torch.tensor([0.48, 0.40, 0.26], device=dev)
            ink_strength = min(0.65, 0.22 * ink_scale)
            grain_amt = 0.016
        elif look == "anime-makoto":
            gamma_exp = 0.92 if style_tag == "anime-cel" else 0.95
            out = torch.pow(torch.clamp(t_img, 0.0, 1.0), gamma_exp) * torch.tensor(
                [1.02 * warm_dna[0], 1.03 * warm_dna[1], 1.08 * warm_dna[2]], device=dev
            )
            out = out + t_bloom * torch.tensor([0.78, 0.66, 0.55], device=dev)
            ink_strength = min(0.65, 0.34 * ink_scale)
            grain_amt = 0.010
        else:  # noir-35mm
            out = torch.pow(torch.clamp(t_img, 0.0, 1.0), 1.12)
            lum_t = 0.299 * out[:, :, 0:1] + 0.587 * out[:, :, 1:2] + 0.114 * out[:, :, 2:3]
            split = (1.0 - lum_t) * torch.tensor([0.82, 0.94, 1.06], device=dev) + lum_t * torch.tensor(
                [1.12 * warm_dna[0], 1.02 * warm_dna[1], 0.90 * warm_dna[2]], device=dev
            )
            out = out * split + t_bloom * torch.tensor([0.62, 0.44, 0.30], device=dev)
            ink_strength = min(0.65, 0.30 * ink_scale)
            grain_amt = 0.032

        # Re-ink crisp hand-drawn line art tinted by Style-DNA inkColor
        t_ink = torch.tensor(ink_rgb, device=dev).view(1, 1, 3)
        edge_blend = t_edge * ink_strength
        out = (out * (1.0 - edge_blend) + t_ink * edge_blend) * vignette

        # Dynamic per-frame organic 35mm/paper grain on GPU (avoids static "dirty lens" look!)
        gen = torch.Generator(device=dev)
        gen.manual_seed(active_seed)
        grain = (torch.rand((h, w, 1), generator=gen, device=dev) - 0.5) * grain_amt
        out = torch.nan_to_num(out + grain, nan=0.0, posinf=1.0, neginf=0.0)
        out = torch.clamp(out, 0.0, 1.0)
        final_u8 = (out * 255.0).to(torch.uint8).cpu().numpy()
        engine_tag = f"studio-fast-refiner ({look})"
    else:
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :, None]
        dir_grad = np.clip((xx * lx + yy * ly) * 0.5 + 0.5, 0.0, 1.0)
        vignette = np.clip(1.0 - (xx * xx + yy * yy) * 0.22, 0.62, 1.0)
        wd = np.array(warm_dna, dtype=np.float32).reshape(1, 1, 3)

        if look == "ghibli-watercolor":
            warm = np.array([1.06, 1.02, 0.94], dtype=np.float32).reshape(1, 1, 3) * wd
            out = base_rgb * warm + bloom * np.array([0.52, 0.42, 0.28], dtype=np.float32).reshape(1, 1, 3)
            out = out * (0.94 + 0.12 * dir_grad)
            ink_strength = min(0.65, 0.26 * ink_scale)
            grain_amt = 0.022
        elif look == "klaus-3d-cel":
            warm_key = np.array([1.10, 1.03, 0.92], dtype=np.float32).reshape(1, 1, 3) * wd
            cool_sh = np.array([0.86, 0.92, 1.08], dtype=np.float32).reshape(1, 1, 3)
            tint = cool_sh * (1.0 - dir_grad) + warm_key * dir_grad
            out = base_rgb * tint + bloom * np.array([0.48, 0.40, 0.26], dtype=np.float32).reshape(1, 1, 3)
            ink_strength = min(0.65, 0.22 * ink_scale)
            grain_amt = 0.016
        elif look == "anime-makoto":
            gamma_exp = 0.92 if style_tag == "anime-cel" else 0.95
            tint = np.array([1.02, 1.03, 1.08], dtype=np.float32).reshape(1, 1, 3) * wd
            out = np.power(np.clip(base_rgb, 0.0, 1.0), gamma_exp) * tint
            out = out + bloom * np.array([0.78, 0.66, 0.55], dtype=np.float32).reshape(1, 1, 3)
            ink_strength = min(0.65, 0.34 * ink_scale)
            grain_amt = 0.010
        else:  # noir-35mm
            out = np.power(np.clip(base_rgb, 0.0, 1.0), 1.12)
            lum_t = 0.299 * out[:, :, 0:1] + 0.587 * out[:, :, 1:2] + 0.114 * out[:, :, 2:3]
            cool_noir = np.array([0.82, 0.94, 1.06], dtype=np.float32).reshape(1, 1, 3)
            warm_noir = np.array([1.12, 1.02, 0.90], dtype=np.float32).reshape(1, 1, 3) * wd
            split = (1.0 - lum_t) * cool_noir + lum_t * warm_noir
            out = out * split + bloom * np.array([0.62, 0.44, 0.30], dtype=np.float32).reshape(1, 1, 3)
            ink_strength = min(0.65, 0.30 * ink_scale)
            grain_amt = 0.032

        ink_arr = np.array(ink_rgb, dtype=np.float32).reshape(1, 1, 3)
        edge_blend = edge_mask * ink_strength
        out = (out * (1.0 - edge_blend) + ink_arr * edge_blend) * vignette

        rng = np.random.default_rng(active_seed)
        grain = (rng.random((h, w, 1), dtype=np.float32) - 0.5) * grain_amt
        out = np.nan_to_num(out + grain, nan=0.0, posinf=1.0, neginf=0.0)
        out = np.clip(out, 0.0, 1.0)
        final_u8 = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        engine_tag = f"opencv-cpu-refiner ({look})"

    return Image.fromarray(final_u8, mode="RGB"), engine_tag


def _refine_with_gemini_neural(
    img: Image.Image,
    look: str,
    style_dna: dict[str, Any] | None = None,
) -> tuple[Image.Image | None, str | None]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None, None
    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore

        safe_dna = _sanitize_style_dna(style_dna)
        look_desc = CINEMA_LOOKS.get(look, CINEMA_LOOKS["ghibli-watercolor"])
        style_tag = safe_dna.get("styleTag", "ink-watercolor")
        palette = ", ".join(safe_dna.get("palette", [])[:4])
        prompt = (
            f"Refine this 2.5D animated film frame into breathtaking theatrical feature-film quality "
            f"in the style of: {look_desc}. "
            f"STRICTLY preserve the exact character position, pose, facial expression, outfit, props, "
            f"camera framing, and background layout. Preserve the drawing's native Style-DNA "
            f"({style_tag}; key palette: {palette or 'original'}). "
            f"Enhance painterly brush textures, volumetric atmospheric lighting, subtle rim light, "
            f"and soft cinema depth-of-field. Do NOT add text, watermarks, or change the character design."
        )

        orig_size = img.size
        target_aspect = resolve_gemini_aspect_ratio(orig_size[0], orig_size[1])
        work = img.convert("RGB")
        if work.width > 1024:
            target_h = max(1, int(round(1024 * work.height / work.width)))
            work = work.resize((1024, target_h), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        work.save(buf, format="PNG")
        img_part = types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")

        def _call_gemini() -> Any:
            try:
                client = genai.Client(api_key=api_key, http_options={"timeout": int(GEMINI_TIMEOUT_SEC * 1000)})
            except TypeError:
                client = genai.Client(api_key=api_key)
            return client.models.generate_content(
                model="gemini-3.1-flash-lite-image",
                contents=[prompt, img_part],
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE"],
                    image_config=types.ImageConfig(aspect_ratio=target_aspect),
                ),
            )

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        fut = pool.submit(_call_gemini)
        try:
            resp = fut.result(timeout=GEMINI_TIMEOUT_SEC)
        except concurrent.futures.TimeoutError:
            pool.shutdown(wait=False, cancel_futures=True)
            return None, None
        except Exception:
            pool.shutdown(wait=False, cancel_futures=True)
            return None, None
        else:
            pool.shutdown(wait=False)

        for part in resp.parts or []:
            if part.inline_data and part.inline_data.data:
                out_img = load_validated_raster_image(bytes(part.inline_data.data)).convert("RGB")
                if out_img.size != orig_size:
                    out_img = out_img.resize(orig_size, Image.Resampling.LANCZOS)
                return out_img, f"gemini-3.1-flash-lite-image ({look})"
    except Exception:
        return None, None
    return None, None


def refine_cinema_frame(
    img: Image.Image | bytes | bytearray,
    look: str = "ghibli-watercolor",
    engine: str = "gpu-opencv",
    light_angle_deg: float = 22.0,
    style_dna: dict[str, Any] | None = None,
    grain_seed: int | None = None,
) -> dict[str, Any]:
    """Refines one 2.5D cinema frame via fast local or deep painterly studio refiner."""
    t0 = time.perf_counter()
    valid_img = _validate_image_input(img)
    safe_angle = _clamp_finite(light_angle_deg, 22.0, -360.0, 360.0)
    safe_dna = _sanitize_style_dna(style_dna)
    canonical_look = _LOOK_ALIASES.get(look, look)
    chosen_look = canonical_look if canonical_look in CINEMA_LOOKS else "ghibli-watercolor"

    if engine == "gemini-neural":
        neural_img, neural_tag = _refine_with_gemini_neural(valid_img, chosen_look, safe_dna)
        if neural_img is not None and neural_tag is not None:
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
            return {
                "refined_png_b64": _img_to_b64_png(neural_img),
                "engine": neural_tag,
                "look": chosen_look,
                "elapsed_ms": elapsed_ms,
                "width": neural_img.width,
                "height": neural_img.height,
            }

    out_img, tag = _refine_with_gpu_opencv(
        valid_img, chosen_look, safe_angle, safe_dna, grain_seed=grain_seed
    )
    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    return {
        "refined_png_b64": _img_to_b64_png(out_img),
        "engine": tag,
        "look": chosen_look,
        "elapsed_ms": elapsed_ms,
        "width": out_img.width,
        "height": out_img.height,
    }

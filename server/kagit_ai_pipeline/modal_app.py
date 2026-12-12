"""
KÂĞIT Faz 8 — Modal L4 Burst GPU Render App (`inktrope-gpu-render`).
Provides serverless L4 GPU rendering with max_containers=10 and a $27.50 soft-cap guard.
Gracefully import-safe when the `modal` package is not installed locally.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable

from pipeline.gpu_render_worker import (
    MODAL_MAX_L4_GPUS,
    MODAL_SOFT_CAP_USD,
    build_chromium_gpu_flags,
    build_ffmpeg_nvenc_encode_cmd,
    evaluate_monthly_cost_budget_tl,
)

MODAL_APP_NAME = "inktrope-gpu-render"
MODAL_GPU_TYPE = "L4"
MODAL_MAX_CONTAINERS = MODAL_MAX_L4_GPUS

try:
    import modal  # type: ignore

    HAS_MODAL = True
except ImportError:  # pragma: no cover - local/CI environments without modal SDK
    modal = None
    HAS_MODAL = False


class _StubModalApp:
    """Lightweight fallback when Modal SDK is absent locally."""

    def __init__(self, name: str) -> None:
        self.name = name

    def function(self, **_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return _decorator


if HAS_MODAL:
    _image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("ffmpeg", "chromium", "libvulkan1", "mesa-vulkan-drivers")
        .pip_install("numpy", "pillow")
    )
    app = modal.App(MODAL_APP_NAME, image=_image)
else:
    app = _StubModalApp(MODAL_APP_NAME)


def _safe_modal_spent(modal_spent_usd: Any) -> float:
    if isinstance(modal_spent_usd, bool) or not isinstance(modal_spent_usd, (int, float)):
        return 0.0
    val = float(modal_spent_usd)
    return max(0.0, val) if math.isfinite(val) else 0.0


def _check_modal_soft_cap(modal_spent_usd: float) -> bool:
    if isinstance(modal_spent_usd, bool) or not isinstance(modal_spent_usd, (int, float)):
        return True
    val = float(modal_spent_usd)
    if not math.isfinite(val):
        return False
    return val < MODAL_SOFT_CAP_USD


@app.function(
    gpu=MODAL_GPU_TYPE,
    max_containers=MODAL_MAX_CONTAINERS,
    timeout=300,
)
def render_boost_segment(
    recipe: dict[str, Any],
    modal_spent_usd: float = 0.0,
) -> dict[str, Any]:
    """
    Executes or plans a burst GPU render segment on Modal L4.
    Enforces the $27.50 soft-cap guard before allocating GPU compute.
    """
    safe_spent = _safe_modal_spent(modal_spent_usd)
    if not _check_modal_soft_cap(modal_spent_usd):
        return {
            "status": "soft_cap_reached",
            "app": MODAL_APP_NAME,
            "gpu": MODAL_GPU_TYPE,
            "provider": "runpod-flex",
            "fallback_required": True,
            "modal_spent_usd": round(safe_spent, 4),
            "soft_cap_usd": MODAL_SOFT_CAP_USD,
        }

    fps_raw = recipe.get("fps", 30) if isinstance(recipe, dict) else 30
    fps = max(1, min(60, int(fps_raw) if not isinstance(fps_raw, bool) and isinstance(fps_raw, (int, float)) and math.isfinite(fps_raw) else 30))
    raw_scene = recipe.get("scene_id", "scene-1") if isinstance(recipe, dict) else "scene-1"
    scene_id = re.sub(r"[^A-Za-z0-9_-]", "", str(raw_scene))[:64].lstrip("-") or "scene-1"
    chromium_flags = build_chromium_gpu_flags(headless=True)
    encode_cmd = build_ffmpeg_nvenc_encode_cmd(
        input_pattern=f"/tmp/{scene_id}_%05d.png",
        output_path=f"/tmp/{scene_id}_l4.mp4",
        fps=fps,
        use_nvenc=True,
    )
    return {
        "status": "ready",
        "app": MODAL_APP_NAME,
        "gpu": MODAL_GPU_TYPE,
        "max_containers": MODAL_MAX_CONTAINERS,
        "provider": "modal-l4",
        "fallback_required": False,
        "modal_spent_usd": round(safe_spent, 4),
        "soft_cap_usd": MODAL_SOFT_CAP_USD,
        "scene_id": scene_id,
        "chromium_flags": chromium_flags,
        "ffmpeg_nvenc_cmd": encode_cmd,
    }


@app.function(max_containers=2, timeout=30)
def health() -> dict[str, Any]:
    """Returns Modal L4 worker configuration and monthly cost budget status."""
    return {
        "status": "ok",
        "app": MODAL_APP_NAME,
        "gpu": MODAL_GPU_TYPE,
        "max_containers": MODAL_MAX_CONTAINERS,
        "soft_cap_usd": MODAL_SOFT_CAP_USD,
        "modal_sdk_available": HAS_MODAL,
        "budget": evaluate_monthly_cost_budget_tl(),
    }

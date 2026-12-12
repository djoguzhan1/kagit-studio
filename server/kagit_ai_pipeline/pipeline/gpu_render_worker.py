"""
KÂĞIT Faz 8 — Hybrid Cloud Render Worker & Cost-Bounded Orchestration:
  - Hetzner CX43 (CPU / TTS / ONNX / FFmpeg mux / short jobs)
  - Modal L4 (Burst GPU <= $27.50 soft cap, < 10 concurrent L4s)
  - RunPod Flex (Overflow GPU <= $8.50 monthly cap)
  - Local WebCodecs fallback
  - Chromium GPU ANGLE/Vulkan flags, FFmpeg h264_nvenc, lossless concat, Safari <26 mux
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from typing import Any

from .mp4_transcoder import find_ffmpeg_binary

HETZNER_MONTHLY_EUR = 16.49
HETZNER_MONTHLY_TL = 913.88
MODAL_MONTHLY_FREE_CREDIT_USD = 30.0
MODAL_SOFT_CAP_USD = 27.50
MODAL_MAX_L4_GPUS = 10
RUNPOD_MONTHLY_CAP_USD = 8.50
RUNPOD_MONTHLY_TL = 435.20
CF_R2_QUEUES_HEADROOM_TL = 150.92
MONTHLY_BUDGET_CEILING_TL = 1500.0

_USD_TO_TL_DEFAULT = RUNPOD_MONTHLY_TL / RUNPOD_MONTHLY_CAP_USD  # 51.20 TL/USD


def _safe_nonneg_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    fval = float(val)
    return max(0.0, fval) if math.isfinite(fval) else default


def _safe_nonneg_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    fval = float(val)
    return max(0, int(fval)) if math.isfinite(fval) else default


def evaluate_monthly_cost_budget_tl(
    hetzner_tl: float = HETZNER_MONTHLY_TL,
    runpod_spent_usd: float = RUNPOD_MONTHLY_CAP_USD,
    modal_spent_usd: float = 0.0,
    cf_r2_queues_tl: float = CF_R2_QUEUES_HEADROOM_TL,
    usd_to_tl_rate: float = _USD_TO_TL_DEFAULT,
) -> dict[str, Any]:
    """Evaluates total monthly infrastructure cost in TL against the 1500.0 TL/ay ceiling."""
    safe_rate = (
        float(usd_to_tl_rate)
        if not isinstance(usd_to_tl_rate, bool)
        and isinstance(usd_to_tl_rate, (int, float))
        and math.isfinite(usd_to_tl_rate)
        and usd_to_tl_rate > 0
        else _USD_TO_TL_DEFAULT
    )
    safe_hetzner = _safe_nonneg_float(hetzner_tl, HETZNER_MONTHLY_TL)
    safe_cf = _safe_nonneg_float(cf_r2_queues_tl, CF_R2_QUEUES_HEADROOM_TL)
    safe_runpod_usd = _safe_nonneg_float(runpod_spent_usd, 0.0)
    safe_modal_usd = _safe_nonneg_float(modal_spent_usd, 0.0)

    modal_billable_usd = max(0.0, safe_modal_usd - MODAL_MONTHLY_FREE_CREDIT_USD)
    runpod_tl = round(safe_runpod_usd * safe_rate, 2)
    modal_tl = round(modal_billable_usd * safe_rate, 2)
    total_tl = round(safe_hetzner + runpod_tl + modal_tl + safe_cf, 2)
    within_budget = total_tl <= MONTHLY_BUDGET_CEILING_TL
    remaining_tl = round(MONTHLY_BUDGET_CEILING_TL - total_tl, 2)

    return {
        "total_tl": total_tl,
        "ceiling_tl": MONTHLY_BUDGET_CEILING_TL,
        "within_budget": within_budget,
        "remaining_tl": remaining_tl,
        "hetzner_tl": round(safe_hetzner, 2),
        "hetzner_eur": HETZNER_MONTHLY_EUR,
        "runpod_tl": runpod_tl,
        "runpod_spent_usd": round(safe_runpod_usd, 4),
        "runpod_cap_usd": RUNPOD_MONTHLY_CAP_USD,
        "modal_tl": modal_tl,
        "modal_spent_usd": round(safe_modal_usd, 4),
        "modal_soft_cap_usd": MODAL_SOFT_CAP_USD,
        "modal_free_credit_usd": MODAL_MONTHLY_FREE_CREDIT_USD,
        "cf_r2_queues_tl": round(safe_cf, 2),
    }


def select_hybrid_render_provider(
    duration_sec: float,
    needs_gpu: bool = True,
    modal_spent_usd: float = 0.0,
    runpod_spent_usd: float = 0.0,
    active_modal_gpus: int = 0,
) -> str:
    """
    Routes render/transcode jobs across the hybrid infrastructure:
      - CPU / TTS / ONNX / FFmpeg mux / short jobs (<= 2.0s) -> 'hetzner-cx43'
      - GPU jobs within $27.50 soft cap & < 10 active L4s -> 'modal-l4'
      - Overflow GPU jobs within $8.50 RunPod cap -> 'runpod-flex'
      - Otherwise -> 'local-webcodecs' fallback
    """
    dur = _safe_nonneg_float(duration_sec, 0.0)
    m_spent = _safe_nonneg_float(modal_spent_usd, 0.0)
    r_spent = _safe_nonneg_float(runpod_spent_usd, 0.0)
    gpus = _safe_nonneg_int(active_modal_gpus, 0)

    if not bool(needs_gpu) or dur <= 2.0:
        return "hetzner-cx43"
    if m_spent < MODAL_SOFT_CAP_USD and gpus < MODAL_MAX_L4_GPUS:
        return "modal-l4"
    if r_spent < RUNPOD_MONTHLY_CAP_USD:
        return "runpod-flex"
    return "local-webcodecs"


def build_chromium_gpu_flags(headless: bool = True) -> list[str]:
    """Returns Chromium flags for ANGLE + Vulkan GPU rasterization."""
    flags = [
        "--use-gl=angle",
        "--use-angle=vulkan",
        "--enable-gpu-rasterization",
        "--ignore-gpu-blocklist",
        "--enable-features=Vulkan",
        "--disable-gpu-sandbox",
        "--no-sandbox",
    ]
    if headless:
        flags.append("--headless=new")
    return flags


def build_ffmpeg_nvenc_encode_cmd(
    input_pattern: str,
    output_path: str,
    fps: int = 30,
    audio_path: str | None = None,
    use_nvenc: bool = True,
) -> list[str]:
    """Builds an FFmpeg command using h264_nvenc (or libx264 fallback), yuv420p, and +faststart."""
    ffmpeg_bin = find_ffmpeg_binary() or "ffmpeg"
    safe_fps = max(1, min(120, _safe_nonneg_int(fps, 30) or 30))

    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        str(safe_fps),
        "-i",
        str(input_pattern),
    ]
    if audio_path:
        cmd.extend(["-i", str(audio_path)])

    if use_nvenc:
        cmd.extend(["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19"])
    else:
        cmd.extend(["-c:v", "libx264", "-preset", "medium", "-crf", "18"])

    cmd.extend(["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    if audio_path:
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
    cmd.append(str(output_path))
    return cmd


def build_ffmpeg_lossless_concat_cmd(
    concat_list_path: str,
    output_path: str,
) -> list[str]:
    """Builds a lossless FFmpeg concat demuxer command with +faststart."""
    ffmpeg_bin = find_ffmpeg_binary() or "ffmpeg"
    return [
        ffmpeg_bin,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list_path),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(output_path),
    ]


def build_ffmpeg_safari_mux_cmd(
    video_input_path: str,
    audio_wav_path: str | None,
    output_mp4_path: str,
) -> list[str]:
    """Builds an FFmpeg command producing Safari <26 compatible H.264 (avc1/yuv420p) + optional AAC MP4."""
    ffmpeg_bin = find_ffmpeg_binary() or "ffmpeg"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_input_path),
    ]
    if audio_wav_path:
        cmd.extend(["-i", str(audio_wav_path)])
    cmd.extend([
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-level:v",
        "4.1",
        "-pix_fmt",
        "yuv420p",
        "-tag:v",
        "avc1",
    ])
    if audio_wav_path:
        cmd.extend([
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-shortest",
        ])
    else:
        cmd.append("-an")
    cmd.extend(["-movflags", "+faststart", str(output_mp4_path)])
    return cmd


def mux_safari_mp4_bytes(video_bytes: bytes, wav_bytes: bytes | None = None) -> bytes:
    """Executes Safari <26 H.264 (+ optional AAC) mux in an isolated temporary directory."""
    if not video_bytes:
        raise ValueError("Video payload must be non-empty")
    ffmpeg_bin = find_ffmpeg_binary()
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg binary is not installed on this host")

    tmp_dir: str | None = None
    try:
        tmp_dir = tempfile.mkdtemp(prefix="kagit_safari_mux_")
        video_in = os.path.join(tmp_dir, "input_video.mp4")
        mp4_out = os.path.join(tmp_dir, "safari_mux.mp4")

        with open(video_in, "wb") as fv:
            fv.write(video_bytes)

        wav_in: str | None = None
        if wav_bytes:
            wav_in = os.path.join(tmp_dir, "input_audio.wav")
            with open(wav_in, "wb") as fa:
                fa.write(wav_bytes)

        cmd = build_ffmpeg_safari_mux_cmd(video_in, wav_in, mp4_out)
        proc = subprocess.run(
            cmd,
            shell=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=60,
        )
        if proc.returncode != 0 or not os.path.isfile(mp4_out):
            err = proc.stderr.decode("utf-8", errors="ignore")[:240]
            raise RuntimeError(f"Safari mux failed: {err}")

        with open(mp4_out, "rb") as fo:
            out_bytes = fo.read()
        if len(out_bytes) < 64:
            raise RuntimeError("Safari mux produced an empty MP4 file")
        return out_bytes
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

"""Faz 8 Unit Tests for Hybrid Cloud GPU Render Worker, Modal App, and FastAPI Routes."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

# Ensure server/kagit_ai_pipeline is on sys.path
PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from fastapi.testclient import TestClient

import app as pipeline_app
import modal_app
from pipeline.gpu_render_worker import (
    CF_R2_QUEUES_HEADROOM_TL,
    HETZNER_MONTHLY_TL,
    MODAL_MAX_L4_GPUS,
    MODAL_SOFT_CAP_USD,
    MONTHLY_BUDGET_CEILING_TL,
    RUNPOD_MONTHLY_CAP_USD,
    RUNPOD_MONTHLY_TL,
    build_chromium_gpu_flags,
    build_ffmpeg_lossless_concat_cmd,
    build_ffmpeg_nvenc_encode_cmd,
    build_ffmpeg_safari_mux_cmd,
    evaluate_monthly_cost_budget_tl,
    select_hybrid_render_provider,
)
from pipeline.mp4_transcoder import find_ffmpeg_binary
from pipeline.voice_tts import _fallback_formant_wav


def _make_tiny_mp4_bytes() -> bytes:
    ffmpeg_bin = find_ffmpeg_binary()
    assert ffmpeg_bin is not None, "FFmpeg binary must be available in test environment"
    with tempfile.TemporaryDirectory(prefix="kagit_test_mp4_") as tmp_dir:
        out_path = os.path.join(tmp_dir, "tiny.mp4")
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:d=0.25:r=12",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                out_path,
            ],
            shell=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=15,
        )
        assert proc.returncode == 0 and os.path.isfile(out_path), proc.stderr.decode("utf-8", errors="ignore")
        with open(out_path, "rb") as f:
            return f.read()


class TestPhase8GpuWorker(unittest.TestCase):
    def test_monthly_cost_budget_tl_within_and_over_ceiling(self) -> None:
        baseline = evaluate_monthly_cost_budget_tl()
        self.assertEqual(baseline["hetzner_tl"], HETZNER_MONTHLY_TL)
        self.assertEqual(baseline["runpod_tl"], RUNPOD_MONTHLY_TL)
        self.assertEqual(baseline["cf_r2_queues_tl"], CF_R2_QUEUES_HEADROOM_TL)
        self.assertEqual(baseline["modal_tl"], 0.0)
        self.assertEqual(baseline["total_tl"], 1500.00)
        self.assertEqual(baseline["ceiling_tl"], MONTHLY_BUDGET_CEILING_TL)
        self.assertTrue(baseline["within_budget"])
        self.assertEqual(baseline["remaining_tl"], 0.0)

        # Modal usage within $30.00 free credit adds 0 TL
        within_free = evaluate_monthly_cost_budget_tl(modal_spent_usd=MODAL_SOFT_CAP_USD)
        self.assertEqual(within_free["modal_tl"], 0.0)
        self.assertEqual(within_free["total_tl"], 1500.00)
        self.assertTrue(within_free["within_budget"])

        # Over-budget RunPod spend flags within_budget=False
        over_runpod = evaluate_monthly_cost_budget_tl(runpod_spent_usd=RUNPOD_MONTHLY_CAP_USD + 2.0)
        self.assertGreater(over_runpod["total_tl"], MONTHLY_BUDGET_CEILING_TL)
        self.assertFalse(over_runpod["within_budget"])
        self.assertLess(over_runpod["remaining_tl"], 0.0)

        # Over-budget Modal spend beyond $30 free credit flags within_budget=False
        over_modal = evaluate_monthly_cost_budget_tl(modal_spent_usd=35.0)
        self.assertGreater(over_modal["modal_tl"], 0.0)
        self.assertFalse(over_modal["within_budget"])

    def test_select_hybrid_render_provider_routing(self) -> None:
        # CPU or short (<= 2.0s) jobs route to Hetzner CX43
        self.assertEqual(
            select_hybrid_render_provider(duration_sec=12.0, needs_gpu=False),
            "hetzner-cx43",
        )
        self.assertEqual(
            select_hybrid_render_provider(duration_sec=2.0, needs_gpu=True),
            "hetzner-cx43",
        )
        self.assertEqual(
            select_hybrid_render_provider(duration_sec=0.5, needs_gpu=True),
            "hetzner-cx43",
        )

        # GPU (> 2.0s) within $27.50 soft-cap and < 10 active L4s -> modal-l4
        self.assertEqual(
            select_hybrid_render_provider(
                duration_sec=5.0,
                needs_gpu=True,
                modal_spent_usd=12.0,
                runpod_spent_usd=0.0,
                active_modal_gpus=MODAL_MAX_L4_GPUS - 1,
            ),
            "modal-l4",
        )

        # Modal capped by spend or max L4 containers & RunPod < $8.50 -> runpod-flex
        self.assertEqual(
            select_hybrid_render_provider(
                duration_sec=5.0,
                needs_gpu=True,
                modal_spent_usd=MODAL_SOFT_CAP_USD,
                runpod_spent_usd=4.0,
                active_modal_gpus=1,
            ),
            "runpod-flex",
        )
        self.assertEqual(
            select_hybrid_render_provider(
                duration_sec=5.0,
                needs_gpu=True,
                modal_spent_usd=5.0,
                runpod_spent_usd=4.0,
                active_modal_gpus=MODAL_MAX_L4_GPUS,
            ),
            "runpod-flex",
        )

        # Both Modal and RunPod exhausted -> local-webcodecs
        self.assertEqual(
            select_hybrid_render_provider(
                duration_sec=5.0,
                needs_gpu=True,
                modal_spent_usd=MODAL_SOFT_CAP_USD,
                runpod_spent_usd=RUNPOD_MONTHLY_CAP_USD,
                active_modal_gpus=0,
            ),
            "local-webcodecs",
        )

    def test_build_chromium_gpu_flags(self) -> None:
        headless_flags = build_chromium_gpu_flags(headless=True)
        for required in (
            "--use-gl=angle",
            "--use-angle=vulkan",
            "--enable-gpu-rasterization",
            "--ignore-gpu-blocklist",
        ):
            self.assertIn(required, headless_flags)
        self.assertIn("--headless=new", headless_flags)

        headed_flags = build_chromium_gpu_flags(headless=False)
        self.assertNotIn("--headless=new", headed_flags)

    def test_ffmpeg_command_builders(self) -> None:
        nvenc_cmd = build_ffmpeg_nvenc_encode_cmd(
            input_pattern="/tmp/frame_%05d.png",
            output_path="/tmp/out.mp4",
            fps=30,
            audio_path="/tmp/audio.wav",
            use_nvenc=True,
        )
        self.assertIn("h264_nvenc", nvenc_cmd)
        self.assertNotIn("libx264", nvenc_cmd)
        self.assertIn("yuv420p", nvenc_cmd)
        self.assertIn("+faststart", nvenc_cmd)
        self.assertIn("aac", nvenc_cmd)

        cpu_cmd = build_ffmpeg_nvenc_encode_cmd(
            input_pattern="/tmp/frame_%05d.png",
            output_path="/tmp/out.mp4",
            fps=24,
            use_nvenc=False,
        )
        self.assertIn("libx264", cpu_cmd)
        self.assertNotIn("h264_nvenc", cpu_cmd)
        self.assertIn("yuv420p", cpu_cmd)
        self.assertIn("+faststart", cpu_cmd)

        concat_cmd = build_ffmpeg_lossless_concat_cmd("/tmp/list.txt", "/tmp/joined.mp4")
        self.assertIn("-f", concat_cmd)
        self.assertIn("concat", concat_cmd)
        self.assertIn("-c", concat_cmd)
        self.assertIn("copy", concat_cmd)
        self.assertIn("+faststart", concat_cmd)

        safari_cmd = build_ffmpeg_safari_mux_cmd("/tmp/v.mp4", "/tmp/a.wav", "/tmp/safari.mp4")
        self.assertIn("libx264", safari_cmd)
        self.assertIn("yuv420p", safari_cmd)
        self.assertIn("avc1", safari_cmd)
        self.assertIn("aac", safari_cmd)
        self.assertIn("+faststart", safari_cmd)

    def test_modal_app_soft_cap_health_and_render_segment(self) -> None:
        self.assertTrue(modal_app._check_modal_soft_cap(0.0))
        self.assertTrue(modal_app._check_modal_soft_cap(MODAL_SOFT_CAP_USD - 0.01))
        self.assertFalse(modal_app._check_modal_soft_cap(MODAL_SOFT_CAP_USD))
        self.assertFalse(modal_app._check_modal_soft_cap(35.0))

        h = modal_app.unwrap_modal_fn(modal_app.health)()
        self.assertEqual(h["status"], "ok")
        self.assertEqual(h["app"], "inktrope-gpu-render")
        self.assertEqual(h["gpu"], "L4")
        self.assertEqual(h["max_containers"], MODAL_MAX_L4_GPUS)
        self.assertEqual(h["soft_cap_usd"], MODAL_SOFT_CAP_USD)
        self.assertTrue(h["budget"]["within_budget"])

        ready = modal_app.unwrap_modal_fn(modal_app.render_boost_segment)(
            {"scene_id": "scene_42", "fps": 30},
            modal_spent_usd=5.0,
        )
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["provider"], "modal-l4")
        self.assertFalse(ready["fallback_required"])
        self.assertIn("--use-angle=vulkan", ready["chromium_flags"])
        self.assertIn("h264_nvenc", ready["ffmpeg_nvenc_cmd"])

        capped = modal_app.unwrap_modal_fn(modal_app.render_boost_segment)(
            {"scene_id": "scene_42", "fps": 30},
            modal_spent_usd=MODAL_SOFT_CAP_USD,
        )
        self.assertEqual(capped["status"], "soft_cap_reached")
        self.assertEqual(capped["provider"], "runpod-flex")
        self.assertTrue(capped["fallback_required"])

    def test_fastapi_phase8_budget_boost_and_safari_mux_endpoints(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"KAGIT_PIPELINE_TOKEN": "", "KAGIT_TUNNEL_HMAC_SECRET": ""},
        ):
            client = TestClient(pipeline_app.app)

            # 1. GET /api/v1/health/budget
            budget_resp = client.get("/api/v1/health/budget")
            self.assertEqual(budget_resp.status_code, 200)
            budget_data = budget_resp.json()
            self.assertEqual(budget_data["status"], "ok")
            self.assertEqual(budget_data["total_tl"], 1500.00)
            self.assertTrue(budget_data["within_budget"])

            over_resp = client.get("/api/v1/health/budget?runpod_spent_usd=12.0")
            self.assertEqual(over_resp.status_code, 200)
            self.assertFalse(over_resp.json()["within_budget"])

            # 2. POST /api/v1/boost/render
            boost_l4 = client.post(
                "/api/v1/boost/render",
                json={
                    "scene_id": "scene-boost-1",
                    "duration_sec": 6.0,
                    "needs_gpu": True,
                    "fps": 30,
                    "width": 1280,
                    "height": 720,
                    "modal_spent_usd": 4.0,
                    "runpod_spent_usd": 0.0,
                    "active_modal_gpus": 2,
                },
            )
            self.assertEqual(boost_l4.status_code, 200)
            self.assertEqual(boost_l4.headers.get("x-render-provider"), "modal-l4")
            l4_json = boost_l4.json()
            self.assertEqual(l4_json["provider"], "modal-l4")
            self.assertIn("h264_nvenc", l4_json["ffmpeg_encode_cmd"])
            self.assertIn("--use-angle=vulkan", l4_json["chromium_flags"])

            boost_local = client.post(
                "/api/v1/boost/render",
                json={
                    "scene_id": "scene-boost-2",
                    "duration_sec": 6.0,
                    "needs_gpu": True,
                    "modal_spent_usd": 28.0,
                    "runpod_spent_usd": 9.0,
                    "active_modal_gpus": 0,
                },
            )
            self.assertEqual(boost_local.status_code, 200)
            self.assertEqual(boost_local.json()["provider"], "local-webcodecs")
            self.assertIn("libx264", boost_local.json()["ffmpeg_encode_cmd"])

            bad_scene = client.post(
                "/api/v1/boost/render",
                json={"scene_id": "../bad", "duration_sec": 5.0},
            )
            self.assertEqual(bad_scene.status_code, 422)

            worker_job = client.post(
                "/api/v1/boost/render",
                json={"jobId": "job-1", "recipe": {"sceneCount": 1}},
            )
            self.assertEqual(worker_job.status_code, 200)
            self.assertEqual(worker_job.json()["duration_sec"], 30.0)
            self.assertEqual(worker_job.json()["provider"], "modal-l4")

            # 3. POST /api/v1/mux/safari
            mp4_bytes = _make_tiny_mp4_bytes()
            wav_bytes = _fallback_formant_wav("Merhaba!")
            mux_resp = client.post(
                "/api/v1/mux/safari",
                files={
                    "video": ("clip.mp4", mp4_bytes, "video/mp4"),
                    "audio": ("voice.wav", wav_bytes, "audio/wav"),
                },
            )
            self.assertEqual(mux_resp.status_code, 200)
            self.assertEqual(mux_resp.headers.get("content-type"), "video/mp4")
            self.assertEqual(mux_resp.headers.get("x-video-codec"), "h264-aac-yuv420p-safari26")
            self.assertGreater(len(mux_resp.content), 256)
            self.assertIn(b"ftyp", mux_resp.content[:32])

    def test_gate2_regressions(self) -> None:
        # 1. GET /api/v1/health/budget enforces auth when KAGIT_PIPELINE_TOKEN is set
        with mock.patch.dict(
            os.environ,
            {"KAGIT_PIPELINE_TOKEN": "gate2-secret-token", "KAGIT_TUNNEL_HMAC_SECRET": ""},
        ):
            client = TestClient(pipeline_app.app)
            unauth = client.get("/api/v1/health/budget")
            self.assertEqual(unauth.status_code, 401)

            authed = client.get(
                "/api/v1/health/budget",
                headers={"Authorization": "Bearer gate2-secret-token"},
            )
            self.assertEqual(authed.status_code, 200)
            self.assertTrue(authed.json()["within_budget"])

        # 2. POST /api/v1/mux/safari accepts silent video without audio field (no 422)
        with mock.patch.dict(
            os.environ,
            {"KAGIT_PIPELINE_TOKEN": "", "KAGIT_TUNNEL_HMAC_SECRET": ""},
        ):
            client = TestClient(pipeline_app.app)
            mp4_bytes = _make_tiny_mp4_bytes()
            silent_resp = client.post(
                "/api/v1/mux/safari",
                files={"video": ("silent.mp4", mp4_bytes, "video/mp4")},
            )
            self.assertEqual(silent_resp.status_code, 200)
            self.assertEqual(silent_resp.headers.get("content-type"), "video/mp4")
            self.assertIn(b"ftyp", silent_resp.content[:32])

        # 3. modal_app.render_boost_segment sanitizes ../evil scene_id (no .. in ffmpeg args)
        sanitized = modal_app.unwrap_modal_fn(modal_app.render_boost_segment)(
            {"scene_id": "../evil", "fps": 30},
            modal_spent_usd=1.0,
        )
        self.assertEqual(sanitized["status"], "ready")
        self.assertNotIn("..", sanitized["scene_id"])
        for arg in sanitized["ffmpeg_nvenc_cmd"]:
            self.assertNotIn("..", str(arg))

        # 4. select_hybrid_render_provider handles negative / NaN / bool inputs safely
        self.assertEqual(
            select_hybrid_render_provider(duration_sec=-5.0, needs_gpu=True),
            "hetzner-cx43",
        )
        self.assertEqual(
            select_hybrid_render_provider(duration_sec=float("nan"), needs_gpu=True),
            "hetzner-cx43",
        )
        self.assertEqual(
            select_hybrid_render_provider(
                duration_sec=5.0,
                needs_gpu=True,
                modal_spent_usd=-10.0,
                runpod_spent_usd=float("nan"),
                active_modal_gpus=-3,
            ),
            "modal-l4",
        )
        self.assertEqual(
            select_hybrid_render_provider(
                duration_sec=True,  # type: ignore[arg-type]
                needs_gpu=True,
            ),
            "hetzner-cx43",
        )
        self.assertEqual(
            select_hybrid_render_provider(
                duration_sec=5.0,
                needs_gpu=True,
                modal_spent_usd=True,  # type: ignore[arg-type]
                runpod_spent_usd=False,  # type: ignore[arg-type]
                active_modal_gpus=True,  # type: ignore[arg-type]
            ),
            "modal-l4",
        )


if __name__ == "__main__":
    unittest.main()

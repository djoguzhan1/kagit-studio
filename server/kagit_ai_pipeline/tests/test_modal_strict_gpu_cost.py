"""Unit tests for Strict Modal GPU Hygiene, Licensing Quarantine, Exact Billing & G1-G9 Gates."""

from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

PIPELINE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PIPELINE_ROOT not in sys.path:
    sys.path.insert(0, PIPELINE_ROOT)

import modal_app  # noqa: E402


class TestModalStrictGpuCostAndQuarantine(unittest.TestCase):
    def test_license_quarantine_passes_on_clean_tree_and_blocks_banned_env_tokens(self) -> None:
        report = modal_app.assert_license_quarantine()
        self.assertTrue(report["passed"])
        self.assertTrue(report.get("bpyAbsent", True))
        self.assertGreaterEqual(len(report.get("bannedChecked", [])), 5)

        with mock.patch.dict(os.environ, {"KAGIT_ALLOW_HUNYUAN": "1"}):
            with self.assertRaises(RuntimeError):
                modal_app.assert_license_quarantine()

    def test_gpu_and_cpu_container_isolation_constants(self) -> None:
        self.assertEqual(modal_app.MODAL_SOFT_CAP_USD, 27.50)  # Faz 8 render_boost_segment cap untouched
        self.assertEqual(modal_app.RIG_MODAL_SOFT_CAP_USD, 50.80)  # 3D Rig Mode A soft cap
        self.assertEqual(modal_app.RIG_CONCURRENCY_LIMIT, 1)
        self.assertEqual(modal_app.RIG_CONTAINER_IDLE_TIMEOUT, 20)
        self.assertEqual(modal_app.RIG_CPU_CONTAINER_IDLE_TIMEOUT, 15)
        self.assertEqual(modal_app.RIG_GPU_TYPE, "L4")

        self.assertEqual(modal_app._RIG_FN_KWARGS["gpu"], "L4")
        self.assertEqual(modal_app._RIG_FN_KWARGS["scaledown_window"], 20)
        self.assertTrue(modal_app._RIG_FN_KWARGS["enable_memory_snapshot"])
        self.assertLessEqual(modal_app._RIG_FN_KWARGS["timeout"], 150)

        self.assertEqual(modal_app._UNIRIG_FN_KWARGS["gpu"], "L4")
        self.assertEqual(modal_app._UNIRIG_FN_KWARGS["scaledown_window"], 20)
        self.assertTrue(modal_app._UNIRIG_FN_KWARGS["enable_memory_snapshot"])
        self.assertLessEqual(modal_app._UNIRIG_FN_KWARGS["timeout"], 45)

        for role_kwargs in (
            modal_app._TRIPOSG_FN_KWARGS,
            modal_app._MV_ADAPTER_FN_KWARGS,
        ):
            self.assertEqual(role_kwargs["gpu"], "L4")
            self.assertEqual(role_kwargs["scaledown_window"], 20)
            self.assertTrue(role_kwargs["enable_memory_snapshot"])
            self.assertLessEqual(role_kwargs["timeout"], 120)

        self.assertEqual(modal_app._TRELLIS2_FN_KWARGS["gpu"], "L40S")
        self.assertEqual(modal_app._TRELLIS2_FN_KWARGS["scaledown_window"], 20)
        self.assertTrue(modal_app._TRELLIS2_FN_KWARGS["enable_memory_snapshot"])
        self.assertLessEqual(modal_app._TRELLIS2_FN_KWARGS["timeout"], 180)

        self.assertIsNone(modal_app._ORCHESTRATE_CPU_FN_KWARGS["gpu"])
        self.assertLessEqual(modal_app._ORCHESTRATE_CPU_FN_KWARGS["timeout"], 320)

        self.assertIsNone(modal_app._CPU_FN_KWARGS["gpu"])
        self.assertEqual(modal_app._CPU_FN_KWARGS["scaledown_window"], 15)
        self.assertLessEqual(modal_app._CPU_FN_KWARGS["timeout"], 90)

        self.assertIsNone(modal_app._CPU_REMESH_FN_KWARGS["gpu"])
        self.assertEqual(modal_app._CPU_REMESH_FN_KWARGS["scaledown_window"], 15)
        self.assertEqual(modal_app._CPU_REMESH_FN_KWARGS["timeout"], 160)

        self.assertIsNone(modal_app._CPU_THIN_FN_KWARGS["gpu"])
        self.assertEqual(modal_app._CPU_THIN_FN_KWARGS["scaledown_window"], 15)
        self.assertLessEqual(modal_app._CPU_THIN_FN_KWARGS["timeout"], 30)

        self.assertIsNone(modal_app._CPU_HTTP_SYNC_FN_KWARGS["gpu"])
        self.assertEqual(modal_app._CPU_HTTP_SYNC_FN_KWARGS["scaledown_window"], 15)
        self.assertEqual(modal_app._CPU_HTTP_SYNC_FN_KWARGS["timeout"], 180)

        self.assertEqual(modal_app._BOOST_FN_KWARGS["timeout"], 150)
        self.assertEqual(modal_app._BOOST_FN_KWARGS["scaledown_window"], 20)
        self.assertTrue(modal_app._BOOST_FN_KWARGS["enable_memory_snapshot"])
        self.assertEqual(modal_app._HEALTH_FN_KWARGS["timeout"], 30)
        self.assertEqual(modal_app._HEALTH_FN_KWARGS["scaledown_window"], 15)

        # Route A, remesh_blender_cpu, and submit_rig_async_http must stay strictly CPU-only (gpu=None)
        if modal_app.HAS_MODAL:
            self.assertIsNotNone(getattr(modal_app.process_route_a_cpu, "_raw_f_", None))
            self.assertIsNotNone(getattr(modal_app.remesh_blender_cpu, "_raw_f_", None))
            self.assertIsNotNone(getattr(modal_app.submit_rig_async_http, "_raw_f_", None))
            self.assertEqual(modal_app._REMOTE_BASE_ENV["MODAL_IS_REMOTE"], "1")

    def test_compute_rig_billing_parity_route_a_cpu_vs_l4(self) -> None:
        cpu_bill = modal_app.compute_rig_billing(
            elapsed_seconds=5.0,
            route="route_a_stick_line",
            is_gpu=False,
            is_cold_boot=False,
        )
        self.assertFalse(cpu_bill["isGpu"])
        self.assertEqual(cpu_bill["gpuCostUsd"], 0.0)
        self.assertGreater(cpu_bill["actualCpuCostUsd"], 0.0)
        self.assertLess(cpu_bill["totalCostUsd"], 0.001)

        l4_bill = modal_app.compute_rig_billing(
            elapsed_seconds=18.0,
            route="route_b_cartoon",
            is_gpu=True,
            is_cold_boot=True,
        )
        self.assertTrue(l4_bill["isGpu"])
        self.assertEqual(l4_bill["overheadSeconds"], 4.0)
        self.assertGreater(l4_bill["gpuCostUsd"], 0.0)
        self.assertGreater(l4_bill["actualCpuCostUsd"], 0.0)
        self.assertAlmostEqual(
            l4_bill["totalCostUsd"],
            round((18.0 + 4.0) * modal_app.L4_ALL_IN_USD_PER_SEC, 6),
            places=5,
        )

    def test_evaluate_g1_g9_gates_and_signed_webhook_nonce(self) -> None:
        sample = {
            "zeroTemplateVerified": True,
            "route": "route_a_stick_line",
            "tier": "fast_draft",
            "concurrencyLimit": 1,
            "modelMeta": {
                "meshStats": {"isWatertight": True, "deformZoneQuadPercent": 100.0},
                "skeleton": {"boneCount": 24},
                "skinning": {"weightsNormalized": True},
                "blendshapes": {"totalCount": 52},
                "shaderRequirements": {"celBodyVersion": 3},
            },
            "pipelineStages": [
                {
                    "stage": "mat_skeleton_dqs",
                    "maxWeightSumError": 1e-7,
                    "dqsRestResidual": 1e-6,
                    "psdTriggerVerified": True,
                }
            ],
            "glbValidation": {"valid": True, "byteLength": 120_000},
            "qualityVerification": {"clientPeakVramMb": 14.2},
        }
        gates = modal_app.evaluate_g1_g9_gates(sample)
        self.assertTrue(gates["passed"], gates)
        self.assertEqual(len(gates["gates"]), 9)
        self.assertTrue(all(gates["gates"].values()))

        # Budget summary reports Mode A 263.68 TL CF and 50.80 USD rig soft cap
        budget_ok = modal_app.evaluate_monthly_cost_budget_tl(modal_spent_usd=10.0)
        self.assertEqual(budget_ok["cf_r2_queues_tl"], 263.68)
        self.assertEqual(budget_ok["rig_soft_cap_usd"], 50.80)
        self.assertTrue(budget_ok["within_budget"])

    def test_fail_closed_g1_g9_rejects_zero_blendshapes_and_oversized_route_a_and_skips_r2_upload(self) -> None:
        zero_bs = {
            "zeroTemplateVerified": True,
            "route": "route_b_cartoon",
            "tier": "fast_draft",
            "concurrencyLimit": 1,
            "modelMeta": {
                "meshStats": {"isWatertight": True, "deformZoneQuadPercent": 100.0},
                "skeleton": {"boneCount": 24},
                "skinning": {"weightsNormalized": True},
                "blendshapes": {"totalCount": 0},
                "shaderRequirements": {"celBodyVersion": 3},
            },
            "pipelineStages": [{"stage": "mat_skeleton_dqs", "maxWeightSumError": 0.0, "dqsRestResidual": 0.0}],
            "glbValidation": {"valid": True, "byteLength": 120_000},
            "qualityVerification": {"clientPeakVramMb": 20.0},
        }
        g_zero = modal_app.evaluate_g1_g9_gates(zero_bs)
        self.assertFalse(g_zero["passed"])
        self.assertFalse(g_zero["gates"]["G3_buccal_morphs_atlas"])

        oversized_route_a = {
            **zero_bs,
            "route": "route_a_stick_line",
            "modelMeta": {**zero_bs["modelMeta"], "blendshapes": {"totalCount": 16}},
            "glbValidation": {"valid": True, "byteLength": 450_001},
        }
        g_over = modal_app.evaluate_g1_g9_gates(oversized_route_a)
        self.assertFalse(g_over["passed"])
        self.assertFalse(g_over["gates"]["G6_glb_valid_size"])

        # _finalize_and_dispatch_webhook_impl must NEVER upload failed-gate GLB to R2
        fake_r2 = mock.MagicMock()
        failed_res = {
            "jobId": "job_gate_fail_1",
            "status": "completed",
            "tier": "fast_draft",
            "route": "route_a_stick_line",
            "gateReport": g_over,
            "glbBase64": "Z2xURg==",
            "artifacts": {"draftGlbUrl": "https://r2/draft.glb", "heroGlbUrl": None, "metadataUrl": "https://r2/m.json"},
            "modelMeta": oversized_route_a["modelMeta"],
            "qualityVerification": oversized_route_a["qualityVerification"],
        }
        with mock.patch.object(modal_app, "_build_r2_s3_client", return_value=(fake_r2, "kagit-rig-artifacts")):
            out = modal_app._finalize_and_dispatch_webhook_impl(failed_res, {"webhookUrl": ""})
        self.assertEqual(out["status"], "failed")
        self.assertIn("G6_glb_valid_size", out["error"])
        fake_r2.put_object.assert_not_called()

    def test_download_model_weights_paths_and_async_cpu_http_dispatch(self) -> None:
        calls: list[tuple[str, str]] = []

        def fake_snapshot(*, repo_id: str, local_dir: str, **_kwargs: object) -> str:
            calls.append((repo_id, local_dir.replace("\\", "/")))
            return local_dir

        fake_hf = types.SimpleNamespace(snapshot_download=fake_snapshot)
        with (
            mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}),
            mock.patch.dict(os.environ, {"HF_TOKEN": "hf_test_token"}),
        ):
            raw_dl = modal_app.unwrap_modal_fn(modal_app.download_model_weights)
            res = raw_dl("/tmp/test_weights")

        joined = {repo: path for repo, path in calls}
        self.assertTrue(joined["microsoft/TRELLIS.2-4B"].endswith("/TRELLIS.2-4B"))
        self.assertTrue(joined["facebook/dinov3-vitl16-pretrain-lvd1689m"].endswith("/dinov3-vitl16-pretrain-lvd1689m"))
        self.assertTrue(joined["stabilityai/stable-diffusion-xl-base-1.0"].endswith("/sdxl-base-1.0"))
        self.assertTrue(joined["latent-consistency/lcm-lora-sdxl"].endswith("/lcm-lora-sdxl"))
        self.assertTrue(joined["huanngzh/mv-adapter"].endswith("/mv_adapter"))
        self.assertIsNotNone(res["dinov3_dir"])

        # submit_rig_http must also be CPU-only (gpu=None)
        if modal_app.HAS_MODAL:
            self.assertIsNotNone(getattr(modal_app.submit_rig_http, "_raw_f_", None))

    def test_pipeline_forwards_multiviews_and_uv_split_to_albedo_and_packer(self) -> None:
        import base64
        import io
        import json
        import struct
        from PIL import Image, ImageDraw

        def _parse_glb_json(glb_bytes: bytes) -> dict:
            json_len = struct.unpack("<I", glb_bytes[12:16])[0]
            return json.loads(glb_bytes[20 : 20 + json_len].decode("utf-8"))

        # Route B cartoon w/ facial_eyes_mouth + multiviews
        im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.ellipse((42, 16, 86, 54), fill=(235, 190, 155, 255), outline=(18, 18, 22, 255), width=3)
        d.rounded_rectangle((38, 52, 90, 112), radius=10, fill=(60, 120, 195, 255), outline=(18, 18, 22, 255), width=3)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        captured: dict[str, object] = {}
        orig_proj = modal_app.project_albedo_and_control_maps

        def spy_proj(*args: object, **kwargs: object) -> object:
            captured["multiview_images"] = kwargs.get("multiview_images")
            captured["facial_face_mask"] = kwargs.get("facial_face_mask")
            return orig_proj(*args, **kwargs)  # type: ignore[misc]

        orig_eval_gates = modal_app.evaluate_g1_g9_gates

        def _hero_18k_eval_gates(res_dict: dict) -> dict:
            ms = (res_dict.get("modelMeta") or {}).get("meshStats")
            if isinstance(ms, dict):
                ms["totalQuads"] = max(int(ms.get("totalQuads", 0)), 18000)
            return orig_eval_gates(res_dict)

        with (
            mock.patch.object(modal_app, "project_albedo_and_control_maps", side_effect=spy_proj),
            mock.patch.object(modal_app, "evaluate_g1_g9_gates", side_effect=_hero_18k_eval_gates),
        ):
            out = modal_app.run_zero_template_rig_pipeline(
                {
                    "jobId": "job_mv_uv_test",
                    "tier": "hero_3d",
                    "route": "route_b_cartoon",
                    "imageBase64": b64,
                    "zeroTemplate": True,
                    "enforceQuadDeform": True,
                    "minCleftSeparationMm": 3.2,
                    "includeGlbBase64": True,
                }
            )
        self.assertEqual(out["status"], "completed")
        self.assertIsInstance(captured.get("multiview_images"), dict)
        self.assertGreaterEqual(len(captured["multiview_images"]), 4)  # type: ignore[arg-type]
        gltf_b = _parse_glb_json(base64.b64decode(out["glbBase64"]))
        facial_meshes_b = [m for m in gltf_b.get("meshes", []) if m.get("name") == "facial_eyes_mouth"]
        self.assertEqual(len(facial_meshes_b), 1)
        self.assertTrue(facial_meshes_b[0].get("extras", {}).get("disableInvertedHull"))

        # Route A stick figure w/ facial_eyes_mouth & preserved [0.75, 1.00] facial UVs
        im_a = Image.new("RGBA", (128, 128), (250, 246, 236, 255))
        da = ImageDraw.Draw(im_a)
        da.ellipse((54, 16, 74, 36), outline=(20, 20, 22, 255), width=2)
        da.line((64, 36, 64, 82), fill=(20, 20, 22, 255), width=2)
        da.line((44, 52, 84, 52), fill=(20, 20, 22, 255), width=2)
        da.line((64, 82, 50, 114), fill=(20, 20, 22, 255), width=2)
        da.line((64, 82, 78, 114), fill=(20, 20, 22, 255), width=2)
        buf_a = io.BytesIO()
        im_a.save(buf_a, format="PNG")
        b64_a = base64.b64encode(buf_a.getvalue()).decode("ascii")

        out_a = modal_app.run_zero_template_rig_pipeline(
            {
                "jobId": "job_ra_submesh_test",
                "tier": "hero_3d",
                "route": "route_a_stick_line",
                "imageBase64": b64_a,
                "zeroTemplate": True,
                "enforceQuadDeform": True,
                "minCleftSeparationMm": 3.2,
                "includeGlbBase64": True,
            }
        )
        self.assertEqual(out_a["status"], "completed")
        gltf_a = _parse_glb_json(base64.b64decode(out_a["glbBase64"]))
        facial_meshes_a = [m for m in gltf_a.get("meshes", []) if m.get("name") == "facial_eyes_mouth"]
        self.assertEqual(len(facial_meshes_a), 1)
        self.assertTrue(facial_meshes_a[0].get("extras", {}).get("disableInvertedHull"))
        uv_meta_a = out_a["modelMeta"].get("materialControlMeta", {})
        if "facialUvDomain" in uv_meta_a:
            self.assertGreaterEqual(uv_meta_a["facialUvDomain"][0], 0.745)

    def test_http_endpoints_return_400_422_and_enforce_soft_cap_and_job_dedup(self) -> None:
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        mini = FastAPI()
        mini.post("/async")(modal_app.unwrap_modal_fn(modal_app.submit_rig_async_http))
        mini.post("/sync")(modal_app.unwrap_modal_fn(modal_app.submit_rig_http))
        client = TestClient(mini)

        with mock.patch.dict(os.environ, {"MODAL_AUTH_TOKEN": "tok-test", "KAGIT_ALLOW_UNAUTH_MODAL": ""}):
            hdrs = {"Authorization": "Bearer tok-test"}
            for path in ("/async", "/sync"):
                r_contract = client.post(path, headers=hdrs, json={"jobId": "bad_c", "zeroTemplate": False})
                self.assertEqual(r_contract.status_code, 400, f"{path} contract error returned {r_contract.status_code}")

                r_cleft = client.post(path, headers=hdrs, json={"jobId": "bad_cl", "minCleftSeparationMm": 1.0})
                self.assertEqual(r_cleft.status_code, 400, f"{path} cleft error returned {r_cleft.status_code}")

                r_trav = client.post(path, headers=hdrs, json={"jobId": "../escape"})
                self.assertEqual(r_trav.status_code, 422, f"{path} traversal error returned {r_trav.status_code}")

                r_cap = client.post(
                    path,
                    headers=hdrs,
                    json={"jobId": f"cap_{path.strip('/')}", "modalSpentUsd": 50.80},
                )
                self.assertEqual(r_cap.status_code, 429, f"{path} soft cap returned {r_cap.status_code}")

        # Verify RIG_MODAL_SOFT_CAP_USD = 50.80 also blocks run_zero_template_rig_pipeline directly
        with self.assertRaisesRegex(RuntimeError, "RIG_MODAL_SOFT_CAP_REACHED"):
            modal_app.run_zero_template_rig_pipeline({"jobId": "cap_pipe", "modalSpentUsd": 50.80})

        # Verify jobId dedup prevents duplicate .spawn() calls on submit_rig_async_http
        spawn_calls: list[dict] = []

        def fake_spawn(payload: dict):
            spawn_calls.append(payload)
            return types.SimpleNamespace(object_id=f"fc_{payload['jobId']}")

        modal_app._clear_dedup_rig_job("job_dedup_001")
        fake_r2 = mock.MagicMock()
        with (
            mock.patch.dict(os.environ, {"MODAL_AUTH_TOKEN": "tok-dd", "KAGIT_ALLOW_UNAUTH_MODAL": ""}),
            mock.patch.object(modal_app, "_build_r2_s3_client", return_value=(fake_r2, "kagit-bucket")),
            mock.patch.object(modal_app.process_route_b_l4, "spawn", side_effect=fake_spawn),
        ):
            r1 = client.post("/async", headers={"Authorization": "Bearer tok-dd"}, json={"jobId": "job_dedup_001"})
            r2 = client.post("/async", headers={"Authorization": "Bearer tok-dd"}, json={"jobId": "job_dedup_001"})
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(len(spawn_calls), 1)
            self.assertFalse(spawn_calls[0]["includeGlbBase64"])  # R2 configured -> False
            self.assertTrue(r2.json().get("deduplicated"))
        modal_app._clear_dedup_rig_job("job_dedup_001")

    def test_partial_spend_failed_webhook_on_gpu_exception_and_secret_fail_closed(self) -> None:
        import json
        import httpx

        captured: list[dict] = []

        def fake_post(url, content=None, headers=None, timeout=None):
            captured.append({"url": url, "body": json.loads(content.decode("utf-8")), "headers": headers})
            resp = mock.MagicMock()
            resp.status_code = 200
            return resp

        # 1. Fail closed when RIG_WEBHOOK_SECRET is unset
        with mock.patch.dict(os.environ, {"RIG_WEBHOOK_SECRET": "", "MODAL_WEBHOOK_SECRET": ""}):
            with self.assertRaisesRegex(RuntimeError, "RIG_WEBHOOK_SECRET"):
                modal_app._finalize_and_dispatch_webhook_impl(
                    {"jobId": "job_no_sec", "tier": "fast_draft", "status": "completed", "artifacts": {}, "modelMeta": {}, "qualityVerification": {}},
                    {"webhookUrl": "https://api.inktrope.com/webhooks/rig"},
                )

        # 2. GPU pipeline exception dispatches status='failed' partial-spend webhook with GPU+CPU cost
        with (
            mock.patch.dict(os.environ, {"RIG_WEBHOOK_SECRET": "sec-fail-hook"}),
            mock.patch.object(modal_app, "run_zero_template_rig_pipeline", side_effect=RuntimeError("CUDA_OOM_ABORT: simulated")),
            mock.patch.object(httpx, "post", side_effect=fake_post),
        ):
            out = modal_app.unwrap_modal_fn(modal_app.process_route_b_l4)(
                {
                    "jobId": "job_gpu_crash_1",
                    "synthesisTier": "hero_3d",
                    "webhookUrl": "https://api.inktrope.com/webhooks/rig",
                }
            )
        self.assertEqual(out["status"], "failed")
        self.assertIn("CUDA_OOM_ABORT", out["error"])
        self.assertEqual(len(captured), 1)
        wh = captured[0]["body"]
        self.assertEqual(wh["status"], "failed")
        self.assertGreater(wh["gpuCostUsd"], 0.0)
        self.assertGreater(wh["actualCpuCostUsd"], 0.0)
        self.assertTrue(captured[0]["headers"]["X-Rig-Signature"])

    def test_license_quarantine_blocks_all_banned_modules_and_vit_b(self) -> None:
        for mod_name in ("unique3d", "make_it_animatable", "briarmbg", "flashvdm", "era3d"):
            with mock.patch.dict(sys.modules, {mod_name: types.ModuleType(mod_name)}):
                with self.assertRaisesRegex(RuntimeError, mod_name):
                    modal_app.assert_license_quarantine()

        with mock.patch.dict(os.environ, {"KAGIT_DEPTH_MODEL_ID": "depth-anything-v2-vit-b"}):
            with self.assertRaisesRegex(RuntimeError, "vit-b"):
                modal_app.assert_license_quarantine()

    def test_unirig_route_c_l4_and_app_route_a_cpu_and_binary_ply_remesh(self) -> None:
        import app as pipeline_app
        from fastapi.testclient import TestClient

        # 1. unirig_route_c_l4 invokes run_unirig_route_c_skeleton (NOT run_zero_template_rig_pipeline)
        with (
            mock.patch.object(modal_app, "run_zero_template_rig_pipeline", side_effect=AssertionError("Must not call full pipeline")),
            mock.patch.object(modal_app, "run_unirig_route_c_skeleton", return_value={"bones": [{"id": "Root"}], "boneCount": 1, "backend": "reeb-graph-fallback"}) as spy_unirig,
        ):
            res = modal_app.unwrap_modal_fn(modal_app.unirig_route_c_l4)(
                {
                    "jobId": "job_unirig_only",
                    "vertices": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    "faces": [[0, 1, 2]],
                }
            )
            spy_unirig.assert_called_once()
            self.assertEqual(res["backend"], "reeb-graph-fallback")
            self.assertGreater(res["gpuCostUsd"], 0.0)

        # 2. remesh_blender_cpu accepts binary .ply bytes and runs quarantine
        with mock.patch.object(modal_app, "run_headless_remesh", return_value={"jobId": "ply_1", "remeshEngine": "dry-run"}) as spy_remesh:
            r_rem = modal_app.unwrap_modal_fn(modal_app.remesh_blender_cpu)(
                job_id="ply_1",
                input_ply_bytes=b"ply\nformat binary_little_endian 1.0\n",
            )
            self.assertEqual(r_rem["jobId"], "ply_1")
            self.assertTrue(spy_remesh.call_args.kwargs["input_mesh_path"].endswith(".ply"))

        # 3. app.py KAGIT_MODAL_REMOTE=1 routes Route A to process_route_a_cpu (NEVER process_rig_job)
        fake_remote_fn = mock.MagicMock()
        fake_remote_fn.remote.return_value = {"jobId": "ra_remote_01", "status": "completed", "route": "route_a_stick_line"}
        fake_modal = mock.MagicMock()
        fake_modal.Function.from_name.return_value = fake_remote_fn

        with (
            mock.patch.dict(os.environ, {"KAGIT_MODAL_REMOTE": "1", "KAGIT_PIPELINE_TOKEN": "", "KAGIT_TUNNEL_HMAC_SECRET": ""}),
            mock.patch.dict(sys.modules, {"modal": fake_modal}),
        ):
            client = TestClient(pipeline_app.app)
            resp = client.post("/api/v1/rig/process", json={"jobId": "ra_remote_01", "route": "route_a_stick_line"})
            self.assertEqual(resp.status_code, 200)
            fake_modal.Function.from_name.assert_called_once_with("inktrope-gpu-render", "process_route_a_cpu")

    def test_extra_container_costs_preserved_on_failure_and_hero_glb_r2_handoff(self) -> None:
        import base64
        import json
        import httpx

        # 1. _extraContainerCosts populated on pipeline_payload inside run_zero_template_rig_pipeline
        # must be preserved into the failed partial-spend webhook!
        captured_wh: list[dict] = []

        def fake_post(url, content=None, headers=None, timeout=None):
            captured_wh.append(json.loads(content.decode("utf-8")))
            resp = mock.MagicMock()
            resp.status_code = 200
            return resp

        def failing_pipeline_with_child_costs(payload: dict) -> dict:
            payload["_extraContainerCosts"] = [
                {"gpuCostUsd": 0.012345, "actualCpuCostUsd": 0.004567},
                {"gpuCostUsd": 0.0, "actualCpuCostUsd": 0.002000},
            ]
            raise RuntimeError("Stage 4 timeout after child containers")

        with (
            mock.patch.dict(os.environ, {"RIG_WEBHOOK_SECRET": "sec-child-costs"}),
            mock.patch.object(modal_app, "run_zero_template_rig_pipeline", side_effect=failing_pipeline_with_child_costs),
            mock.patch.object(httpx, "post", side_effect=fake_post),
        ):
            out = modal_app.unwrap_modal_fn(modal_app.process_route_c_l4)(
                {
                    "jobId": "job_child_cost_fail",
                    "synthesisTier": "hero_3d",
                    "webhookUrl": "https://api.inktrope.com/webhooks/rig",
                }
            )
        self.assertEqual(out["status"], "failed")
        self.assertGreater(out["gpuCostUsd"], 0.012345)
        self.assertGreater(out["actualCpuCostUsd"], 0.006567)
        self.assertEqual(len(captured_wh), 1)
        self.assertEqual(captured_wh[0]["gpuCostUsd"], out["gpuCostUsd"])
        self.assertEqual(captured_wh[0]["actualCpuCostUsd"], out["actualCpuCostUsd"])
        self.assertEqual(len(out["billing"]["containerBreakdown"]), 2)

        # 2. 3.25 MB Hero GLB (base64 > 4_000_000, <= 5_000_000) uploads to R2 via _r2UploadHandoff
        # while staying omitted from inline webhook glbBase64
        hero_bytes = b"glTF" + b"\x02\x00\x00\x00" + (b"\x00" * (3_407_872 - 8))  # 3.25 MiB
        hero_b64_len = len(base64.b64encode(hero_bytes).decode("ascii"))
        self.assertGreater(hero_b64_len, modal_app._MAX_INLINE_GLB_BASE64_BYTES)
        self.assertLessEqual(hero_b64_len, modal_app._MAX_R2_HANDOFF_GLB_BASE64_BYTES)

        fake_r2 = mock.MagicMock()
        captured_hero_wh: list[dict] = []

        def fake_post_hero(url, content=None, headers=None, timeout=None):
            captured_hero_wh.append(json.loads(content.decode("utf-8")))
            resp = mock.MagicMock()
            resp.status_code = 200
            return resp

        orig_pack = modal_app.pack_character_glb_and_meta

        def fake_pack_hero(*args, **kwargs):
            packed = orig_pack(*args, **kwargs)
            packed["glb_bytes"] = hero_bytes
            packed["validation"]["byteLength"] = len(hero_bytes)
            return packed

        orig_eval_gates_hero = modal_app.evaluate_g1_g9_gates

        def _hero_18k_eval_gates_r2(res_dict: dict) -> dict:
            ms = (res_dict.get("modelMeta") or {}).get("meshStats")
            if isinstance(ms, dict):
                ms["totalQuads"] = max(int(ms.get("totalQuads", 0)), 18000)
            return orig_eval_gates_hero(res_dict)

        with (
            mock.patch.dict(os.environ, {"RIG_WEBHOOK_SECRET": "sec-hero-r2"}),
            mock.patch.object(modal_app, "pack_character_glb_and_meta", side_effect=fake_pack_hero),
            mock.patch.object(modal_app, "evaluate_g1_g9_gates", side_effect=_hero_18k_eval_gates_r2),
            mock.patch.object(modal_app, "_build_r2_s3_client", return_value=(fake_r2, "kagit-bucket")),
            mock.patch.object(httpx, "post", side_effect=fake_post_hero),
        ):
            res_hero = modal_app.unwrap_modal_fn(modal_app.process_route_b_l4)(
                {
                    "jobId": "job_hero_325mb",
                    "synthesisTier": "hero_3d",
                    "route": "route_b_cartoon",
                    "includeGlbBase64": False,
                    "webhookUrl": "https://api.inktrope.com/webhooks/rig",
                }
            )
        self.assertEqual(res_hero["status"], "completed")
        self.assertEqual(fake_r2.put_object.call_count, 2)
        uploaded_glb_body = fake_r2.put_object.call_args_list[0].kwargs["Body"]
        self.assertEqual(len(uploaded_glb_body), len(hero_bytes))
        self.assertNotIn("glbBase64", res_hero)
        self.assertNotIn("glbBase64", captured_hero_wh[0])

    def test_no_dinov3_notice_on_fallback_and_loud_fail_when_fallback_disabled(self) -> None:
        from pipeline import mesh_synth_3d

        # CPU fallback must NOT emit "Built with DINOv3"
        fb = mesh_synth_3d.synthesize_trellis2_shape(use_gpu=False)
        self.assertEqual(fb["backbone"], "numpy-trellis2-fallback")
        self.assertEqual(fb["legalNotices"], [])
        self.assertIsNone(fb["dinov3ModelId"])

        # With KAGIT_ALLOW_CPU_FALLBACK=0 and missing weights, GPU synthesis must fail loudly
        with mock.patch.dict(os.environ, {"KAGIT_ALLOW_CPU_FALLBACK": "0", "KAGIT_MODEL_WEIGHTS_DIR": "/nonexistent_weights_dir"}):
            with self.assertRaises(RuntimeError):
                mesh_synth_3d.synthesize_triposg_draft(use_gpu=True)
            with self.assertRaises(RuntimeError):
                mesh_synth_3d.synthesize_trellis2_shape(use_gpu=True)

    def test_g6_gate_enforces_3_5_mib_hero_glb_ceiling(self) -> None:
        base_result = {
            "tier": "hero_3d",
            "route": "route_b_cartoon",
            "zeroTemplateVerified": True,
            "concurrencyLimit": modal_app.RIG_CONCURRENCY_LIMIT,
            "qualityVerification": {"clientPeakVramMb": 69.7},
            "meta": {
                "meshStats": {"isWatertight": True, "deformZoneQuadPercent": 100.0},
                "blendshapes": {"totalCount": 64},
                "skinning": {"weightsNormalized": True},
                "skeleton": {"boneCount": 27},
            },
            "pipelineStages": [
                {"stage": "mat_skeleton_dqs", "maxWeightSumError": 0.0, "dqsRestResidual": 0.0, "psdTriggerVerified": True}
            ],
            "glbValidation": {"valid": True, "byteLength": int(3.5 * 1024 * 1024)},
        }
        at_limit = modal_app.evaluate_g1_g9_gates(base_result)
        self.assertTrue(at_limit["gates"]["G6_glb_valid_size"])

        over_limit = {**base_result, "glbValidation": {"valid": True, "byteLength": int(3.5 * 1024 * 1024) + 1}}
        over_report = modal_app.evaluate_g1_g9_gates(over_limit)
        self.assertFalse(over_report["gates"]["G6_glb_valid_size"])
        self.assertFalse(over_report["passed"])


if __name__ == "__main__":
    unittest.main()

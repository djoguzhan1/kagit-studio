"""Regression tests for KÂĞIT Clean Core v2 Stages 1–4 and Modal production wiring."""
from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

PIPELINE_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

import modal_app
from pipeline.clean_stage3_blender_quad import (
    BUCCAL_POCKET_MIN_DEPTH_MM,
    HERO_MIN_QUADS,
    VOXEL_SIZE_HERO_M,
)
from pipeline.clean_stage4_uv_albedo_rig_glb import (
    CANONICAL_FACS_PSD_MORPH_NAMES,
    CLIENT_VRAM_BUDGET_MB,
    DINOV3_ATTRIBUTION,
    GLB_MAX_BYTES,
    SPLU_MAX_PIXELS,
    TIKHONOV_EPS,
    _build_3d_geodesic_graph,
    build_sparse_facs_and_psd_morph_targets,
    build_zero_template_mat_skeleton_and_weights,
    compute_normals_and_vertex_attrs,
    diffuse_colors_on_3d_mesh_graph,
    estimate_real_client_vram_mb,
    pack_and_verify_glb,
    solve_seam_band_poisson_6px,
)


class TestCleanCoreV2Invariants(unittest.TestCase):
    def test_locked_quality_constants(self) -> None:
        self.assertAlmostEqual(VOXEL_SIZE_HERO_M, 0.0040, places=6)
        self.assertEqual(HERO_MIN_QUADS, 18000)
        self.assertGreaterEqual(BUCCAL_POCKET_MIN_DEPTH_MM, 12.0)
        self.assertEqual(SPLU_MAX_PIXELS, 60_000)
        self.assertAlmostEqual(TIKHONOV_EPS, 1e-3, places=6)
        self.assertEqual(GLB_MAX_BYTES, int(3.5 * 1024 * 1024))
        self.assertEqual(DINOV3_ATTRIBUTION, "Built with DINOv3")

    def test_modal_app_env_no_cpu_fallback_and_flash_attn(self) -> None:
        src = (PIPELINE_ROOT / "modal_app.py").read_text(encoding="utf-8")
        self.assertIn('"ATTN_BACKEND": "flash_attn"', src)
        self.assertIn('"SPARSE_ATTN_BACKEND": "flash_attn"', src)
        self.assertIn('"KAGIT_ALLOW_CPU_FALLBACK": "0"', src)
        self.assertIn('"KAGIT_STRICT_QUADRIFLOW": "1"', src)
        self.assertNotIn('"KAGIT_ALLOW_CPU_FALLBACK": "1"', src)
        self.assertFalse(hasattr(modal_app, "clean_hero_gpu_l4"))
        self.assertFalse(hasattr(modal_app, "clean_hero_cpu_remesh_pack"))
        self.assertTrue(hasattr(modal_app, "clean_stage1_multiview_sam2_l4"))
        self.assertTrue(hasattr(modal_app, "clean_stage2_trellis2_l40s"))
        self.assertTrue(hasattr(modal_app, "clean_hero_cpu_stage3_remesh"))
        self.assertTrue(hasattr(modal_app, "clean_hero_parallel_orchestrator_cpu"))
        self.assertTrue(hasattr(modal_app, "process_clean_hero_route_b_cpu"))
        # Phase 2 speed & honest billing invariants
        self.assertEqual(modal_app._CLEAN_STAGE1_L4_FN_KWARGS["gpu"], "L4")
        self.assertEqual(modal_app._CLEAN_STAGE2_L40S_FN_KWARGS["gpu"], "L40S")
        self.assertNotIn("enable_memory_snapshot", modal_app._CLEAN_STAGE1_L4_FN_KWARGS)
        self.assertNotIn("enable_memory_snapshot", modal_app._CLEAN_STAGE2_L40S_FN_KWARGS)
        self.assertIsNone(modal_app._CPU_REMESH_16C_FN_KWARGS["gpu"])
        self.assertEqual(modal_app._CPU_REMESH_16C_FN_KWARGS["cpu"], 16.0)
        self.assertEqual(modal_app._CPU_REMESH_16C_FN_KWARGS["memory"], 16384)
        self.assertAlmostEqual(modal_app.CPU_16C_16G_USD_PER_SEC, modal_app.CPU_8C_8G_USD_PER_SEC * 2.0, places=7)
        self.assertIn("fast-simplification", src)
        s1_src = (PIPELINE_ROOT / "pipeline" / "clean_stage1_multiview_sam2.py").read_text(encoding="utf-8")
        self.assertNotIn("num_inference_steps=28", s1_src)
        self.assertIn('"geo_ddpm28_removed": True', s1_src)
        s3_src = (PIPELINE_ROOT / "pipeline" / "clean_stage3_blender_quad.py").read_text(encoding="utf-8")
        self.assertIn("STAGE3_QUALITY_GATE_FAILED", s3_src)
        self.assertIn("fast_simplification", s3_src)

    def test_poisson_seam_band_enforces_splu_cap_and_tikhonov(self) -> None:
        albedo = np.zeros((64, 64, 3), dtype=np.uint8)
        albedo[:, :32] = (20, 20, 20)
        albedo[:, 32:] = (220, 220, 220)
        valid = np.ones((64, 64), dtype=bool)
        dom = np.zeros((64, 64), dtype=np.int16)
        dom[:, 32:] = 1
        out, meta = solve_seam_band_poisson_6px(albedo, valid, dom, band_radius_px=6, max_splu_pixels=60_000)
        self.assertEqual(out.shape, albedo.shape)
        self.assertGreater(meta["spluMatrixSize"], 0)
        self.assertLessEqual(meta["spluMatrixSize"], 60_000)
        self.assertAlmostEqual(meta["tikhonovEps"], 1e-3, places=6)
        # Transition at seam should be strictly smoother than hard 20->220 jump
        self.assertGreater(int(out[32, 31, 0]), 25)
        self.assertLess(int(out[32, 32, 0]), 215)

    def test_real_vram_estimate_is_dynamic_and_within_budget(self) -> None:
        v1024 = estimate_real_client_vram_mb(24000, 37392, 1024)
        v2048 = estimate_real_client_vram_mb(24000, 37392, 2048)
        v2048_morphs = estimate_real_client_vram_mb(24000, 37392, 2048, morph_count=18)
        self.assertGreater(v2048["totalClientVramMb"], v1024["totalClientVramMb"])
        self.assertGreater(v2048_morphs["totalClientVramMb"], v2048["totalClientVramMb"])
        self.assertGreater(v2048_morphs["morphTexturesMb"], 5.0)
        self.assertLessEqual(v2048_morphs["totalClientVramMb"], CLIENT_VRAM_BUDGET_MB)
        self.assertNotAlmostEqual(v2048["totalClientVramMb"], 69.7, places=1)

    def test_phase7a_sparse_facs_psd_morphs_and_glb_roundtrip(self) -> None:
        # Build a watertight synthetic humanoid grid (head + torso + limbs) and verify all 18 sparse morphs
        # pack cleanly into GLB 2.0 with zero non-face leak, welded UV seams, and <= 3.5 MiB!
        xs = np.linspace(-0.22, 0.22, 12, dtype=np.float32)
        ys = np.linspace(0.0, 1.65, 24, dtype=np.float32)
        zs = np.array([-0.12, 0.12], dtype=np.float32)
        verts_list = []
        for y in ys:
            for x in xs:
                for z in zs:
                    verts_list.append([x, y, z])
        verts_orig = np.asarray(verts_list, dtype=np.float32)
        # Connect front/back quad faces
        quads: list[list[int]] = []
        nx, ny = len(xs), len(ys)
        for iy in range(ny - 1):
            for ix in range(nx - 1):
                for iz in range(2):
                    a = (iy * nx + ix) * 2 + iz
                    b = (iy * nx + ix + 1) * 2 + iz
                    c = ((iy + 1) * nx + ix + 1) * 2 + iz
                    d = ((iy + 1) * nx + ix) * 2 + iz
                    quads.append([a, b, c, d] if iz == 1 else [a, d, c, b])
        tris = []
        for q in quads:
            tris.append([q[0], q[1], q[2]])
            tris.append([q[0], q[2], q[3]])
        tris_arr = np.asarray(tris, dtype=np.int32)
        orig_idx = np.arange(len(verts_orig), dtype=np.int32)
        uv = np.stack([(verts_orig[:, 0] + 0.25) / 0.5, verts_orig[:, 1] / 1.7], axis=1).astype(np.float32)

        attrs = compute_normals_and_vertex_attrs(verts_orig, verts_orig, orig_idx, tris_arr)
        rig = build_zero_template_mat_skeleton_and_weights(
            verts_orig,
            quads,
            verts_orig,
            orig_idx,
            attrs["is_buccal"],
            face_y_bounds=attrs["face_y_bounds"],
        )
        morph_data = build_sparse_facs_and_psd_morph_targets(
            verts_orig,
            orig_idx,
            attrs["normals"],
            rig,
        )
        self.assertEqual(morph_data["meta"]["morphTargetCount"], 18)
        self.assertEqual(tuple(morph_data["names"]), CANONICAL_FACS_PSD_MORPH_NAMES)
        self.assertTrue(morph_data["meta"]["hasPsdMorphs"])
        self.assertTrue(morph_data["meta"]["zeroNonFaceLeak"])
        self.assertEqual(morph_data["meta"]["nonFaceLeakMaxMm"], 0.0)
        self.assertLessEqual(morph_data["meta"]["maxMorphDispMm"], 42.1)

        albedo = np.full((256, 256, 3), 180, dtype=np.uint8)
        glb_bytes, glb_meta = pack_and_verify_glb(
            verts_orig,
            attrs["normals"],
            uv,
            attrs["n_smooth"],
            attrs["is_head_front"],
            attrs["ink_weight"],
            tris_arr,
            rig,
            albedo,
            stage3_meta={"isWatertight": True, "quadCount": 18696, "quadRatio": 1.0, "buccalPocketDepthMm": 24.0},
            stage4_metrics={"spluMatrixSize": 1000},
            morph_data=morph_data,
        )
        v = glb_meta["glbVerify"]
        self.assertTrue(v["validGlb2"])
        self.assertTrue(v["within3_5MiB"])
        self.assertEqual(v["morphTargetCount"], 18)
        self.assertEqual(tuple(v["morphTargetNames"]), CANONICAL_FACS_PSD_MORPH_NAMES)
        self.assertTrue(v["hasPsdMorphs"])
        self.assertTrue(v["allMorphsFinite"])
        self.assertLessEqual(v["clientVramMb"], CLIENT_VRAM_BUDGET_MB)

    def test_3d_mesh_graph_diffusion_propagates_along_3d_edges_without_gray_bleed(self) -> None:
        # Two disconnected 3D quads: quad 0 (black arm) has 1 unpainted vertex; quad 1 (white hand) is nearby in space
        verts = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.1, 0.0, 0.0],
                [0.1, 0.1, 0.0],
                [0.0, 0.1, 0.0],
                [0.12, 0.0, 0.0],
                [0.22, 0.0, 0.0],
                [0.22, 0.1, 0.0],
                [0.12, 0.1, 0.0],
            ],
            dtype=np.float32,
        )
        normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (8, 1))
        quads = [[0, 1, 2, 3], [4, 5, 6, 7]]
        G, er, ec = _build_3d_geodesic_graph(verts, normals, quad_faces=quads)
        known_rgb = np.array(
            [
                [20, 20, 20],
                [20, 20, 20],
                [0, 0, 0],  # unpainted vertex on black arm!
                [20, 20, 20],
                [245, 245, 245],
                [245, 245, 245],
                [245, 245, 245],
                [245, 245, 245],
            ],
            dtype=np.float32,
        )
        known_w = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        out = diffuse_colors_on_3d_mesh_graph(G, er, ec, known_rgb, known_w, bilateral_iters=2)
        # Vertex 2 must receive pure black (20,20,20) from its 3D quad neighbors, never white from quad 1!
        self.assertLess(float(out[2].mean()), 25.0)
        self.assertGreater(float(out[5].mean()), 240.0)

    def test_clean_core_v2_production_result_g1_g9_and_r2_webhook_key(self) -> None:
        from unittest import mock

        self.assertTrue(hasattr(modal_app, "process_clean_hero_route_b_cpu"))
        self.assertIn('_ORCHESTRATE_CPU_FN_KWARGS["secrets"] = _rig_secret', (PIPELINE_ROOT / "modal_app.py").read_text(encoding="utf-8"))
        fake_clean = {
            "glb_bytes": b"glTF" + b"\x02\x00\x00\x00" + b"\x00" * 1024,
            "stage1_summary": {
                "mv_metrics": {
                    "backend": "mv-adapter-sdxl-plucker-cuda",
                    "alignment_locked": True,
                    "geo_ddpm28_removed": True,
                }
            },
            "stage2_metrics": {
                "backend": "trellis2-4b-512",
                "attn_backend": "flash_attn",
                "z_boost": 1.0,
                "bounds_mm": {"x": 1270.0, "y": 1700.0, "z": 774.0},
            },
            "stage3_meta": {
                "remeshEngine": "blender-4.2-quadriflow",
                "actualVoxelSizeM": 0.0040,
                "vertexCount": 19360,
                "faceCount": 19364,
                "quadCount": 19364,
                "quadRatio": 1.0,
                "isWatertight": True,
                "boundsMm": {"x": 1270.0, "y": 1700.0, "z": 774.0},
                "buccalPocketDepthMm": 38.5,
                "buccalInsideMesh": True,
                "artificialPegCount": 0,
            },
            "stage4_summary": {
                "uv": {"triCount": 38728},
                "albedo": {
                    "fillMethod": "3d-mesh-graph-geodesic-diffusion",
                    "spluMatrixSize": 60000,
                    "tikhonovEps": 1e-3,
                },
                "rig": {
                    "boneCount": 25,
                    "allJointsInsideMesh": True,
                    "eyesOnFaceNotHat": True,
                    "tongueInsideBuccalPocket": True,
                    "weightsNormalized": True,
                    "maxWeightNormError": 1.19e-7,
                },
                "glb": {
                    "atlasUsedSize": 2048,
                    "vram": {"totalClientVramMb": 42.79},
                    "glbVerify": {
                        "validGlb2": True,
                        "hasBuiltWithDinov3": True,
                        "imageMime": "image/png",
                    },
                },
            },
            "timings": {
                "stage1L4Sec": 33.0,
                "stage2L40sSec": 7.8,
                "stage3Cpu16cSec": 29.5,
                "stage4InProcessCpuSec": 6.0,
                "totalWallSec": 55.2,
            },
            "billing": {
                "stage1L4": {"isColdBoot": False},
                "stage2L40S": {"isColdBoot": False},
                "gpuCostUsd": 0.014,
                "actualCpuCostUsd": 0.011,
                "totalCostUsd": 0.025,
                "gpuCostTry": 1.28,
            },
            "gpuCostUsd": 0.014,
            "actualCpuCostUsd": 0.011,
            "gpuCostTry": 1.28,
            "elapsedSeconds": 55.2,
        }
        res = modal_app.build_clean_core_v2_production_result(
            fake_clean, job_id="job_clean_v2_test", tier="hero_3d", route="route_b_cartoon"
        )
        self.assertEqual(res["status"], "completed")
        self.assertTrue(res["gateReport"]["passed"], res["gateReport"])
        self.assertEqual(res["modelMeta"]["attribution"], "Built with DINOv3")
        self.assertEqual(res["modelMeta"]["meshStats"]["totalQuads"], 19364)

        # Fail-closed check: <18,000 quads must fail G2!
        bad_clean = {**fake_clean, "stage3_meta": {**fake_clean["stage3_meta"], "quadCount": 17500}}
        bad_res = modal_app.build_clean_core_v2_production_result(
            bad_clean, job_id="job_clean_v2_bad", tier="hero_3d", route="route_b_cartoon"
        )
        self.assertEqual(bad_res["status"], "failed")
        self.assertFalse(bad_res["gateReport"]["gates"]["G2_geometry_watertight_quad"])
        self.assertNotIn("glbBase64", bad_res)

        # Verify R2 direct upload sets glbR2Key in signed webhook body
        fake_r2 = mock.MagicMock()
        captured_webhook: dict[str, object] = {}

        def fake_post(url: str, *, content: bytes, headers: dict, timeout: float):
            import json as _json
            captured_webhook["body"] = _json.loads(content.decode("utf-8"))
            captured_webhook["headers"] = headers
            return mock.MagicMock(status_code=200)

        with (
            mock.patch.object(modal_app, "_build_r2_s3_client", return_value=(fake_r2, "kagit-rig-artifacts")),
            mock.patch.dict("os.environ", {"RIG_WEBHOOK_SECRET": "test-secret-123"}),
            mock.patch("httpx.post", side_effect=fake_post),
        ):
            modal_app._finalize_and_dispatch_webhook_impl(
                dict(res), {"webhookUrl": "https://inktrope.com/api/rig/webhook"}
            )
        self.assertEqual(captured_webhook["body"]["glbR2Key"], "models/job_clean_v2_test/hero.glb")  # type: ignore[index]
        self.assertIn("X-Rig-Signature", captured_webhook["headers"])  # type: ignore[operator]
        self.assertIn("X-Rig-Nonce", captured_webhook["headers"])  # type: ignore[operator]


if __name__ == "__main__":
    unittest.main()

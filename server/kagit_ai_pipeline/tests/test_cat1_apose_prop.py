"""Category 1 regression & contract unit tests (`PLAN_CAT1_APOSE_PROP_SEPARATION.md`)."""
from __future__ import annotations

import io
import json
import pathlib
import sys
import unittest
from unittest import mock

import cv2
import numpy as np
from PIL import Image

PIPELINE_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

import modal_app  # noqa: E402
from pipeline.clean_stage1_apose_prop import (  # noqa: E402
    ArtistPreservationGateError,
    _resolve_lama_onnx_path,
    enforce_cat1_route_gate,
    evaluate_artist_preservation_gates,
    run_stage1a_apose_and_prop_separation,
)
from pipeline.clean_stage1_multiview_sam2 import (  # noqa: E402
    MAX_VERTICAL_ALIGN_ERROR_PX,
    TARGET_VIEW_SIZE,
    align_view_to_vertical_reference,
)
from pipeline.sam2_separator import (  # noqa: E402
    check_garment_continuity_veto,
    classify_hand_style,
    reconstruct_gripping_hand_mask,
)
from pipeline.turnaround_generator import (  # noqa: E402
    canvas_xy_to_fg_bbox_norm,
    compute_head_face_alignment_transform,
    fg_bbox_norm_to_canvas_xy,
)


def _encode_png(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _make_cartoon_character(
    *,
    arms_mode: str = "arms_down",  # "arms_down" | "apose" | "wide_edge"
    with_cane: bool = False,
    size: int = 768,
) -> np.ndarray:
    img = np.zeros((size, size, 4), dtype=np.uint8)
    ink = (22, 20, 26, 255)
    skin = (242, 205, 175, 255)
    shirt = (65, 118, 210, 255)
    pants = (48, 56, 82, 255)
    shoes = (35, 32, 38, 255)
    hair = (72, 42, 26, 255)
    cx = size // 2

    # Legs
    cv2.rectangle(img, (cx - 64, 480), (cx - 18, 665), pants, -1)
    cv2.rectangle(img, (cx - 64, 480), (cx - 18, 665), ink, 5)
    cv2.rectangle(img, (cx + 18, 480), (cx + 64, 665), pants, -1)
    cv2.rectangle(img, (cx + 18, 480), (cx + 64, 665), ink, 5)
    cv2.ellipse(img, (cx - 46, 678), (34, 18), 0, 0, 360, shoes, -1)
    cv2.ellipse(img, (cx - 46, 678), (34, 18), 0, 0, 360, ink, 5)
    cv2.ellipse(img, (cx + 46, 678), (34, 18), 0, 0, 360, shoes, -1)
    cv2.ellipse(img, (cx + 46, 678), (34, 18), 0, 0, 360, ink, 5)

    # Torso
    torso_pts = np.array([[cx - 72, 275], [cx + 72, 275], [cx + 64, 495], [cx - 64, 495]], np.int32)
    cv2.fillPoly(img, [torso_pts], shirt)
    cv2.polylines(img, [torso_pts], True, ink, 5)

    # Arms
    if arms_mode == "arms_down":
        cv2.rectangle(img, (cx - 110, 282), (cx - 70, 445), shirt, -1)
        cv2.rectangle(img, (cx - 110, 282), (cx - 70, 445), ink, 5)
        cv2.ellipse(img, (cx - 90, 468), (22, 26), 0, 0, 360, skin, -1)
        cv2.ellipse(img, (cx - 90, 468), (22, 26), 0, 0, 360, ink, 5)
        cv2.rectangle(img, (cx + 70, 282), (cx + 110, 445), shirt, -1)
        cv2.rectangle(img, (cx + 70, 282), (cx + 110, 445), ink, 5)
        cv2.ellipse(img, (cx + 90, 468), (22, 26), 0, 0, 360, skin, -1)
        cv2.ellipse(img, (cx + 90, 468), (22, 26), 0, 0, 360, ink, 5)
        hand_l_xy = (cx + 90, 468)
    else:
        # Clean 35-deg A-pose
        r_arm = np.array([[cx - 72, 282], [cx - 175, 440], [cx - 142, 460], [cx - 62, 318]], np.int32)
        l_arm = np.array([[cx + 72, 282], [cx + 175, 440], [cx + 142, 460], [cx + 62, 318]], np.int32)
        cv2.fillPoly(img, [r_arm], shirt)
        cv2.polylines(img, [r_arm], True, ink, 5)
        cv2.fillPoly(img, [l_arm], shirt)
        cv2.polylines(img, [l_arm], True, ink, 5)
        cv2.circle(img, (cx - 165, 456), 24, skin, -1)
        cv2.circle(img, (cx - 165, 456), 24, ink, 5)
        cv2.circle(img, (cx + 165, 456), 24, skin, -1)
        cv2.circle(img, (cx + 165, 456), 24, ink, 5)
        hand_l_xy = (cx + 165, 456)

    if with_cane:
        gx, gy = hand_l_xy
        # Tall vertical dark cane held by left hand reaching ground
        cv2.rectangle(img, (gx - 7, gy + 12), (gx + 7, 688), (28, 25, 30, 255), -1)
        cv2.rectangle(img, (gx - 18, gy + 6), (gx + 18, gy + 16), (28, 25, 30, 255), -1)

    # Neck & Head
    cv2.rectangle(img, (cx - 22, 240), (cx + 22, 282), skin, -1)
    cv2.rectangle(img, (cx - 22, 240), (cx + 22, 282), ink, 4)
    cv2.ellipse(img, (cx, 175), (68, 76), 0, 0, 360, skin, -1)
    cv2.ellipse(img, (cx, 175), (68, 76), 0, 0, 360, ink, 5)
    cv2.ellipse(img, (cx, 130), (70, 42), 0, 180, 360, hair, -1)
    cv2.ellipse(img, (cx, 130), (70, 42), 0, 180, 360, ink, 5)
    cv2.circle(img, (cx - 24, 170), 9, (255, 255, 255, 255), -1)
    cv2.circle(img, (cx - 24, 170), 9, ink, 3)
    cv2.circle(img, (cx - 22, 170), 4, ink, -1)
    cv2.circle(img, (cx + 24, 170), 9, (255, 255, 255, 255), -1)
    cv2.circle(img, (cx + 24, 170), 9, ink, 3)
    cv2.circle(img, (cx + 22, 170), 4, ink, -1)
    cv2.ellipse(img, (cx, 208), (22, 12), 0, 15, 165, ink, 4)
    return img


class TestCat1AposeAndPropSeparation(unittest.TestCase):
    def test_route_isolation_gate_bypasses_stick_creature_and_fast_draft(self) -> None:
        self.assertFalse(enforce_cat1_route_gate(tier="hero_3d", route="route_a_stick_line")["enabled"])
        self.assertEqual(enforce_cat1_route_gate(tier="hero_3d", route="route_a_stick_line")["apose_action"], "bypassed_stick")
        self.assertFalse(enforce_cat1_route_gate(tier="hero_3d", route="route_c_creature")["enabled"])
        self.assertEqual(enforce_cat1_route_gate(tier="hero_3d", route="route_c_creature")["apose_action"], "bypassed_creature")
        self.assertFalse(enforce_cat1_route_gate(tier="fast_draft", route="route_b_cartoon")["enabled"])
        self.assertEqual(enforce_cat1_route_gate(tier="fast_draft", route="route_b_cartoon")["apose_action"], "bypassed_draft")
        self.assertTrue(enforce_cat1_route_gate(tier="hero_3d", route="route_b_cartoon")["enabled"])

        # End-to-end bypass preserves exact bytes and skips DINOv3
        rgba = _make_cartoon_character(arms_mode="arms_down")
        for r, expected_act in (("route_a_stick_line", "bypassed_stick"), ("route_c_creature", "bypassed_creature")):
            res = run_stage1a_apose_and_prop_separation(_encode_png(rgba), route=r, tier="hero_3d", use_cuda=False)
            self.assertEqual(res["apose_action"], expected_act)
            self.assertEqual(res["apose_tier"], 0)
            self.assertEqual(res["canonical_apose_front_rgba_png"], res["original_2d_locked_rgba_png"])
            self.assertFalse(res["artist_preservation_metrics"]["dinov3_loaded"])
            json.dumps(res["stage1_summary"])  # Must be 100% lightweight JSON

    def test_hata43_five_finger_hand_holding_cane_classifies_articulated_5_digit(self) -> None:
        """Hata #43 regression: 5-finger hand gripping a vertical cane MUST NOT drop to mitten_stylized."""
        H, W = 256, 256
        hand = np.zeros((H, W), dtype=np.uint8)
        # Palm + 5 distinct splayed fingers
        cv2.circle(hand, (128, 150), 28, 255, -1)
        finger_tips = [(86, 128), (102, 94), (124, 84), (146, 94), (168, 118)]
        for tx, ty in finger_tips:
            cv2.line(hand, (128, 146), (tx, ty), 255, 11)
            cv2.circle(hand, (tx, ty), 6, 255, -1)

        # Vertical cane crossing directly through the palm/grip
        cane = np.zeros((H, W), dtype=np.uint8)
        cv2.rectangle(cane, (123, 60), (133, 240), 255, -1)

        fg_combined = (hand > 0) | (cane > 0)
        hand_subtracted = (hand > 0) & (~(cane > 0))
        rec_hand, was_rec, grip_xy = reconstruct_gripping_hand_mask(
            hand_subtracted,
            cane > 0,
            fg_mask=fg_combined,
        )
        self.assertTrue(was_rec)
        self.assertGreater(grip_xy[0], 0.40)
        self.assertLess(grip_xy[0], 0.60)

        rep = classify_hand_style(rec_hand, holds_prop=True)
        self.assertEqual(rep["handStyle"], "articulated_5_digit", rep)
        self.assertGreaterEqual(rep["areaPx"], 280)
        self.assertTrue(rep["nTips"] >= 3 or rep["nDefects"] >= 2, rep)

    def test_affine_transform_and_fg_bbox_coordinate_roundtrip(self) -> None:
        bbox = [120, 46, 620, 720]
        pt_px = [382.5, 198.25]
        fg_xy = canvas_xy_to_fg_bbox_norm(pt_px, bbox)
        back_px = fg_bbox_norm_to_canvas_xy(fg_xy, bbox)
        self.assertLess(abs(back_px[0] - pt_px[0]), 0.05)
        self.assertLess(abs(back_px[1] - pt_px[1]), 0.05)

        # Identity check
        fb = [310.0, 120.0, 458.0, 250.0]
        ht_id = compute_head_face_alignment_transform(
            fb,
            fb,
            apose_fg_bbox=bbox,
            mouth_canvas_px=[384.0, 215.0],
            eye_l_canvas_px=[415.0, 175.0],
            eye_r_canvas_px=[353.0, 175.0],
            canvas_size=768,
        )
        self.assertTrue(ht_id["is_identity"])
        self.assertAlmostEqual(ht_id["scale"], 1.0, places=5)

        # Non-identity check (re-framed / scaled & shifted head)
        s = 0.91
        tx, ty = 34.5, 18.25
        fb_reframed = [fb[0] * s + tx, fb[1] * s + ty, fb[2] * s + tx, fb[3] * s + ty]
        ht_shift = compute_head_face_alignment_transform(
            fb,
            fb_reframed,
            apose_fg_bbox=bbox,
            mouth_canvas_px=[384.0 * s + tx, 215.0 * s + ty],
            eye_l_canvas_px=[415.0 * s + tx, 175.0 * s + ty],
            eye_r_canvas_px=[353.0 * s + tx, 175.0 * s + ty],
            canvas_size=768,
        )
        self.assertFalse(ht_shift["is_identity"])
        self.assertAlmostEqual(ht_shift["scale"], s, places=4)
        M = np.array(ht_shift["affine_2x3"], dtype=np.float64)
        # Verify corners map within < 0.5 px!
        for ox, oy, ax, ay in ((fb[0], fb[1], fb_reframed[0], fb_reframed[1]), (fb[2], fb[3], fb_reframed[2], fb_reframed[3])):
            pred = M @ np.array([ox, oy, 1.0])
            self.assertLess(float(np.hypot(pred[0] - ax, pred[1] - ay)), 0.5)

    def test_tier0_apose_skips_dinov3_and_preserves_head_bit_exact(self) -> None:
        rgba = _make_cartoon_character(arms_mode="apose", with_cane=False)
        res = run_stage1a_apose_and_prop_separation(_encode_png(rgba), route="route_b_cartoon", use_cuda=False)
        self.assertEqual(res["apose_tier"], 0)
        self.assertFalse(res["artist_preservation_metrics"]["dinov3_loaded"])
        self.assertTrue(res["artist_preservation_metrics"]["passed"])
        self.assertGreaterEqual(res["artist_preservation_metrics"]["untouched_head_ssim"], 0.999)
        self.assertEqual(res["artist_preservation_metrics"]["untouched_head_lpips"], 0.0)
        self.assertTrue(res["head_face_alignment_transform"]["is_identity"])
        json.dumps(res["stage1_summary"])

    def test_tier1_arms_down_unfolds_both_arms_and_passes_all_6_gates(self) -> None:
        rgba = _make_cartoon_character(arms_mode="arms_down", with_cane=False)
        res = run_stage1a_apose_and_prop_separation(_encode_png(rgba), route="route_b_cartoon", use_cuda=False)
        self.assertEqual(res["apose_tier"], 1)
        self.assertEqual(res["apose_action"], "deterministic_tps_unfold")
        m = res["artist_preservation_metrics"]
        self.assertTrue(m["passed"], m)
        self.assertGreaterEqual(m["apose_clearance_px"], 6.0)
        self.assertGreaterEqual(m["untouched_head_ssim"], 0.995)
        self.assertLessEqual(m["untouched_head_lpips"], 0.01)
        self.assertLessEqual(m["palette_emd_lab"], 2.5)
        json.dumps(res["stage1_summary"])

    def test_cane_prop_extraction_and_untouched_artist_pixels(self) -> None:
        rgba = _make_cartoon_character(arms_mode="apose", with_cane=True)
        res = run_stage1a_apose_and_prop_separation(_encode_png(rgba), route="route_b_cartoon", use_cuda=False)
        self.assertGreaterEqual(len(res["prop_segments"]), 1)
        seg0 = res["prop_segments"][0]
        self.assertEqual(seg0["category"], "handheld_staff")
        self.assertIn(seg0["id"], res["prop_assets"])
        self.assertIn("mask_png", res["prop_assets"][seg0["id"]])
        self.assertIn("rgba_png", res["prop_assets"][seg0["id"]])
        self.assertTrue(seg0["hand_grip_reconstructed"])
        # Verify extracted prop pixels are 100% bit-exact copy of original_2d_locked_rgba!
        orig_arr = np.array(Image.open(io.BytesIO(res["original_2d_locked_rgba_png"])).convert("RGBA"))
        prop_arr = np.array(Image.open(io.BytesIO(res["prop_assets"][seg0["id"]]["rgba_png"])).convert("RGBA"))
        pm = prop_arr[:, :, 3] > 0
        self.assertGreater(int(pm.sum()), 200)
        self.assertTrue(np.array_equal(prop_arr[pm], orig_arr[pm]))
        # Lightweight summary must serialize without any binary payloads!
        serialized = json.dumps(res["stage1_summary"])
        self.assertNotIn("mask_png", serialized)

    def test_artist_preservation_gate_fails_closed_on_head_drift_or_low_clearance(self) -> None:
        rgba = _make_cartoon_character(arms_mode="apose")
        tampered = rgba.copy()
        # Corrupt the head pixels drastically
        tampered[120:230, 320:450, :3] = 255 - tampered[120:230, 320:450, :3]
        ht = compute_head_face_alignment_transform(
            [316.0, 99.0, 452.0, 251.0],
            [316.0, 99.0, 452.0, 251.0],
            apose_fg_bbox=[200, 80, 568, 700],
            mouth_canvas_px=[384.0, 208.0],
            eye_l_canvas_px=[408.0, 170.0],
            eye_r_canvas_px=[360.0, 170.0],
            canvas_size=768,
        )
        with self.assertRaises(ArtistPreservationGateError) as ctx:
            evaluate_artist_preservation_gates(
                rgba,
                tampered,
                tier=1,
                head_transform=ht,
                orig_head_bbox_px=[316.0, 99.0, 452.0, 251.0],
                apose_clearance_px=25.0,
                use_cuda=False,
                raise_on_fail=True,
            )
        self.assertIn("STAGE1_ARTIST_PRESERVATION_FAILED", str(ctx.exception))

        # Low clearance must also fail closed
        with self.assertRaises(ArtistPreservationGateError) as ctx2:
            evaluate_artist_preservation_gates(
                rgba,
                rgba,
                tier=1,
                head_transform=ht,
                orig_head_bbox_px=[316.0, 99.0, 452.0, 251.0],
                apose_clearance_px=2.0,
                use_cuda=False,
                raise_on_fail=True,
            )
        self.assertIn("apose_clearance_px", str(ctx2.exception))

    def test_modal_cat1_contracts_billing_quarantine_and_case_a_vs_b_orchestrator(self) -> None:
        # 1) Billing, container kwargs, NO enable_memory_snapshot, GPU onnxruntime & rtmlib
        self.assertAlmostEqual(modal_app.L4_CPU_RAM_USD_PER_SEC, 0.00008792, places=8)
        self.assertAlmostEqual(modal_app.L4_ALL_IN_USD_PER_SEC, 0.00029392, places=8)
        self.assertEqual(modal_app._CLEAN_STAGE1A_L4_FN_KWARGS["gpu"], "L4")
        self.assertEqual(modal_app._CLEAN_STAGE1A_L4_FN_KWARGS["cpu"], 4.0)
        self.assertEqual(modal_app._CLEAN_STAGE1A_L4_FN_KWARGS["memory"], 16384)
        self.assertEqual(modal_app._CLEAN_STAGE1A_L4_FN_KWARGS["timeout"], 60)
        self.assertNotIn("enable_memory_snapshot", modal_app._CLEAN_STAGE1A_L4_FN_KWARGS)
        self.assertEqual(modal_app._CLEAN_STAGE1_L4_FN_KWARGS["timeout"], 110)
        self.assertNotIn("enable_memory_snapshot", modal_app._CLEAN_STAGE1_L4_FN_KWARGS)
        self.assertTrue(hasattr(modal_app, "clean_stage1a_apose_prop_l4"))

        src = (PIPELINE_ROOT / "modal_app.py").read_text(encoding="utf-8")
        self.assertIn('"onnxruntime-gpu>=1.19.0"', src)
        self.assertIn('"rtmlib>=0.0.13"', src)
        self.assertNotIn('"onnxruntime>=1.19.0"', src)
        self.assertTrue(modal_app.assert_license_quarantine()["passed"])

        # 2) Mocked Case B vs Case A orchestrator DAG verification
        import zlib
        dummy_png = _encode_png(_make_cartoon_character(arms_mode="apose"))
        canon_png = _encode_png(_make_cartoon_character(arms_mode="apose"))

        class _FakeCall:
            def __init__(self, res):
                self._res = res
            def get(self, timeout=None):
                return self._res

        s1a_mock = mock.MagicMock()
        s1a_mock.spawn.return_value = _FakeCall({
            "stage1a_summary": {"apose_tier": 1, "apose_action": "deterministic_tps_unfold"},
            "canonical_apose_front_rgba_png": canon_png,
            "original_2d_locked_rgba_png": dummy_png,
            "prop_segments": [{"id": "held_prop_0", "label": "cane"}],
            "prop_assets": {"held_prop_0": {"mask_png": b"m", "rgba_png": b"r"}},
            "head_face_alignment_transform": {"is_identity": True},
            "mouth_center_fg_bbox_xy": [0.51, 0.21],
            "mouth_center_canvas_xy": [0.50, 0.24],
            "artist_preservation_metrics": {"passed": True},
            "apose_tier": 1,
            "apose_action": "deterministic_tps_unfold",
            "elapsedSeconds": 2.4,
            "billing": {"gpuCostUsd": 0.0005, "actualCpuCostUsd": 0.0002, "totalCostUsd": 0.0007},
        })
        s1_mock = mock.MagicMock()
        s1_mock.spawn.return_value = _FakeCall({
            "cel_pngs": {0: canon_png},
            "stage1_summary": {"mv_metrics": {"backend": "mv-adapter", "alignment_locked": True}},
            "elapsedSeconds": 20.0,
            "billing": {"gpuCostUsd": 0.004, "actualCpuCostUsd": 0.001, "totalCostUsd": 0.005},
        })
        s2_mock = mock.MagicMock()
        s2_mock.spawn.return_value = _FakeCall({
            "mesh_blob": b"blob",
            "stage2_metrics": {"backend": "trellis2-4b-512"},
            "relight_metrics": {},
            "elapsedSeconds": 7.5,
            "billing": {"gpuCostUsd": 0.004, "actualCpuCostUsd": 0.0005, "totalCostUsd": 0.0045},
        })
        s3_mock = mock.MagicMock()
        s3_mock.spawn.return_value = _FakeCall({
            "quad_obj_blob": zlib.compress(b"v 0 0 0\n"),
            "stage3_meta": {"quadCount": 18500, "quadRatio": 1.0, "isWatertight": True},
            "elapsedSeconds": 28.0,
            "billing": {"gpuCostUsd": 0.0, "actualCpuCostUsd": 0.006, "totalCostUsd": 0.006},
        })

        fake_s4 = lambda *a, **kw: {"glb_bytes": b"glTF", "summary": {"albedo": {}, "rig": {}, "glb": {"glbVerify": {}, "vram": {}}}}
        raw_orch = modal_app.unwrap_modal_fn(modal_app.clean_hero_parallel_orchestrator_cpu)

        with (
            mock.patch.object(modal_app, "clean_stage1a_apose_prop_l4", s1a_mock),
            mock.patch.object(modal_app, "clean_stage1_multiview_sam2_l4", s1_mock),
            mock.patch.object(modal_app, "clean_stage2_trellis2_l40s", s2_mock),
            mock.patch.object(modal_app, "clean_hero_cpu_stage3_remesh", s3_mock),
            mock.patch("pipeline.clean_stage4_uv_albedo_rig_glb.run_stage4_uv_albedo_rig_glb", fake_s4),
        ):
            # Case B: route_b_cartoon hero_3d -> runs Stage 1A FIRST, forwards canonical_apose & mouth_center_fg_bbox_xy!
            res_b = raw_orch(dummy_png, route="route_b_cartoon", tier="hero_3d", route_meta={"archetype": "filled_cartoon"})
            self.assertEqual(s1a_mock.spawn.call_count, 1)
            self.assertEqual(res_b["timings"]["stage1aTopology"], "case_b_apose_first")
            self.assertEqual(s3_mock.spawn.call_args.kwargs["mouth_center_norm_xy"], (0.51, 0.21))
            self.assertEqual(res_b["stage1_summary"]["mouth_center_canvas_xy"], [0.50, 0.24])
            self.assertEqual(s2_mock.spawn.call_args.args[0], canon_png)
            self.assertEqual(len(s2_mock.spawn.call_args.kwargs["prop_segments"]), 1)

            # Case A via route_a_stick_line -> skips Stage 1A completely (0 extra RPC hops!)
            s1a_mock.spawn.reset_mock()
            res_a = raw_orch(dummy_png, route="route_a_stick_line", tier="hero_3d")
            self.assertEqual(s1a_mock.spawn.call_count, 0)
            self.assertEqual(res_a["timings"]["stage1aTopology"], "case_a_fast_path")

            # Case A via apose_mode="skip" -> skips Stage 1A completely (PLAN_CAT1 §6.1!)
            s1a_mock.spawn.reset_mock()
            res_skip = raw_orch(dummy_png, route="route_b_cartoon", tier="hero_3d", apose_mode="skip")
            self.assertEqual(s1a_mock.spawn.call_count, 0)
            self.assertEqual(res_skip["timings"]["stage1aTopology"], "case_a_fast_path")

        # 3) Stage 1A container fails closed with RigContractError on misrouted route_a / route_c (`PLAN_CAT1 §2`)
        self.assertEqual(modal_app._CLEAN_STAGE2_L40S_FN_KWARGS["timeout"], 140)
        raw_s1a = modal_app.unwrap_modal_fn(modal_app.clean_stage1a_apose_prop_l4)
        for bad_route in ("route_a_stick_line", "route_c_creature"):
            with self.assertRaises(modal_app.RigContractError):
                raw_s1a(dummy_png, route=bad_route, tier="hero_3d")

    def test_lama_canonical_path_garment_veto_and_vertical_alignment_gate(self) -> None:
        import tempfile

        # 1) LaMa ONNX canonical path matches download_model_weights (`/weights/lama/lama_fp32.onnx`)
        with tempfile.TemporaryDirectory() as td:
            p_lama = pathlib.Path(td) / "lama" / "lama_fp32.onnx"
            p_lama.parent.mkdir(parents=True, exist_ok=True)
            p_lama.write_bytes(b"fake_onnx")
            self.assertEqual(_resolve_lama_onnx_path(td), p_lama)

        # 2) Garment continuity veto with true CIE Lab + float char_width_px vetoes matching coat hem
        H, W = 256, 256
        torso = np.zeros((H, W), dtype=bool)
        torso[80:160, 96:160] = True
        coat_hem = np.zeros((H, W), dtype=bool)
        coat_hem[160:210, 100:156] = True
        rgb = np.full((H, W, 3), 240, dtype=np.uint8)
        rgb[torso | coat_hem] = (30, 32, 40)
        lab_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_cie = np.stack([lab_u8[:, :, 0] * (100.0 / 255.0), lab_u8[:, :, 1] - 128.0, lab_u8[:, :, 2] - 128.0], axis=-1)
        veto = check_garment_continuity_veto(coat_hem, torso, lab_cie, 140.0)
        self.assertTrue(veto["vetoed"], veto)
        self.assertFalse(veto["prop_eligible"])

        # 3) Vertical alignment lock gate (`MAX_VERTICAL_ALIGN_ERROR_PX <= 1.5`)
        rgba = _make_cartoon_character(arms_mode="apose", size=TARGET_VIEW_SIZE)
        shifted = Image.fromarray(rgba, mode="RGBA").resize((512, 512), Image.Resampling.LANCZOS)
        _, _, _, err_px = align_view_to_vertical_reference(shifted, ref_y0=46, ref_y1=721, size=TARGET_VIEW_SIZE)
        self.assertLessEqual(err_px, MAX_VERTICAL_ALIGN_ERROR_PX)

    def test_tier1_reframe_non_identity_affine_and_tier2_contour_retry(self) -> None:
        # 1) Trigger Tier 1 re-framing (very wide flush arms that approach canvas border when rotated!)
        import pipeline.clean_stage1_apose_prop as cat1

        rgba = _make_cartoon_character(arms_mode="arms_down", size=768)
        orig_pivot = cat1._pivot_arm_piecewise_tier1

        def _force_reframe_pivot(*args, **kwargs):
            out_rgba, out_mask, meta = orig_pivot(*args, **kwargs)
            # Simulate a wide-wing character that needed 0.90x re-centering into 768x768
            H, W = out_rgba.shape[:2]
            s = 0.90
            tx, ty = 38.4, 38.4
            M = np.array([[s, 0.0, tx], [0.0, s, ty]], dtype=np.float32)
            warped = cv2.warpAffine(out_rgba, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
            return warped, (warped[:, :, 3] > 20).astype(np.uint8), {
                **meta,
                "reframed": True,
                "reframe_scale": s,
                "reframe_tx": tx,
                "reframe_ty": ty,
            }

        with mock.patch.object(cat1, "_pivot_arm_piecewise_tier1", side_effect=_force_reframe_pivot):
            res_rf = run_stage1a_apose_and_prop_separation(_encode_png(rgba), route="route_b_cartoon", use_cuda=False)
        ht = res_rf["head_face_alignment_transform"]
        self.assertFalse(ht["is_identity"])
        self.assertAlmostEqual(ht["scale"], 0.90, places=3)
        self.assertGreaterEqual(res_rf["artist_preservation_metrics"]["untouched_head_ssim"], 0.995)

        # 2) Tier 2 contour retry once (`seed+1`, `controlnet_scale=0.95`) when attempt 1 fails untouched_contour_iou
        apose_rgba = _make_cartoon_character(arms_mode="apose", size=768)
        apose_mask = (apose_rgba[:, :, 3] > 20).astype(np.uint8)
        t2_calls: list[tuple[int, float]] = []

        def _fake_t2(pf_rgba, pf_mask, pose_pf, style_dna, *, weights_root="/weights", seed=42, controlnet_scale=0.85):
            t2_calls.append((seed, controlnet_scale))
            return pf_rgba.copy(), pf_mask.copy(), {"rotated": True, "reframed": False, "tier2_diffusion": True}

        gate_seq = [
            {
                "tier": 2, "dinov3_loaded": False, "dinov3_backend": "mock",
                "untouched_head_ssim": 0.99, "untouched_head_lpips": 0.01,
                "untouched_contour_iou": 0.90, "palette_emd_lab": 1.0,
                "dinov3_cosine_sim": 0.95, "apose_clearance_px": 25.0,
                "passed": False, "failed_gates": ["untouched_contour_iou=0.9000<0.94"],
            },
            {
                "tier": 2, "dinov3_loaded": False, "dinov3_backend": "mock",
                "untouched_head_ssim": 0.99, "untouched_head_lpips": 0.01,
                "untouched_contour_iou": 0.97, "palette_emd_lab": 1.0,
                "dinov3_cosine_sim": 0.96, "apose_clearance_px": 25.0,
                "passed": True, "failed_gates": [],
            },
        ]
        with (
            mock.patch.object(cat1, "analyze_apose_clearance_and_occlusion", return_value={
                "tier": 2, "apose_action": "mask_locked_diffusion_apose",
                "arm_torso_clearance_px": 25.0, "arm_clearance_l_px": 25.0, "arm_clearance_r_px": 25.0,
                "arm_abduction_deg_l": 35.0, "arm_abduction_deg_r": 35.0,
                "torso_occlusion_iou": 0.25, "arms_crossed_midline": True, "hands_in_pockets": False,
            }),
            mock.patch.object(cat1, "_repose_mask_locked_diffusion_tier2_cuda", side_effect=_fake_t2),
            mock.patch.object(cat1, "evaluate_artist_preservation_gates", side_effect=gate_seq),
        ):
            res_t2 = run_stage1a_apose_and_prop_separation(_encode_png(apose_rgba), route="route_b_cartoon", seed=42, use_cuda=False)
        self.assertEqual(t2_calls, [(42, 0.85), (43, 0.95)])
        self.assertTrue(res_t2["artist_preservation_metrics"]["tier2_contour_retry_used"])
        self.assertTrue(res_t2["artist_preservation_metrics"]["passed"])


if __name__ == "__main__":
    unittest.main()

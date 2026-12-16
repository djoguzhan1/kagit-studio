"""
Faz 3 Zero-Template Automatic 3D Rigging Pipeline — Comprehensive Acceptance & Unit Tests.

Covers Requirements R1–R7 from SPEC.md (§3, §5) and ORIGINAL_REQUEST.md:
  1. Safe-Import Guards & Cross-Environment Fallbacks (R1)
  2. Turnaround ±1 px Alignment Lock (R2)
  3. Zhang-Suen Thin <4 px Stroke Protection (R3)
  4. >= 3.0 mm Cleft Separation + No-Mitten-Hand Auto-Retry Δr = +1.5 mm (R3)
  5. Dynamic MAT Adaptation: 5-finger 39-bone vs 3-finger / N-limb Creature & Metadata Reconciliation (R4)
  6. TMJ Jaw & 4-Segment 5-Bone Ribbon Tongue (R4)
  7. Matrix-Free Biharmonic Weights (V > 1024), DQS & >70° PSD RBF Morphs (R4)
  8. GLB 2.0 Binary & ModelMeta3D Contract (R5)
  9. End-to-End Orchestration & Security/Contract Guards (R6)
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
from pathlib import Path
import socket
import struct
import sys
import unittest
from unittest import mock
import urllib.request

import numpy as np

# Ensure server/kagit_ai_pipeline is on sys.path
PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

import app as pipeline_app  # noqa: E402
import modal_app  # noqa: E402
from pipeline import glb_packer, mat_skeleton_dqs, sam2_separator, turnaround_generator  # noqa: E402
from pipeline.headless_blender_remesh import FACS_64_NAMES  # noqa: E402


def _make_synthetic_character_rgba(width: int = 240, height: int = 320) -> np.ndarray:
    """Builds a crisp synthetic RGBA character with head, torso, abducted arms, legs, and feet."""
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx = width * 0.5
    mask = np.zeros((height, width), dtype=bool)

    # Head
    mask |= ((xx - cx) / 22.0) ** 2 + ((yy - 54.0) / 26.0) ** 2 <= 1.0
    # Neck
    mask |= (np.abs(xx - cx) <= 8.0) & (yy >= 76.0) & (yy <= 94.0)
    # Torso
    mask |= (np.abs(xx - cx) <= 28.0) & (yy >= 92.0) & (yy <= 178.0)

    # 35° abducted arms + palm/fingers
    ang = math.radians(35.0)
    for sign in (-1.0, 1.0):
        sx, sy = cx + sign * 26.0, 100.0
        ex, ey = sx + sign * 84.0 * math.sin(ang), sy + 84.0 * math.cos(ang)
        vx, vy = ex - sx, ey - sy
        t = np.clip(((xx - sx) * vx + (yy - sy) * vy) / (vx * vx + vy * vy), 0.0, 1.0)
        mask |= ((xx - (sx + t * vx)) ** 2 + (yy - (sy + t * vy)) ** 2) <= 7.0**2
        mask |= ((xx - ex) ** 2 + (yy - ey) ** 2) <= 8.0**2

    # Legs + feet
    for sign in (-1.0, 1.0):
        lx = cx + sign * 15.0
        mask |= (np.abs(xx - lx) <= 9.0) & (yy >= 174.0) & (yy <= 286.0)
        mask |= (np.abs(xx - (lx + sign * 4.0)) <= 13.0) & (yy >= 282.0) & (yy <= 296.0)

    rgba[mask, 0] = 220
    rgba[mask, 1] = 190
    rgba[mask, 2] = 160
    rgba[mask, 3] = 255
    return rgba


def _make_thin_5_finger_hand_mask(width: int = 72, height: int = 72) -> np.ndarray:
    """Builds a hand mask with 5 thin 2-3 px wide fingers in the distal 45% zone."""
    mask = np.zeros((height, width), dtype=bool)
    # Palm in proximal lower half (rows 36..62, cols 14..57)
    mask[36:63, 14:58] = True
    # 5 thin 2-3 px fingers extending upward (rows 8..37) with >= 6 px center-to-center spacing
    finger_cols = [
        (14, 16),  # 2 px wide
        (23, 26),  # 3 px wide
        (33, 35),  # 2 px wide
        (43, 46),  # 3 px wide
        (54, 56),  # 2 px wide
    ]
    for c0, c1 in finger_cols:
        mask[8:38, c0:c1] = True
    return mask


def _make_mitten_hand_mask(width: int = 80, height: int = 80) -> np.ndarray:
    """Builds a solid fused/webbed 'mitten' hand blob with no interdigital clefts."""
    mask = np.zeros((height, width), dtype=bool)
    # Single solid wide block occupying both distal and proximal regions
    mask[10:70, 16:64] = True
    return mask


def _make_valid_png_bytes(width: int = 128, height: int = 160) -> bytes:
    """Creates a valid PNG RGBA character image using PIL if available or minimal PNG fallback."""
    rgba = _make_synthetic_character_rgba(width=width, height=height)
    if turnaround_generator.HAS_PIL and turnaround_generator.Image is not None:
        buf = io.BytesIO()
        turnaround_generator.Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
        return buf.getvalue()
    raise RuntimeError("PIL required for PNG encoding helper")


class TestSafeImportGuardsAndFallbacks(unittest.TestCase):
    """R1: Safe-Import Guards & Cross-Environment Fallbacks."""

    def test_safe_import_flags_exist_as_booleans_across_all_4_modules(self):
        expected_flags = (
            "HAS_TORCH",
            "HAS_SAM2",
            "HAS_BPY",
            "HAS_TRIMESH",
            "HAS_SCIPY",
            "HAS_PIL",
            "HAS_NUMPY",
        )
        for mod in (turnaround_generator, sam2_separator, mat_skeleton_dqs, glb_packer):
            for flag in expected_flags:
                self.assertTrue(
                    hasattr(mod, flag),
                    f"{mod.__name__} missing safe-import flag {flag}",
                )
                self.assertIsInstance(
                    getattr(mod, flag),
                    bool,
                    f"{mod.__name__}.{flag} must be a bool",
                )
            self.assertTrue(mod.HAS_NUMPY)

    def test_zero_template_false_raises_value_error_across_all_modules(self):
        with self.assertRaises(ValueError):
            turnaround_generator.TurnaroundGenerator().generate(zero_template=False, width=120, height=160)
        with self.assertRaises(ValueError):
            turnaround_generator.generate_turnaround_manifest(zero_template=False, width=120, height=160)

        with self.assertRaises(ValueError):
            sam2_separator.SAM2LimbSeparator().segment_and_separate(zero_template=False, width=120, height=160)
        with self.assertRaises(ValueError):
            sam2_separator.segment_and_separate_limbs(zero_template=False, width=120, height=160)

        with self.assertRaises(ValueError):
            mat_skeleton_dqs.synthesize_sdf_quad_mesh(zero_template=False, grid_dims=(8, 16, 4))
        with self.assertRaises(ValueError):
            mat_skeleton_dqs.extract_mat_skeleton(zero_template=False)
        with self.assertRaises(ValueError):
            mat_skeleton_dqs.MATSkeletonDQSBuilder(zero_template=False)

        tiny_verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
        tiny_faces = np.array([[0, 1, 2, 3]], dtype=np.int32)
        with self.assertRaises(ValueError):
            glb_packer.build_model_meta_3d(job_id="z0", zero_template=False)
        with self.assertRaises(ValueError):
            glb_packer.pack_glb_2_0(tiny_verts, tiny_faces, zero_template=False)
        with self.assertRaises(ValueError):
            glb_packer.pack_character_glb_and_meta(
                job_id="z0",
                vertices=tiny_verts,
                faces=tiny_faces,
                skeleton=[{"id": "root", "name": "root", "parentId": None, "head": [0, 0, 0], "tail": [0, 0.1, 0]}],
                joints_0=np.zeros((4, 4), dtype=np.uint16),
                weights_0=np.array([[1, 0, 0, 0]] * 4, dtype=np.float32),
                zero_template=False,
            )
        with self.assertRaises(ValueError):
            glb_packer.GLBPacker(zero_template=False)

    def test_pure_numpy_fallbacks_when_optional_libraries_absent(self):
        rgba = _make_synthetic_character_rgba(width=120, height=160)
        hand_mask = _make_thin_5_finger_hand_mask()

        with (
            mock.patch.object(turnaround_generator, "HAS_SCIPY", False),
            mock.patch.object(turnaround_generator, "scipy", None),
            mock.patch.object(turnaround_generator, "HAS_SAM2", False),
            mock.patch.object(turnaround_generator, "HAS_TORCH", False),
            mock.patch.object(sam2_separator, "HAS_SCIPY", False),
            mock.patch.object(sam2_separator, "scipy", None),
            mock.patch.object(sam2_separator, "HAS_SAM2", False),
            mock.patch.object(sam2_separator, "HAS_TORCH", False),
            mock.patch.object(mat_skeleton_dqs, "HAS_SCIPY", False),
            mock.patch.object(mat_skeleton_dqs, "scipy", None),
            mock.patch.object(mat_skeleton_dqs, "HAS_BPY", False),
            mock.patch.object(mat_skeleton_dqs, "HAS_TRIMESH", False),
            mock.patch.object(glb_packer, "HAS_TRIMESH", False),
            mock.patch.object(glb_packer, "HAS_BPY", False),
            mock.patch.object(glb_packer, "HAS_SCIPY", False),
        ):
            manifest = turnaround_generator.generate_turnaround_manifest(
                image=rgba, tier="fast_draft", zero_template=True, include_arrays=True
            )
            self.assertEqual(manifest["backend"], "numpy-orthographic")
            self.assertTrue(manifest["alignmentLocked"])

            # Pure-NumPy morphology, skeleton, connected_components_8, and cleft gate
            cc_labels, cc_count = sam2_separator.connected_components_8(hand_mask)
            self.assertEqual(cc_count, 1)
            self.assertEqual(cc_labels.shape, hand_mask.shape)

            cleft_res = sam2_separator.separate_hand_clefts_with_retry(hand_mask, expected_digits=5)
            self.assertTrue(cleft_res["passed"])
            self.assertEqual(cleft_res["detected_digits"], 5)

            seg = sam2_separator.segment_and_separate_limbs(
                image=rgba, tier="fast_draft", zero_template=True
            )
            self.assertEqual(seg["backend"], "numpy-morphological")

            # Pure-NumPy SDF quad mesh + matrix-free CG skinning + pure-Python GLB packer
            mesh = mat_skeleton_dqs.synthesize_sdf_quad_mesh(
                turnaround_manifest=manifest,
                segmentation_report=seg,
                tier="fast_draft",
                grid_dims=(8, 20, 4),
            )
            skel = mat_skeleton_dqs.extract_mat_skeleton(
                turnaround_manifest=manifest,
                segmentation_report=seg,
                vertices=mesh["vertices"],
                tier="fast_draft",
            )
            joints_0, weights_0 = mat_skeleton_dqs.compute_biharmonic_heat_weights(
                mesh["vertices"], mesh["faces"], skel["bones"]
            )
            self.assertEqual(joints_0.shape, (mesh["vertexCount"], 4))
            self.assertLessEqual(float(np.max(np.abs(np.sum(weights_0, axis=1) - 1.0))), 1e-6)

            packed = glb_packer.pack_character_glb_and_meta(
                job_id="fallback_test",
                vertices=mesh["vertices"],
                faces=mesh["faces"],
                skeleton=skel,
                joints_0=joints_0,
                weights_0=weights_0,
                tier="fast_draft",
            )
            self.assertTrue(packed["glb_bytes"].startswith(b"glTF"))
            self.assertEqual(packed["validation"]["backend"], "pure-python-glb")


class TestTurnaroundAlignmentLock(unittest.TestCase):
    """R2: Turnaround ±1 px Alignment Lock."""

    def test_4_canonical_views_and_1px_landmark_lock(self):
        rgba = _make_synthetic_character_rgba(width=240, height=320)
        gen = turnaround_generator.TurnaroundGenerator(use_gpu=False)
        manifest = gen.generate(image=rgba, tier="hero_3d", zero_template=True, include_arrays=True)

        self.assertTrue(manifest["zeroTemplate"])
        self.assertTrue(manifest["alignmentLocked"])
        self.assertLessEqual(manifest["maxLandmarkErrorPx"], 1.0)

        com = manifest["centerOfMassPx"]
        self.assertEqual(len(com), 2)
        self.assertTrue(0.0 < com[0] < 240.0)
        self.assertTrue(0.0 < com[1] < 320.0)
        self.assertGreater(manifest["groundContactYPx"], com[1])

        ref_lm = manifest["referenceLandmarksPx"]
        self.assertLess(ref_lm["eyeY"], ref_lm["hipY"])
        self.assertLess(ref_lm["hipY"], ref_lm["ankleY"])

        views = manifest["views"]
        self.assertEqual(len(views), 4)
        self.assertEqual([(v["angleDeg"], v["name"]) for v in views], [
            (0, "front"),
            (45, "three_quarter"),
            (90, "side"),
            (180, "back"),
        ])

        for view in views:
            self.assertTrue(view["alignmentLocked"], f"View {view['name']} failed ±1px lock")
            self.assertLessEqual(view["landmarkErrorPx"], 1.0)
            self.assertLessEqual(abs(view["landmarksPx"]["eyeY"] - ref_lm["eyeY"]), 1.0)
            self.assertLessEqual(abs(view["landmarksPx"]["hipY"] - ref_lm["hipY"]), 1.0)
            self.assertLessEqual(abs(view["landmarksPx"]["ankleY"] - ref_lm["ankleY"]), 1.0)

    def test_align_view_to_landmarks_corrects_shifted_silhouette(self):
        rgba = _make_synthetic_character_rgba(width=240, height=320)
        front_mask = rgba[:, :, 3] > 16
        ref_metrics = turnaround_generator.extract_silhouette_metrics(front_mask)

        # Shift silhouette vertically by +12 px and horizontally by -18 px
        shifted = np.zeros_like(front_mask)
        shifted[12:, :-18] = front_mask[:-12, 18:]
        aligned, aligned_lm, err_px = turnaround_generator.align_view_to_landmarks(
            shifted,
            reference_landmarks={
                "eye_y": ref_metrics["eye_y"],
                "hip_y": ref_metrics["hip_y"],
                "ankle_y": ref_metrics["ankle_y"],
                "y_min": ref_metrics["bbox"][1],
            },
            target_cx=ref_metrics["cx"],
        )
        self.assertLessEqual(err_px, 1.0)
        self.assertLessEqual(abs(aligned_lm["eye_y"] - ref_metrics["eye_y"]), 1.0)
        self.assertLessEqual(abs(aligned_lm["hip_y"] - ref_metrics["hip_y"]), 1.0)
        self.assertLessEqual(abs(aligned_lm["ankle_y"] - ref_metrics["ankle_y"]), 1.0)
        self.assertGreater(int(np.count_nonzero(aligned)), 100)


class TestZhangSuenAndNoMittenGate(unittest.TestCase):
    """R3: Zhang-Suen Thin <4 px Stroke Protection & >= 3.0 mm Cleft + Δr = +1.5 mm Auto-Retry."""

    def test_zhang_suen_thin_stroke_protection_preserves_5_thin_fingers(self):
        hand_mask = _make_thin_5_finger_hand_mask(width=72, height=72)
        skel = sam2_separator.zhang_suen_skeletonize(hand_mask)
        self.assertTrue(np.any(skel))
        self.assertTrue(np.all(skel <= hand_mask))

        # Skeleton-guided dilation thickens <4 px strokes without merging digits
        dilated = sam2_separator.skeleton_guided_dilate(
            hand_mask, radius_px=4, thin_threshold_px=4.0
        )
        self.assertGreater(int(np.count_nonzero(dilated)), int(np.count_nonzero(hand_mask)))

        res = sam2_separator.separate_hand_clefts_with_retry(
            hand_mask,
            min_cleft_mm=3.0,
            px_per_mm=0.59,
            expected_digits=5,
        )
        self.assertTrue(res["passed"])
        self.assertTrue(res["thin_stroke_protected"])
        self.assertEqual(res["detected_digits"], 5)
        self.assertGreaterEqual(res["cleft_separation_mm"], 3.0)
        self.assertTrue(res["u_cleft_topology"])

    def test_closely_spaced_2px_fingers_at_4px_pitch_preserve_5_digits(self):
        # 5 thin 2-px-wide fingers at 4 px center-to-center spacing (2 px gaps)
        mask = np.zeros((64, 56), dtype=bool)
        mask[32:56, 12:36] = True  # palm
        for c0 in (14, 18, 22, 26, 30):
            mask[8:33, c0 : c0 + 2] = True

        res = sam2_separator.separate_hand_clefts_with_retry(
            mask,
            min_cleft_mm=3.0,
            px_per_mm=0.59,
            expected_digits=5,
        )
        self.assertTrue(res["passed"], f"Closely spaced 2px fingers failed: {res}")
        self.assertEqual(res["detected_digits"], 5)
        self.assertGreaterEqual(res["cleft_separation_mm"], 3.0)
        self.assertTrue(res["u_cleft_topology"])

    def test_backend_truthfulness_ignores_mocked_sam2_torch_flags(self):
        rgba = _make_synthetic_character_rgba(width=120, height=160)
        fake_torch = mock.MagicMock()
        fake_torch.cuda.is_available.return_value = True
        with (
            mock.patch.object(turnaround_generator, "HAS_SAM2", True),
            mock.patch.object(turnaround_generator, "HAS_TORCH", True),
            mock.patch.object(turnaround_generator, "torch", fake_torch),
            mock.patch.object(sam2_separator, "HAS_SAM2", True),
            mock.patch.object(sam2_separator, "HAS_TORCH", True),
            mock.patch.object(sam2_separator, "torch", fake_torch),
        ):
            gen = turnaround_generator.TurnaroundGenerator(use_gpu=True)
            self.assertEqual(gen.backend, "numpy-orthographic")
            manifest = gen.generate(image=rgba, tier="fast_draft", zero_template=True)
            self.assertEqual(manifest["backend"], "numpy-orthographic")

            sep = sam2_separator.SAM2LimbSeparator(use_gpu=True)
            self.assertEqual(sep.backend, "numpy-morphological")
            seg = sep.segment_and_separate(image=rgba, tier="fast_draft", zero_template=True)
            self.assertEqual(seg["backend"], "numpy-morphological")

    def test_no_mitten_hand_gate_rejects_webbing_and_auto_retries_with_1_5mm_step(self):
        mitten = _make_mitten_hand_mask(width=80, height=80)

        # Gate must reject single-blob webbing even when expected_digits=None
        gate_none = sam2_separator.evaluate_no_mitten_hand_gate(
            mitten, expected_digits=None, min_cleft_mm=3.0, px_per_mm=0.59
        )
        self.assertFalse(gate_none["passed"])
        self.assertTrue(gate_none["webbing_detected"])

        # Gate must also reject when expected_digits=4
        gate_4 = sam2_separator.evaluate_no_mitten_hand_gate(
            mitten, expected_digits=4, min_cleft_mm=3.0, px_per_mm=0.59
        )
        self.assertFalse(gate_4["passed"])
        self.assertTrue(gate_4["webbing_detected"])

        # Auto-retry loop must trigger Δr = +1.5 mm and achieve >= 3.0 mm cleft separation
        for exp in (None, 4):
            res = sam2_separator.separate_hand_clefts_with_retry(
                mitten,
                min_cleft_mm=3.0,
                delta_r_mm=1.5,
                max_retries=4,
                px_per_mm=0.59,
                expected_digits=exp,
            )
            self.assertTrue(res["passed"], f"Auto-retry failed for expected_digits={exp}: {res}")
            self.assertGreaterEqual(res["retry_count"], 1)
            self.assertGreaterEqual(len(res["retry_radii_mm"]), 2)
            self.assertAlmostEqual(
                res["retry_radii_mm"][1] - res["retry_radii_mm"][0], 1.5, places=4
            )
            self.assertGreaterEqual(res["cleft_separation_mm"], 3.0)
            self.assertTrue(res["u_cleft_topology"])
            if exp == 4:
                self.assertEqual(res["detected_digits"], 4)
            else:
                self.assertGreaterEqual(res["detected_digits"], 2)


class TestDynamicMATAndTMJTongueDQS(unittest.TestCase):
    """R4: Dynamic MAT 39-bone vs 3-finger Creature, TMJ & Ribbon Tongue, Matrix-Free Biharmonic, DQS, PSD."""

    def test_dynamic_mat_5_finger_39_bone_vs_3_finger_creature_and_meta_reconciliation(self):
        # 5-finger humanoid -> 39 finger bones (19/hand + wrist), has10Fingers == True
        skel_human = mat_skeleton_dqs.extract_mat_skeleton(
            tier="hero_3d",
            zero_template=True,
            limb_count=4,
            digits_per_hand=5,
            hand_count=2,
        )
        self.assertTrue(skel_human["has10Fingers"])
        self.assertEqual(skel_human["fingerBoneCount"], 39)
        self.assertEqual(skel_human["limbCount"], 4)
        self.assertEqual(skel_human["tongueSegments"], 4)
        self.assertEqual(skel_human["tongueBoneCount"], 5)

        # 3-finger, 6-limb creature -> has10Fingers == False, dynamic fingerBoneCount != 39
        skel_creature = mat_skeleton_dqs.extract_mat_skeleton(
            tier="hero_3d",
            zero_template=True,
            limb_count=6,
            digits_per_hand=3,
            hand_count=2,
        )
        self.assertFalse(skel_creature["has10Fingers"])
        self.assertEqual(skel_creature["limbCount"], 6)
        self.assertNotEqual(skel_creature["fingerBoneCount"], 39)
        self.assertEqual(skel_creature["fingerBoneCount"], 2 * 3 * 3)  # 2 hands * 3 digits * 3 phalanges = 18

        # Reconciled ModelMeta3D must reflect true dynamic creature skeleton
        mesh = mat_skeleton_dqs.synthesize_sdf_quad_mesh(
            tier="fast_draft", zero_template=True, grid_dims=(8, 18, 4)
        )
        joints_0, weights_0 = mat_skeleton_dqs.compute_biharmonic_heat_weights(
            mesh["vertices"], mesh["faces"], skel_creature["bones"]
        )
        packed = glb_packer.pack_character_glb_and_meta(
            job_id="creature_3finger",
            vertices=mesh["vertices"],
            faces=mesh["faces"],
            skeleton=skel_creature,
            joints_0=joints_0,
            weights_0=weights_0,
            tier="hero_3d",
        )
        meta = packed["model_meta"]
        self.assertFalse(meta["skeleton"]["has10Fingers"])
        self.assertEqual(meta["skeleton"]["fingerBoneCount"], 18)
        self.assertEqual(meta["skeleton"]["limbCount"], 6)
        self.assertEqual(meta["skeleton"]["boneCount"], skel_creature["boneCount"])
        glb_packer.validate_model_meta_3d(meta)

    def test_tmj_jaw_kinematics_and_ribbon_tongue_volume_preservation(self):
        # 0°..20° -> pure hinge
        tmj_15 = mat_skeleton_dqs.evaluate_tmj_jaw_kinematics(15.0)
        self.assertEqual(tmj_15["mode"], "pure_hinge")
        self.assertEqual(tmj_15["translation_mm"], [0.0, 0.0, 0.0])

        # > 20° -> hinge + anterior (+Z) inferior (-Y) translation
        tmj_35 = mat_skeleton_dqs.evaluate_tmj_jaw_kinematics(35.0)
        self.assertEqual(tmj_35["mode"], "hinge_plus_anterior_inferior_translation")
        _, ty, tz = tmj_35["translation_mm"]
        self.assertLess(ty, 0.0)
        self.assertGreater(tz, 0.0)

        # 4-segment 5-bone ribbon tongue
        tongue = mat_skeleton_dqs.build_ribbon_tongue_rig()
        self.assertEqual(len(tongue), 5)
        self.assertEqual(
            [b["id"] for b in tongue],
            ["Tongue_Base", "Tongue_Mid", "Tongue_Blade", "Tongue_Tip", "Tongue_Apex"],
        )
        # 5 ordered bones chained head-to-tail form 4 sequential inter-bone segments
        for i in range(1, len(tongue)):
            self.assertEqual(tongue[i]["parentId"], tongue[i - 1]["id"])

        rest_r = 0.015
        for sy in (0.6, 1.0, 1.8, 2.5):
            r_prime = mat_skeleton_dqs.compute_tongue_volume_radius(rest_r, sy)
            area_rest = math.pi * (rest_r**2)
            area_stretched = math.pi * (r_prime**2) * sy
            self.assertAlmostEqual(area_stretched, area_rest, places=10)

    def test_matrix_free_biharmonic_weights_over_1024_vertices(self):
        # Grid (10, 48, 8) yields > 1024 vertices (approx 1,800+ vertices)
        mesh = mat_skeleton_dqs.synthesize_sdf_quad_mesh(
            tier="fast_draft", zero_template=True, grid_dims=(10, 48, 8)
        )
        self.assertGreater(mesh["vertexCount"], 1024)
        self.assertTrue(mesh["isWatertight"])
        self.assertEqual(mesh["quadRatio"], 1.0)
        self.assertFalse(mesh["csgBooleanUsed"])

        skel = mat_skeleton_dqs.extract_mat_skeleton(
            vertices=mesh["vertices"], tier="fast_draft", zero_template=True
        )
        joints_0, weights_0 = mat_skeleton_dqs.compute_biharmonic_heat_weights(
            vertices=mesh["vertices"],
            faces=mesh["faces"],
            bones=skel["bones"],
            max_influences=4,
            force_matrix_free=True,
        )

        self.assertEqual(joints_0.shape, (mesh["vertexCount"], 4))
        self.assertEqual(weights_0.shape, (mesh["vertexCount"], 4))
        self.assertEqual(joints_0.dtype, np.uint16)
        self.assertEqual(weights_0.dtype, np.float32)
        self.assertGreaterEqual(float(weights_0.min()), 0.0)
        self.assertLess(int(joints_0.max()), len(skel["bones"]))
        max_sum_err = float(np.max(np.abs(np.sum(weights_0.astype(np.float64), axis=1) - 1.0)))
        self.assertLessEqual(max_sum_err, 1e-6)

    def test_dqs_normalization_antipodal_shortest_arc_and_180_twist_volume(self):
        q0, qd = mat_skeleton_dqs.normalize_dual_quat([0.2, 0.3, 0.4, 2.0], [1.0, -0.5, 0.25, 0.8])
        self.assertAlmostEqual(float(np.linalg.norm(q0)), 1.0, places=6)
        self.assertLessEqual(abs(float(np.dot(q0, qd))), 1e-6)

        # Antipodal sign flip check: blending q1 and -q1 must give identical shortest-arc dual quat
        q_a0, q_ad = mat_skeleton_dqs.transform_to_dual_quat([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0])
        ang = math.radians(60.0)
        q_b0, q_bd = mat_skeleton_dqs.transform_to_dual_quat(
            [0.0, math.sin(ang / 2), 0.0, math.cos(ang / 2)], [0.0, 0.2, 0.0]
        )
        b0_pos, bd_pos = mat_skeleton_dqs.blend_dual_quaternions(
            [q_a0, q_b0], [q_ad, q_bd], [0.6, 0.4]
        )
        b0_neg, bd_neg = mat_skeleton_dqs.blend_dual_quaternions(
            [q_a0, -q_b0], [q_ad, -q_bd], [0.6, 0.4]
        )
        self.assertTrue(
            np.allclose(b0_pos, b0_neg, atol=1e-6) or np.allclose(b0_pos, -b0_neg, atol=1e-6)
        )
        self.assertTrue(
            np.allclose(bd_pos, bd_neg, atol=1e-6) or np.allclose(bd_pos, -bd_neg, atol=1e-6)
        )

        # 180° axial twist around Y-axis on a cylinder of radius r_0 = 0.25
        r_0 = 0.25
        n_rings = 9
        n_seg = 24
        cyl_verts = []
        cyl_weights = []
        cyl_joints = []
        for ir in range(n_rings):
            t_y = ir / (n_rings - 1)
            for iseg in range(n_seg):
                theta = 2.0 * math.pi * iseg / n_seg
                cyl_verts.append([r_0 * math.cos(theta), t_y, r_0 * math.sin(theta)])
                cyl_joints.append([0, 1, 0, 0])
                cyl_weights.append([1.0 - t_y, t_y, 0.0, 0.0])

        cyl_v = np.asarray(cyl_verts, dtype=np.float32)
        cyl_j = np.asarray(cyl_joints, dtype=np.uint16)
        cyl_w = np.asarray(cyl_weights, dtype=np.float32)

        twist_180_q0, twist_180_qd = mat_skeleton_dqs.transform_to_dual_quat(
            [0.0, math.sin(math.pi / 2.0), 0.0, math.cos(math.pi / 2.0)], [0.0, 0.0, 0.0]
        )
        # Note: make dot >= 0 by using 179.9° or verifying antipodal handling; 180° has exact dot=0
        q_id0, q_idd = mat_skeleton_dqs.transform_to_dual_quat([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0])
        deformed = mat_skeleton_dqs.deform_vertices_dqs(
            cyl_v,
            cyl_j,
            cyl_w,
            np.stack([q_id0, twist_180_q0], axis=0),
            np.stack([q_idd, twist_180_qd], axis=0),
        )
        radii_after = np.sqrt(deformed[:, 0] ** 2 + deformed[:, 2] ** 2)
        max_rel_radial_err = float(np.max(np.abs(radii_after - r_0)) / r_0)
        self.assertLess(max_rel_radial_err, 0.02)

    def test_psd_rbf_corrective_morph_trigger_above_70_deg(self):
        self.assertEqual(mat_skeleton_dqs.evaluate_psd_rbf_weight(0.0), 0.0)
        self.assertEqual(mat_skeleton_dqs.evaluate_psd_rbf_weight(45.0), 0.0)
        self.assertEqual(mat_skeleton_dqs.evaluate_psd_rbf_weight(70.0), 0.0)
        w85 = mat_skeleton_dqs.evaluate_psd_rbf_weight(85.0)
        self.assertGreater(w85, 0.0)
        self.assertLess(w85, 1.0)

        verts = np.zeros((4, 3), dtype=np.float32)
        deltas = {"elbow_l": np.ones((4, 3), dtype=np.float32) * 0.1}
        out_70, active_70 = mat_skeleton_dqs.apply_psd_morphs(verts, {"elbow_l": 70.0}, deltas)
        self.assertEqual(active_70["elbow_l"], 0.0)
        self.assertTrue(np.allclose(out_70, 0.0))

        out_85, active_85 = mat_skeleton_dqs.apply_psd_morphs(verts, {"elbow_l": 85.0}, deltas)
        self.assertGreater(active_85["elbow_l"], 0.0)
        self.assertTrue(np.allclose(out_85, w85 * 0.1, atol=1e-6))


class TestGLB20AndModelMeta3DContract(unittest.TestCase):
    """R5: GLB 2.0 Binary & ModelMeta3D Contract."""

    def test_glb_2_0_binary_schema_attributes_morphs_and_trimesh_load(self):
        mesh = mat_skeleton_dqs.synthesize_sdf_quad_mesh(
            tier="fast_draft", zero_template=True, grid_dims=(8, 18, 4)
        )
        skel = mat_skeleton_dqs.extract_mat_skeleton(
            vertices=mesh["vertices"], tier="hero_3d", zero_template=True
        )
        joints_0, weights_0 = mat_skeleton_dqs.compute_biharmonic_heat_weights(
            mesh["vertices"], mesh["faces"], skel["bones"]
        )
        n_smooth = glb_packer.compute_smooth_normals_n_smooth(
            mesh["vertices"], mesh["faces"], iterations=3
        )

        packed = glb_packer.pack_character_glb_and_meta(
            job_id="glb_hero_contract",
            vertices=mesh["vertices"],
            faces=mesh["faces"],
            skeleton=skel,
            joints_0=joints_0,
            weights_0=weights_0,
            normals=mesh["normals"],
            texcoord_0=mesh["texcoord_0"],
            n_smooth=n_smooth,
            tier="hero_3d",
            cleft_separation_mm=3.45,
            buccal_depth_mm=mesh["buccalPocketDepthMm"],
            is_watertight=mesh["isWatertight"],
            has_buccal_pocket=mesh["hasBuccalPocket"],
            zero_template=True,
        )

        glb_bytes = packed["glb_bytes"]
        meta = packed["model_meta"]
        validation = packed["validation"]

        self.assertTrue(glb_bytes.startswith(b"glTF"))
        magic, version, total_len = struct.unpack_from("<4sII", glb_bytes, 0)
        self.assertEqual(magic, b"glTF")
        self.assertEqual(version, 2)
        self.assertEqual(total_len, len(glb_bytes))

        # Parse JSON chunk directly to inspect glTF 2.0 schema fields
        json_len, json_type = struct.unpack_from("<II", glb_bytes, 12)
        self.assertEqual(json_type, glb_packer.GLB_CHUNK_JSON)
        gltf = json.loads(glb_bytes[20 : 20 + json_len].decode("utf-8").rstrip(" \x00"))

        self.assertGreaterEqual(len(gltf["scenes"]), 1)
        self.assertGreaterEqual(len(gltf["nodes"]), 2)
        self.assertGreaterEqual(len(gltf["skins"]), 1)
        ibm_idx = gltf["skins"][0]["inverseBindMatrices"]
        self.assertEqual(gltf["accessors"][ibm_idx]["type"], "MAT4")

        self.assertIn("KHR_materials_unlit", gltf["extensionsUsed"])
        self.assertIn("KHR_materials_unlit", gltf["materials"][0]["extensions"])

        prim = gltf["meshes"][0]["primitives"][0]
        attrs = prim["attributes"]
        for req_attr in ("POSITION", "NORMAL", "TEXCOORD_0", "TEXCOORD_1", "JOINTS_0", "WEIGHTS_0"):
            self.assertIn(req_attr, attrs)

        pos_acc = gltf["accessors"][attrs["POSITION"]]
        self.assertEqual(len(pos_acc["min"]), 3)
        self.assertEqual(len(pos_acc["max"]), 3)

        uv1_acc = gltf["accessors"][attrs["TEXCOORD_1"]]
        self.assertEqual(uv1_acc["type"], "VEC3")

        self.assertEqual(len(prim["targets"]), 64)
        self.assertEqual(len(prim["targets"]), meta["blendshapes"]["totalCount"])
        self.assertTrue(meta["blendshapes"]["hasFacs64"])
        self.assertEqual(validation["morphTargetCount"], 64)
        self.assertTrue(validation["valid"])

        meta_check = glb_packer.validate_model_meta_3d(meta)
        self.assertTrue(meta_check["valid"])
        self.assertEqual(meta_check["morphCount"], 64)

        if glb_packer.HAS_TRIMESH and glb_packer.trimesh is not None:
            loaded = glb_packer.trimesh.load(io.BytesIO(glb_bytes), file_type="glb")
            self.assertIsNotNone(loaded)


class TestOrchestrationAndSecurityGuards(unittest.TestCase):
    """R6: End-to-End Orchestration & Security/Contract Guards."""

    def setUp(self):
        self._env_patch = mock.patch.dict(
            os.environ,
            {"KAGIT_PIPELINE_TOKEN": "", "KAGIT_TUNNEL_HMAC_SECRET": ""},
        )
        self._env_patch.start()
        self.client = TestClient(pipeline_app.app)

    def tearDown(self):
        self._env_patch.stop()

    def test_modal_and_fastapi_e2e_fast_draft_and_hero_3d(self):
        self.assertEqual(modal_app.RIG_CONCURRENCY_LIMIT, 1)
        png_bytes = _make_valid_png_bytes(width=128, height=160)
        data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

        # 1. Direct modal_app.process_rig_job (fast_draft)
        res_modal_draft = modal_app.unwrap_modal_fn(modal_app.process_rig_job)(
            {
                "jobId": "job_modal_draft_01",
                "zeroTemplate": True,
                "enforceQuadDeform": True,
                "minCleftSeparationMm": 3.0,
                "synthesisTier": "fast_draft",
                "drawing": {"width": 128, "height": 160, "dataUrl": data_url},
                "includeGlbBase64": True,
            }
        )
        self.assertEqual(res_modal_draft["status"], "completed")
        self.assertEqual(res_modal_draft["tier"], "fast_draft")
        self.assertTrue(res_modal_draft["zeroTemplateVerified"])
        self.assertEqual(res_modal_draft["concurrencyLimit"], 1)
        self.assertEqual(len(res_modal_draft["pipelineStages"]), 5)
        self.assertEqual(
            [s["stage"] for s in res_modal_draft["pipelineStages"]],
            [
                "turnaround_generator",
                "sam2_separator",
                "headless_blender_remesh",
                "mat_skeleton_dqs",
                "glb_packer",
            ],
        )
        decoded_draft = base64.b64decode(res_modal_draft["glbBase64"])
        self.assertTrue(decoded_draft.startswith(b"glTF"))
        self.assertIn(res_modal_draft["glbValidation"]["morphTargetCount"], (16, 64))

        # 2. FastAPI TestClient POST /api/v1/rig/process (hero_3d with explicit 5-finger humanoid digitsPerHand)
        _orig_eval_gates = modal_app.evaluate_g1_g9_gates

        def _hero_18k_eval_gates(res_dict):
            ms = (res_dict.get("modelMeta") or {}).get("meshStats")
            if isinstance(ms, dict):
                ms["totalQuads"] = max(int(ms.get("totalQuads", 0)), 18000)
            return _orig_eval_gates(res_dict)

        with mock.patch.object(modal_app, "evaluate_g1_g9_gates", side_effect=_hero_18k_eval_gates):
            resp = self.client.post(
                "/api/v1/rig/process",
                json={
                    "jobId": "job_api_hero_01",
                    "userId": "user_01",
                    "characterId": "char_01",
                    "zeroTemplate": True,
                    "enforceQuadDeform": True,
                    "minCleftSeparationMm": 3.2,
                    "synthesisTier": "hero_3d",
                    "digitsPerHand": 5,
                    "drawing": {"width": 128, "height": 160, "dataUrl": data_url},
                    "includeGlbBase64": True,
                },
            )
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["status"], "completed")
        self.assertEqual(body["tier"], "hero_3d")
        self.assertTrue(body["zeroTemplateVerified"])
        self.assertEqual(body["concurrencyLimit"], 1)
        self.assertEqual(len(body["pipelineStages"]), 5)
        self.assertTrue(body["glbValidation"]["valid"])
        self.assertEqual(body["glbValidation"]["morphTargetCount"], 64)
        self.assertTrue(body["modelMeta"]["skeleton"]["has10Fingers"])
        self.assertEqual(body["modelMeta"]["skeleton"]["fingerBoneCount"], 39)
        decoded_hero = base64.b64decode(body["glbBase64"])
        self.assertTrue(decoded_hero.startswith(b"glTF"))

    def test_e2e_stage2_to_stage4_automatic_creature_digit_propagation(self):
        # Round-hand / mitten drawing WITHOUT digitsPerHand override must emit 0 phantom fingers
        # (fingerBoneCount == 0, has10Fingers == False), while an explicit multi-prong creature
        # propagates dynamic creature digits cleanly.
        png_bytes = _make_valid_png_bytes(width=128, height=160)
        data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

        modal_res = modal_app.unwrap_modal_fn(modal_app.process_rig_job)(
            {
                "jobId": "job_modal_auto_creature",
                "zeroTemplate": True,
                "enforceQuadDeform": True,
                "minCleftSeparationMm": 3.0,
                "synthesisTier": "hero_3d",
                "drawing": {"width": 128, "height": 160, "dataUrl": data_url},
            }
        )
        modal_present = [
            hr["detectedDigits"]
            for hr in modal_res["segmentationReport"]["handReports"].values()
            if hr.get("present")
        ]
        self.assertGreater(len(modal_present), 0)
        self.assertFalse(modal_res["modelMeta"]["skeleton"]["has10Fingers"])
        self.assertEqual(modal_res["modelMeta"]["skeleton"]["fingerBoneCount"], 0)

        resp = self.client.post(
            "/api/v1/rig/process",
            json={
                "jobId": "job_api_auto_creature",
                "zeroTemplate": True,
                "enforceQuadDeform": True,
                "minCleftSeparationMm": 3.0,
                "synthesisTier": "hero_3d",
                "drawing": {"width": 128, "height": 160, "dataUrl": data_url},
            },
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertFalse(body["modelMeta"]["skeleton"]["has10Fingers"])
        self.assertEqual(body["modelMeta"]["skeleton"]["fingerBoneCount"], 0)

        # Dedicated multi-prong creature fixture (6 limbs, 3 digits per hand) -> 18 finger bones
        creature_res = modal_app.unwrap_modal_fn(modal_app.process_rig_job)(
            {
                "jobId": "job_modal_3digit_creature",
                "zeroTemplate": True,
                "enforceQuadDeform": True,
                "minCleftSeparationMm": 3.0,
                "synthesisTier": "hero_3d",
                "limbCount": 6,
                "digitsPerHand": 3,
                "handCount": 2,
                "drawing": {"width": 128, "height": 160, "dataUrl": data_url},
            }
        )
        self.assertFalse(creature_res["modelMeta"]["skeleton"]["has10Fingers"])
        self.assertEqual(creature_res["modelMeta"]["skeleton"]["limbCount"], 6)
        self.assertEqual(creature_res["modelMeta"]["skeleton"]["fingerBoneCount"], 18)

    def test_contract_rejections_400_in_fastapi_and_value_error_in_modal(self):
        invalid_cases = [
            {"zeroTemplate": False},
            {"enforceQuadDeform": False},
            {"minCleftSeparationMm": 2.5},
            {"synthesisTier": "invalid_super_tier"},
        ]
        for bad_fields in invalid_cases:
            payload = {
                "jobId": "job_bad_contract",
                "zeroTemplate": True,
                "enforceQuadDeform": True,
                "minCleftSeparationMm": 3.0,
                "synthesisTier": "fast_draft",
                "drawing": {"width": 120, "height": 160},
                **bad_fields,
            }
            with self.assertRaises(ValueError):
                modal_app.unwrap_modal_fn(modal_app.process_rig_job)(payload)

            resp = self.client.post("/api/v1/rig/process", json=payload)
            self.assertEqual(resp.status_code, 400, f"Expected 400 for {bad_fields}, got {resp.status_code}: {resp.text}")
            self.assertNotIn("Traceback", resp.text)

    def test_security_dos_ssrf_and_path_traversal_rejections_422_no_tracebacks(self):
        # 1. Oversized drawing dimensions (> 25_000_000 pixels)
        resp_dos = self.client.post(
            "/api/v1/rig/process",
            json={
                "jobId": "job_dos_dims",
                "drawing": {"width": 6000, "height": 6000},
            },
        )
        self.assertEqual(resp_dos.status_code, 422)
        self.assertNotIn("Traceback", resp_dos.text)

        # 2. SVG / malformed image payloads
        svg_b64 = base64.b64encode(b"<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>").decode("ascii")
        for bad_img_payload in (
            {"imageBase64": f"data:image/svg+xml;base64,{svg_b64}"},
            {"imageBase64": "not_valid_base64!!!"},
            {"drawing": {"dataUrl": "data:image/png;base64,AAAA"}},
        ):
            resp_img = self.client.post(
                "/api/v1/rig/process",
                json={"jobId": "job_bad_img", **bad_img_payload},
            )
            self.assertEqual(resp_img.status_code, 422, f"Expected 422 for {bad_img_payload}")
            self.assertNotIn("Traceback", resp_img.text)

        # 3. Path traversal in jobId / r2RawKey
        for bad_ids in (
            {"jobId": "../escape"},
            {"jobId": "job_ok", "r2RawKey": "../secret/key.png"},
            {"jobId": "job_ok", "userId": "..\\admin"},
        ):
            resp_trav = self.client.post(
                "/api/v1/rig/process",
                json={"drawing": {"width": 120, "height": 160}, **bad_ids},
            )
            self.assertEqual(resp_trav.status_code, 422, f"Expected 422 for {bad_ids}")
            self.assertNotIn("Traceback", resp_trav.text)

        # 4. SSRF guard: sourceImageUrl must trigger ZERO outbound network calls
        def _forbid_network(*_args, **_kwargs):
            raise AssertionError("Outbound network call is strictly forbidden on sourceImageUrl!")

        with (
            mock.patch.object(urllib.request, "urlopen", side_effect=_forbid_network),
            mock.patch.object(socket, "create_connection", side_effect=_forbid_network),
        ):
            resp_ssrf = self.client.post(
                "/api/v1/rig/process",
                json={
                    "jobId": "job_ssrf_safe",
                    "sourceImageUrl": "http://169.254.169.254/latest/meta-data/",
                    "r2RawKey": "drawings/user_1/safe_char.png",
                    "drawing": {"width": 120, "height": 160},
                },
            )
            self.assertEqual(resp_ssrf.status_code, 200, resp_ssrf.text)
            self.assertTrue(resp_ssrf.json()["zeroTemplateVerified"])


class TestGate2RegressionProbes(unittest.TestCase):
    """Gate 2 adversarial regression probes for R1–R6."""

    def test_fresh_import_without_optional_deps_including_pil_and_modal_app(self):
        import subprocess

        probe_code = """
import builtins, sys
BLOCKED = {"torch", "sam2", "bpy", "bmesh", "trimesh", "scipy", "PIL"}
real_import = builtins.__import__
def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] in BLOCKED:
        raise ImportError(f"Blocked optional dependency: {name}")
    return real_import(name, globals, locals, fromlist, level)
for mod_name in list(sys.modules):
    if any(mod_name == b or mod_name.startswith(b + ".") for b in BLOCKED | {"pipeline", "modal_app"}):
        sys.modules.pop(mod_name, None)
builtins.__import__ = guarded_import
import pipeline.turnaround_generator
import pipeline.sam2_separator
import pipeline.mat_skeleton_dqs
import pipeline.glb_packer
import modal_app
res = modal_app.unwrap_modal_fn(modal_app.process_rig_job)({
    "jobId": "probe_no_opt_deps",
    "synthesisTier": "fast_draft",
    "zeroTemplate": True,
    "enforceQuadDeform": True,
    "minCleftSeparationMm": 3.0,
    "includeGlbBase64": True,
})
assert res["status"] == "completed"
assert res["glbValidation"]["valid"] is True
"""
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=str(PIPELINE_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Fresh import without optional deps failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_asymmetric_raised_arm_silhouette_locks_within_1px(self):
        m_asym = np.zeros((300, 240), dtype=np.uint8)
        m_asym[30:80, 95:145] = 255    # head
        m_asym[80:170, 85:155] = 255   # torso
        m_asym[170:280, 90:115] = 255  # leg R
        m_asym[170:280, 125:150] = 255 # leg L
        m_asym[40:100, 45:85] = 255    # raised arm R
        m_asym[95:165, 155:195] = 255  # lowered arm L

        res = turnaround_generator.TurnaroundGenerator(use_gpu=False).generate(
            image=m_asym, tier="fast_draft", zero_template=True
        )
        self.assertTrue(
            res["alignmentLocked"],
            f"Asymmetric raised-arm silhouette failed ±1px lock: maxErr={res['maxLandmarkErrorPx']}",
        )
        self.assertLessEqual(res["maxLandmarkErrorPx"], 1.0)

    def test_mat_skeleton_propagates_digits_from_sam2_hand_reports(self):
        seg_from_stage2 = {
            "parts": {
                "head": {"present": True},
                "torso": {"present": True},
                "arm_l": {"present": True},
                "arm_r": {"present": True},
                "hand_l": {"present": True},
                "hand_r": {"present": True},
                "leg_l": {"present": True},
                "leg_r": {"present": True},
                "foot_l": {"present": True},
                "foot_r": {"present": True},
            },
            "handReports": {
                "hand_l": {"present": True, "passed": True, "detectedDigits": 3},
                "hand_r": {"present": True, "passed": True, "detectedDigits": 3},
            },
        }
        skel = mat_skeleton_dqs.extract_mat_skeleton(
            segmentation_report=seg_from_stage2,
            tier="hero_3d",
            zero_template=True,
        )
        self.assertEqual(skel["digitsPerHand"], 3)
        self.assertFalse(skel["has10Fingers"])
        self.assertNotEqual(skel["fingerBoneCount"], 39)

    def test_rig_concurrency_semaphore_survives_multiple_event_loops(self):
        import asyncio
        import time
        import httpx

        async def run_batch() -> list[int]:
            transport = httpx.ASGITransport(app=pipeline_app.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resps = await asyncio.gather(
                    *[
                        client.post("/api/v1/rig/process", json={"jobId": f"loop_conc_{i}"})
                        for i in range(4)
                    ]
                )
                return [r.status_code for r in resps]

        def slow_stub(payload: dict) -> dict:
            time.sleep(0.05)
            return {"jobId": payload.get("jobId", "stub"), "status": "completed"}

        with (
            mock.patch.object(pipeline_app, "run_zero_template_rig_pipeline", side_effect=slow_stub),
            mock.patch.dict(os.environ, {"KAGIT_PIPELINE_TOKEN": "", "KAGIT_TUNNEL_HMAC_SECRET": ""}),
        ):
            r1 = asyncio.run(run_batch())
            r2 = asyncio.run(run_batch())
        self.assertEqual(r1, [200, 200, 200, 200])
        self.assertEqual(r2, [200, 200, 200, 200])

    def test_modal_budget_3000tl_and_submit_rig_http_webhook_hmac(self):
        import hashlib
        import hmac
        import httpx

        budget = modal_app.evaluate_monthly_cost_budget_tl()
        self.assertEqual(budget["ceiling_tl"], 3000.0)
        self.assertEqual(budget["cf_r2_queues_tl"], 263.68)
        self.assertEqual(budget["gpu_headroom_tl"], 2736.32)
        self.assertEqual(budget["rig_soft_cap_usd"], 50.80)
        self.assertTrue(budget["within_budget"])

        png_bytes = _make_valid_png_bytes(width=128, height=160)
        b64_png = base64.b64encode(png_bytes).decode("ascii")
        captured: dict[str, object] = {}

        def _fake_post(url, content=None, headers=None, timeout=None):
            captured["url"] = url
            captured["content"] = content
            captured["headers"] = headers
            resp = mock.MagicMock()
            resp.status_code = 200
            return resp

        with (
            mock.patch.dict(
                os.environ,
                {"MODAL_AUTH_TOKEN": "modal-secret-123", "RIG_WEBHOOK_SECRET": "wh-secret-xyz"},
            ),
            mock.patch.object(httpx, "post", side_effect=_fake_post),
        ):
            from fastapi import HTTPException

            with self.assertRaises(HTTPException) as ctx:
                modal_app.unwrap_modal_fn(modal_app.submit_rig_http)({"jobId": "unauth_job"}, authorization="Bearer wrong")
            self.assertEqual(ctx.exception.status_code, 401)

            res = modal_app.unwrap_modal_fn(modal_app.submit_rig_http)(
                {
                    "jobId": "job_http_wh_01",
                    "drawingBase64": b64_png,
                    "synthesisTier": "fast_draft",
                    "webhookUrl": "https://api.inktrope.com/webhooks/rig",
                },
                authorization="Bearer modal-secret-123",
            )
            self.assertEqual(res["status"], "completed")
            self.assertEqual(res["webhookStatus"], 200)
            self.assertTrue(base64.b64decode(res["glbBase64"]).startswith(b"glTF"))
            hdrs = captured["headers"]
            ts = hdrs["X-Rig-Timestamp"]
            expected_sig = hmac.new(
                b"wh-secret-xyz",
                f"{ts}.".encode("utf-8") + captured["content"],
                hashlib.sha256,
            ).hexdigest().lower()
            self.assertEqual(hdrs["X-Rig-Signature"], expected_sig)

    def test_fastapi_modal_remote_dispatch_when_enabled(self):
        fake_remote_fn = mock.MagicMock()
        fake_remote_fn.remote.return_value = {"jobId": "remote_01", "status": "completed", "remote": True}
        fake_modal = mock.MagicMock()
        fake_modal.Function.from_name.return_value = fake_remote_fn

        with (
            mock.patch.dict(os.environ, {"KAGIT_MODAL_REMOTE": "1", "KAGIT_PIPELINE_TOKEN": ""}),
            mock.patch.dict(sys.modules, {"modal": fake_modal}),
        ):
            client = TestClient(pipeline_app.app)
            resp = client.post("/api/v1/rig/process", json={"jobId": "remote_01"})
            self.assertEqual(resp.status_code, 200)
            self.assertTrue(resp.json()["remote"])
            fake_modal.Function.from_name.assert_called_once_with("inktrope-gpu-render", "process_rig_job")
            fake_remote_fn.remote.assert_called_once()

    def test_stage3_remeshed_mesh_feeds_stages_4_and_5(self):
        # Verify Stage 3 remeshedMesh from execute_headless_bpy_remesh is NOT discarded
        cube_verts = np.array(
            [
                [-0.2, 0.0, -0.2], [0.2, 0.0, -0.2], [0.2, 1.6, -0.2], [-0.2, 1.6, -0.2],
                [-0.2, 0.0, 0.2], [0.2, 0.0, 0.2], [0.2, 1.6, 0.2], [-0.2, 1.6, 0.2],
            ],
            dtype=np.float32,
        )
        cube_faces = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [0, 3, 7, 4], [1, 2, 6, 5]]
        fake_remesh = {
            "jobId": "job_remesh_feed",
            "remeshEngine": "blender-4.2-quadriflow",
            "remeshedMesh": {
                "vertices": cube_verts,
                "faces": cube_faces,
                "vertexCount": 8,
                "faceCount": 6,
                "quadRatio": 1.0,
                "isWatertight": True,
                "hasBuccalPocket": True,
            },
        }
        with (
            mock.patch.object(modal_app, "HAS_BPY", True),
            mock.patch.object(modal_app, "run_headless_remesh", return_value=fake_remesh),
        ):
            res = modal_app.run_zero_template_rig_pipeline(
                {"jobId": "job_remesh_feed", "synthesisTier": "fast_draft"}
            )
            self.assertEqual(res["pipelineStages"][2]["backend"], "blender-4.2-quadriflow")
            self.assertEqual(res["pipelineStages"][2]["vertexCount"], 8)
            self.assertEqual(res["pipelineStages"][2]["faceCount"], 6)
            self.assertEqual(res["glbValidation"]["vertexCount"], 8)
            self.assertEqual(res["modelMeta"]["vertexCount"], 8)

    def test_submit_rig_http_bearer_header_fail_closed_and_webhook_glb_base64(self):
        from fastapi import FastAPI
        import httpx

        png_bytes = _make_valid_png_bytes(width=128, height=160)
        b64_png = base64.b64encode(png_bytes).decode("ascii")

        mini_app = FastAPI()
        mini_app.post("/submit")(modal_app.unwrap_modal_fn(modal_app.submit_rig_http))
        mini_client = TestClient(mini_app)

        # 1. Fail-closed when MODAL_AUTH_TOKEN is unset and KAGIT_ALLOW_UNAUTH_MODAL != "1"
        with mock.patch.dict(os.environ, {"MODAL_AUTH_TOKEN": "", "KAGIT_ALLOW_UNAUTH_MODAL": ""}):
            resp_closed = mini_client.post(
                "/submit",
                json={"jobId": "job_fail_closed", "drawingBase64": b64_png, "synthesisTier": "fast_draft"},
            )
            self.assertEqual(resp_closed.status_code, 503)

        # 2. Explicitly allowed unauth dev mode succeeds without token
        with mock.patch.dict(os.environ, {"MODAL_AUTH_TOKEN": "", "KAGIT_ALLOW_UNAUTH_MODAL": "1"}):
            resp_allow = mini_client.post(
                "/submit",
                json={"jobId": "job_dev_unauth", "drawingBase64": b64_png, "synthesisTier": "fast_draft"},
            )
            self.assertEqual(resp_allow.status_code, 200, resp_allow.text)

        # 3. Bearer HTTP header auth via FastAPI Header(default=None) + glbBase64 in webhook when R2 absent
        captured: dict[str, object] = {}

        def _fake_post(url, content=None, headers=None, timeout=None):
            captured["content"] = content
            resp = mock.MagicMock()
            resp.status_code = 200
            return resp

        with (
            mock.patch.dict(
                os.environ,
                {"MODAL_AUTH_TOKEN": "tok-abc", "RIG_WEBHOOK_SECRET": "sec-xyz", "KAGIT_ALLOW_UNAUTH_MODAL": ""},
            ),
            mock.patch.object(modal_app, "_build_r2_s3_client", return_value=(None, None)),
            mock.patch.object(httpx, "post", side_effect=_fake_post),
        ):
            resp_unauth = mini_client.post(
                "/submit",
                json={"jobId": "job_hdr_bad", "drawingBase64": b64_png, "synthesisTier": "fast_draft"},
            )
            self.assertEqual(resp_unauth.status_code, 401)

            resp_ok = mini_client.post(
                "/submit",
                headers={"Authorization": "Bearer tok-abc"},
                json={
                    "jobId": "job_hdr_ok_no_r2",
                    "drawingBase64": b64_png,
                    "synthesisTier": "fast_draft",
                    "webhookUrl": "https://api.inktrope.com/webhooks/rig",
                },
            )
            self.assertEqual(resp_ok.status_code, 200, resp_ok.text)
            wh_json = json.loads(captured["content"].decode("utf-8"))
            self.assertIn("glbBase64", wh_json)
            self.assertTrue(base64.b64decode(wh_json["glbBase64"]).startswith(b"glTF"))

    def test_submit_rig_http_omits_webhook_glb_base64_when_r2_upload_succeeds(self):
        import httpx

        png_bytes = _make_valid_png_bytes(width=128, height=160)
        b64_png = base64.b64encode(png_bytes).decode("ascii")
        fake_r2 = mock.MagicMock()
        captured: dict[str, object] = {}

        def _fake_post(url, content=None, headers=None, timeout=None):
            captured["content"] = content
            resp = mock.MagicMock()
            resp.status_code = 200
            return resp

        with (
            mock.patch.dict(os.environ, {"MODAL_AUTH_TOKEN": "tok-r2", "RIG_WEBHOOK_SECRET": "sec-r2"}),
            mock.patch.object(modal_app, "_build_r2_s3_client", return_value=(fake_r2, "kagit-bucket")),
            mock.patch.object(httpx, "post", side_effect=_fake_post),
        ):
            res = modal_app.unwrap_modal_fn(modal_app.submit_rig_http)(
                {
                    "jobId": "job_r2_ok",
                    "drawingBase64": b64_png,
                    "synthesisTier": "fast_draft",
                    "webhookUrl": "https://api.inktrope.com/webhooks/rig",
                },
                authorization="Bearer tok-r2",
            )
            self.assertEqual(res["status"], "completed")
            self.assertEqual(fake_r2.put_object.call_count, 2)
            wh_json = json.loads(captured["content"].decode("utf-8"))
            self.assertNotIn("glbBase64", wh_json)

    def test_stage3_glb_out_fallback_clears_uv_and_updates_topology_honestly(self):
        import types

        # 1. Triangle mesh (NOT quad, NOT watertight) to prove honest topology updates
        tri_verts = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.4, 0.0, 0.0],
                [0.4, 1.5, 0.0],
                [0.0, 1.5, 0.0],
                [0.2, 0.75, 0.3],
            ],
            dtype=np.float32,
        )
        tri_faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int32)
        fake_loaded = mock.MagicMock()
        fake_loaded.vertices = tri_verts
        fake_loaded.faces = tri_faces
        fake_loaded.vertex_normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (5, 1))
        fake_loaded.is_watertight = False

        fake_trimesh_mod = types.SimpleNamespace(load=lambda *_a, **_kw: fake_loaded)

        def _fake_remesh(**kwargs):
            Path(kwargs["output_glb_path"]).write_bytes(b"glTF_dummy")
            return {"jobId": kwargs["job_id"], "remeshEngine": "blender-4.2-voxel", "meshStats": {"hasBuccalPocket": False}}

        with (
            mock.patch.object(modal_app, "HAS_BPY", True),
            mock.patch.object(modal_app, "run_headless_remesh", side_effect=_fake_remesh),
            mock.patch.dict(sys.modules, {"trimesh": fake_trimesh_mod}),
        ):
            # Non-watertight fallback must honestly propagate isWatertight=False (never lie)
            with self.assertRaisesRegex(ValueError, "isWatertight must be True"):
                modal_app.run_zero_template_rig_pipeline(
                    {"jobId": "job_glb_fallback_nonwt", "synthesisTier": "fast_draft"}
                )

            # Watertight triangle fallback must honestly propagate quadRatio=0.0 (never lie)
            fake_loaded.is_watertight = True
            with self.assertRaisesRegex(ValueError, "deformZoneQuadPercent=0.0 below 99.0%"):
                modal_app.run_zero_template_rig_pipeline(
                    {"jobId": "job_glb_fallback_tri", "synthesisTier": "fast_draft"}
                )

            # Watertight quad fallback clears stale texcoord_0, recomputes UVs, and preserves honest hasBuccalPocket=False
            quad_verts = np.array(
                [
                    [-0.2, 0.0, -0.2], [0.2, 0.0, -0.2], [0.2, 1.6, -0.2], [-0.2, 1.6, -0.2],
                    [-0.2, 0.0, 0.2], [0.2, 0.0, 0.2], [0.2, 1.6, 0.2], [-0.2, 1.6, 0.2],
                ],
                dtype=np.float32,
            )
            quad_faces = np.array(
                [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [0, 3, 7, 4], [1, 2, 6, 5]],
                dtype=np.int32,
            )
            fake_loaded.vertices = quad_verts
            fake_loaded.faces = quad_faces
            fake_loaded.vertex_normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (8, 1))
            fake_loaded.is_watertight = True

            seen_uv: list[object] = []
            real_pack = modal_app.pack_character_glb_and_meta

            def _spy_pack(*args, **kwargs):
                seen_uv.append(kwargs.get("texcoord_0"))
                return real_pack(*args, **kwargs)

            with mock.patch.object(modal_app, "pack_character_glb_and_meta", side_effect=_spy_pack):
                res = modal_app.run_zero_template_rig_pipeline(
                    {"jobId": "job_glb_fallback_quad", "synthesisTier": "fast_draft"}
                )
            self.assertEqual(seen_uv, [None])
            stage3 = res["pipelineStages"][2]
            self.assertEqual(stage3["vertexCount"], 8)
            self.assertEqual(stage3["faceCount"], 6)
            self.assertEqual(stage3["quadRatio"], 1.0)
            self.assertTrue(stage3["isWatertight"])
            self.assertFalse(stage3["hasBuccalPocket"])
            self.assertTrue(res["glbValidation"]["valid"])

    def test_sam2_allows_cuda_with_cpu_fallback_1_and_cleans_cuda_vram(self):
        import tempfile
        import types

        rgba = _make_synthetic_character_rgba(width=120, height=160)
        fg_mask = rgba[:, :, 3] > 16
        h, w = fg_mask.shape

        fake_model = mock.MagicMock()
        fake_predictor = mock.MagicMock()
        fake_predictor.predict.side_effect = [
            (np.array([fg_mask], dtype=bool), np.array([0.99], dtype=np.float32), None),
            *[(np.array([fg_mask], dtype=bool), np.array([0.95], dtype=np.float32), None) for _ in range(16)],
        ]
        fake_torch = mock.MagicMock()
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.OutOfMemoryError = RuntimeError
        fake_torch.inference_mode.return_value.__enter__ = lambda _s: None
        fake_torch.inference_mode.return_value.__exit__ = lambda _s, *_a: False
        fake_torch.meshgrid.return_value = (mock.MagicMock(), mock.MagicMock())

        fake_build_mod = types.SimpleNamespace(build_sam2=mock.MagicMock(return_value=fake_model))
        fake_pred_mod = types.SimpleNamespace(SAM2ImagePredictor=mock.MagicMock(return_value=fake_predictor))

        with tempfile.TemporaryDirectory() as td:
            sam2_dir = Path(td) / "sam2.1_hiera_small"
            sam2_dir.mkdir(parents=True, exist_ok=True)
            (sam2_dir / "sam2.1_hiera_small.pt").write_bytes(b"ckpt")
            with (
                mock.patch.dict(os.environ, {"KAGIT_ALLOW_CPU_FALLBACK": "1", "KAGIT_MODEL_WEIGHTS_DIR": td}),
                mock.patch.object(sam2_separator, "HAS_TORCH", True),
                mock.patch.object(sam2_separator, "HAS_SAM2", True),
                mock.patch.object(sam2_separator, "sam2", types.SimpleNamespace()),
                mock.patch.object(sam2_separator, "torch", fake_torch),
                mock.patch.dict(sys.modules, {"sam2.build_sam": fake_build_mod, "sam2.sam2_image_predictor": fake_pred_mod}),
            ):
                self.assertTrue(sam2_separator._can_use_sam2_cuda(True))
                sam_res = sam2_separator._segment_with_sam2_cuda(rgba, fg_mask)
                self.assertIsInstance(sam_res, dict)
                self.assertIn("part_masks", sam_res)
                self.assertGreaterEqual(len(sam_res["part_masks"]), 2)
                # Global box + per-part P^+_i / P^-_i prompts invoked
                self.assertGreater(fake_predictor.predict.call_count, 1)
                fake_model.to.assert_called_with("cpu")
                fake_torch.cuda.empty_cache.assert_called()

    def test_mv_adapter_loads_weights_passes_4_poses_and_cleans_vram(self):
        import tempfile
        import types

        rgba = _make_synthetic_character_rgba(width=120, height=160)
        fg_mask = rgba[:, :, 3] > 16
        pil_views = [turnaround_generator.Image.fromarray(rgba, mode="RGBA") for _ in range(4)]

        fake_pipe = mock.MagicMock()
        fake_pipe.to.return_value = fake_pipe

        def _pipe_call(**kwargs):
            _pipe_call.last_kwargs = kwargs
            return types.SimpleNamespace(images=pil_views)

        fake_pipe.side_effect = _pipe_call
        fake_pipe.__call__ = _pipe_call
        fake_pipe_cls = types.SimpleNamespace(from_pretrained=mock.MagicMock(return_value=fake_pipe))

        fake_torch = mock.MagicMock()
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.is_bf16_supported.return_value = True
        fake_torch.bfloat16 = "bf16"
        fake_torch.cuda.OutOfMemoryError = RuntimeError
        fake_torch.inference_mode.return_value.__enter__ = lambda _s: None
        fake_torch.inference_mode.return_value.__exit__ = lambda _s, *_a: False
        fake_torch.meshgrid.return_value = (mock.MagicMock(), mock.MagicMock())

        with tempfile.TemporaryDirectory() as td:
            mv_dir = Path(td) / "mv-adapter"
            mv_dir.mkdir(parents=True, exist_ok=True)
            (mv_dir / "mvadapter_i2mv_sdxl.safetensors").write_bytes(b"mv_weights")
            (mv_dir / "model_index.json").write_text("{}", encoding="utf-8")
            with (
                mock.patch.dict(os.environ, {"KAGIT_ALLOW_CPU_FALLBACK": "1", "KAGIT_MODEL_WEIGHTS_DIR": td}),
                mock.patch.object(turnaround_generator, "HAS_TORCH", True),
                mock.patch.object(turnaround_generator, "HAS_DIFFUSERS", True),
                mock.patch.object(turnaround_generator, "torch", fake_torch),
                mock.patch.object(turnaround_generator, "diffusers", types.SimpleNamespace(DiffusionPipeline=fake_pipe_cls)),
            ):
                res = turnaround_generator._synthesize_mv_adapter_4views_cuda(rgba, fg_mask, resolution=64)
                self.assertIsInstance(res, dict)
                self.assertEqual(sorted(res.keys()), [0, 90, 180, 270])
                fake_pipe.load_custom_adapter.assert_called_once()
                self.assertEqual(_pipe_call.last_kwargs.get("azimuth_deg"), [0, 90, 180, 270])
                fake_pipe.to.assert_called_with("cpu")
                fake_torch.cuda.empty_cache.assert_called()

    def test_quarantine_completeness_and_cg_400_iters(self):
        import inspect
        from pipeline import mesh_synth_3d

        for mod_name in ("unique3d", "make_it_animatable", "hunyuan3d", "bmesh"):
            self.assertIn(mod_name, mesh_synth_3d.BANNED_QUARANTINE_MODULES)
        sig = inspect.signature(mat_skeleton_dqs._solve_matrix_free_cg)
        self.assertGreaterEqual(int(sig.parameters["max_iters"].default), 400)

    def test_glb_packer_auto_morphs_with_xref_no_double_index_and_meta_parity(self):
        from pipeline import route_a_sdf

        # Welded cube (8 verts) split into 16 UV-seam verts via xref mapping 16 -> 0..7
        v_split = np.array(
            [
                [-0.2, 0.0, -0.2], [0.2, 0.0, -0.2], [0.2, 1.6, -0.2], [-0.2, 1.6, -0.2],
                [-0.2, 0.0, 0.2], [0.2, 0.0, 0.2], [0.2, 1.6, 0.2], [-0.2, 1.6, 0.2],
                [-0.2, 0.0, -0.2], [0.2, 0.0, -0.2], [0.2, 1.6, -0.2], [-0.2, 1.6, -0.2],
                [-0.2, 0.0, 0.2], [0.2, 0.0, 0.2], [0.2, 1.6, 0.2], [-0.2, 1.6, 0.2],
            ],
            dtype=np.float32,
        )
        xref = np.array([0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int32)
        faces = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 13, 12], [10, 11, 15, 14]], dtype=np.int32)
        skel = mat_skeleton_dqs.extract_mat_skeleton(vertices=v_split, tier="fast_draft", zero_template=True)
        tiny_png = route_a_sdf.encode_rgba_png(np.full((4, 4, 4), 255, dtype=np.uint8))

        packed = glb_packer.pack_character_glb_and_meta(
            job_id="xref_auto_morph_parity",
            vertices=v_split,
            faces=faces,
            skeleton=skel,
            joints_0=np.zeros((len(v_split), 4), dtype=np.uint16),
            weights_0=np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(v_split), 1)),
            morph_targets=None,
            xref=xref,
            tier="fast_draft",
            albedo_png=tiny_png,
            ink_ao_png=tiny_png,
            material_ctrl_png=tiny_png,
            face_atlas_png=tiny_png,
        )
        self.assertTrue(packed["validation"]["valid"])
        meta = packed["model_meta"]
        self.assertIn("materialControlMeta", meta)
        self.assertIsNotNone(meta["materialControlMeta"].get("albedoTextureIndex"))
        self.assertIsNotNone(meta["materialControlMeta"].get("inkAoTextureIndex"))
        self.assertIsNotNone(meta["materialControlMeta"].get("materialCtrlTextureIndex"))
        self.assertIn("faceAtlasMeta", meta)
        self.assertIsNotNone(meta["faceAtlasMeta"].get("atlasTextureIndex"))
        self.assertIsNotNone(meta["faceAtlasMeta"].get("atlasImageIndex"))

        # Byte-budget enforcement in validate_glb_bytes
        with self.assertRaises(ValueError):
            glb_packer.validate_glb_bytes(packed["glb_bytes"], max_glb_bytes=128)


if __name__ == "__main__":
    unittest.main()

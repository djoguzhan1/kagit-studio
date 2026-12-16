"""Category 2 regression & contract unit tests (`PLAN_CAT2_NEURAL_SKELETON_WEIGHTS.md`)."""
from __future__ import annotations

import io
import math
import pathlib
import sys
import unittest
import zlib
from unittest import mock

import numpy as np

PIPELINE_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

import modal_app  # noqa: E402
from pipeline import clean_stage4_rig_neural as cat2  # noqa: E402
from pipeline.mat_skeleton_dqs import deform_vertices_dqs  # noqa: E402


def _make_tube(p0, p1, r0, r1, n_seg=8, n_ring=10, label="torso"):
    p0 = np.asarray(p0, dtype=np.float32)
    p1 = np.asarray(p1, dtype=np.float32)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    ax = d / max(L, 1e-6)
    ref = np.array([0, 0, 1], dtype=np.float32) if abs(ax[2]) < 0.9 else np.array([1, 0, 0], dtype=np.float32)
    u = np.cross(ax, ref)
    u /= np.linalg.norm(u)
    w = np.cross(ax, u)
    w /= np.linalg.norm(w)
    verts = []
    quads = []
    for i in range(n_seg + 1):
        t = i / n_seg
        c = p0 + t * d
        r = r0 * (1.0 - t) + r1 * t
        for j in range(n_ring):
            ang = 2.0 * math.pi * j / n_ring
            verts.append(c + r * (math.cos(ang) * u + math.sin(ang) * w))
    for i in range(n_seg):
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            quads.append([i * n_ring + j, i * n_ring + jn, (i + 1) * n_ring + jn, (i + 1) * n_ring + j])
    return np.asarray(verts, dtype=np.float32), quads, [label] * len(verts)


def _make_apose_actor():
    parts = [
        _make_tube([0, 0.72, 0], [0, 1.32, 0], 0.14, 0.16, 10, 12, "torso"),
        _make_tube([0, 1.32, 0], [0, 1.68, 0], 0.11, 0.12, 6, 12, "head"),
        _make_tube([0.15, 1.24, 0], [0.54, 0.84, 0], 0.055, 0.042, 10, 10, "arm_l"),
        _make_tube([-0.15, 1.24, 0], [-0.54, 0.84, 0], 0.055, 0.042, 10, 10, "arm_r"),
        _make_tube([0.085, 0.74, 0], [0.10, 0.04, 0], 0.068, 0.052, 10, 10, "leg_l"),
        _make_tube([-0.085, 0.74, 0], [-0.10, 0.04, 0], 0.068, 0.052, 10, 10, "leg_r"),
    ]
    v_all, q_all, lbl_all = [], [], []
    off = 0
    for vp, qp, lp in parts:
        v_all.append(vp)
        q_all.extend([[x + off for x in q] for q in qp])
        lbl_all.extend(lp)
        off += len(vp)
    body_v = np.vstack(v_all)
    garment_v, garment_q, _ = _make_tube([0, 0.62, 0], [0, 1.30, 0], 0.165, 0.178, 10, 12, "garment")
    prop_v, prop_q, _ = _make_tube([0.55, 0.84, 0.02], [0.55, 0.02, 0.02], 0.018, 0.014, 8, 8, "prop")
    return body_v, q_all, lbl_all, garment_v, garment_q, prop_v, prop_q


class TestCat2NeuralSkeletonAndWeights(unittest.TestCase):
    def test_semantic_canonicalizer_chest_naming_and_cat4_facial_handoff(self) -> None:
        body_v, body_q, body_lbl, _, _, _, _ = _make_apose_actor()
        orig_idx = np.arange(len(body_v), dtype=np.int32)
        is_buccal = np.zeros(len(body_v), dtype=bool)

        # 1) real_3d with buccal pocket -> 32 core+tongue bones, Chest present, Spine_03 NEVER present!
        rig_3d = cat2.build_geodesic_mat_skeleton_and_weights(
            body_v,
            body_q,
            body_v,
            orig_idx,
            is_buccal,
            body_part_labels=body_lbl,
            face_mode="real_3d",
            buccal_pocket_depth_mm=24.0,
            has_buccal_pocket=True,
        )
        names = [b["name"] for b in rig_3d["bones"]]
        self.assertIn("Chest", names)
        self.assertNotIn("Spine_03", names)
        for req in (
            "Root", "Spine_01", "Spine_02", "Chest", "Neck", "Head",
            "Shoulder_L", "UpperArm_L", "LowerArm_L", "Hand_L",
            "Shoulder_R", "UpperArm_R", "LowerArm_R", "Hand_R",
            "Hip_L", "Thigh_L", "Shin_L", "Foot_L", "Toe_L",
            "Hip_R", "Thigh_R", "Shin_R", "Foot_R", "Toe_R",
            "Jaw", "Eye_L", "Eye_R",
            "Tongue_Base", "Tongue_Mid", "Tongue_Blade", "Tongue_Tip", "Tongue_Apex",
        ):
            self.assertIn(req, names)

        handoff = rig_3d["cat4_facial_handoff"]
        self.assertEqual(len(handoff["tongueBoneIndices"]), 5)
        self.assertEqual(handoff["skeletonBoneList"][handoff["headBoneIndex"]]["name"], "Head")
        self.assertEqual(handoff["skeletonBoneList"][handoff["jawBoneIndex"]]["name"], "Jaw")
        self.assertEqual(handoff["jointWorldPositions"].shape, (len(names), 3))
        self.assertEqual(handoff["inverseBindMatrices"].shape, (len(names), 4, 4))
        self.assertTrue(rig_3d["rig_meta"]["allJointsInsideMesh"])
        self.assertTrue(rig_3d["rig_meta"]["eyesOnFaceNotHat"])
        self.assertTrue(rig_3d["rig_meta"]["tongueInsideBuccalPocket"])
        self.assertFalse(rig_3d["rig_meta"]["useDqsTex"])

        # 2) artist_flat_locked -> 0 tongue bones, still emits Jaw/Eye_L/Eye_R
        rig_flat = cat2.build_geodesic_mat_skeleton_and_weights(
            body_v,
            body_q,
            body_v,
            orig_idx,
            is_buccal,
            body_part_labels=body_lbl,
            face_mode="artist_flat_locked",
            has_buccal_pocket=False,
        )
        self.assertEqual(len(rig_flat["cat4_facial_handoff"]["tongueBoneIndices"]), 0)
        self.assertEqual(rig_flat["rig_meta"]["boneCount"], 27)

    def test_10_finger_cleft_gate_zero_box_pegs_and_dqs_tex_over_64(self) -> None:
        body_v, body_q, body_lbl, _, _, _, _ = _make_apose_actor()
        orig_idx = np.arange(len(body_v), dtype=np.int32)
        is_buccal = np.zeros(len(body_v), dtype=bool)

        # Gate closed when cleft < 3.0 mm even if prongs >= 4
        with mock.patch.object(cat2, "_count_3d_hand_prongs", return_value=5):
            rig_mitten = cat2.build_geodesic_mat_skeleton_and_weights(
                body_v, body_q, body_v, orig_idx, is_buccal,
                body_part_labels=body_lbl, cleft_separation_mm=2.0,
            )
            self.assertFalse(rig_mitten["rig_meta"]["has10Fingers"])
            self.assertEqual(rig_mitten["rig_meta"]["artificialPegCount"], 0)

            # Gate open when cleft >= 3.0 mm AND >= 4 prongs on both hands -> +38 finger bones -> >64 -> useDqsTex=True!
            rig_10f = cat2.build_geodesic_mat_skeleton_and_weights(
                body_v, body_q, body_v, orig_idx, is_buccal,
                body_part_labels=body_lbl, cleft_separation_mm=3.5,
                face_mode="real_3d", has_buccal_pocket=True,
            )
            self.assertTrue(rig_10f["rig_meta"]["has10Fingers"])
            self.assertEqual(rig_10f["rig_meta"]["boneCount"], 32 + 38)
            self.assertTrue(rig_10f["rig_meta"]["useDqsTex"])
            self.assertLessEqual(rig_10f["rig_meta"]["boneCount"], cat2.MAX_DQS_TEXTURE_BONES)
            self.assertEqual(rig_10f["rig_meta"]["artificialPegCount"], 0)
            fnames = [b["name"] for b in rig_10f["bones"]]
            self.assertIn("Thumb_L_CMC", fnames)
            self.assertIn("Pinky_R_DIP", fnames)

    def test_hybrid_neural_8192_knn_garment_secondary_chains_and_rigid_prop_pinning(self) -> None:
        body_v, body_q, body_lbl, garment_v, garment_q, prop_v, _ = _make_apose_actor()
        orig_idx = np.arange(len(body_v), dtype=np.int32)
        is_buccal = np.zeros(len(body_v), dtype=bool)

        # Sample exact 8,192 points (ZERO pytorch3d!)
        pc = cat2.sample_surface_points_8192(body_v, body_q, part_labels=body_lbl, seed=42)
        self.assertEqual(pc["points"].shape, (8192, 3))
        self.assertEqual(pc["normals"].shape, (8192, 3))
        self.assertTrue(np.all(np.isfinite(pc["points"])))

        # Synthesize realistic mock Seed3D/Puppeteer neural output (24 raw joints + 8192 skin probs)
        raw_j = np.array([
            [0.0, 0.78, 0.0], [0.0, 1.00, 0.0], [0.0, 1.24, 0.0], [0.0, 1.34, 0.0], [0.0, 1.52, 0.0],
            [0.18, 1.23, 0.0], [0.35, 1.04, 0.0], [0.52, 0.85, 0.0],
            [-0.18, 1.23, 0.0], [-0.35, 1.04, 0.0], [-0.52, 0.85, 0.0],
            [0.09, 0.72, 0.0], [0.095, 0.38, 0.0], [0.10, 0.06, 0.0],
            [-0.09, 0.72, 0.0], [-0.095, 0.38, 0.0], [-0.10, 0.06, 0.0],
        ], dtype=np.float32)
        raw_p = np.array([-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 12, 0, 14, 15], dtype=np.int32)
        d_mat = np.linalg.norm(pc["points"][:, None, :] - raw_j[None, :, :], axis=2)
        raw_w = np.exp(-((d_mat / 0.16) ** 2)).astype(np.float32)
        raw_w /= np.maximum(raw_w.sum(axis=1, keepdims=True), 1e-8)

        neural_res = {
            "backend": "puppeteer",
            "method": "PuppeteerNeural+Biharmonic",
            "raw_joints": raw_j,
            "raw_parents": raw_p,
            "sample_points": pc["points"],
            "sample_normals": pc["normals"],
            "sample_part_labels": pc["part_labels"],
            "raw_skin_probs": raw_w,
        }

        coattail_body_mask = (body_v[:, 1] < 0.82) & (body_v[:, 1] > 0.70) & (np.abs(body_v[:, 0]) < 0.15)
        coattail_garment_mask = garment_v[:, 1] < 0.85
        rig = cat2.build_geodesic_mat_skeleton_and_weights(
            body_v,
            body_q,
            body_v,
            orig_idx,
            is_buccal,
            neural_result=neural_res,
            body_part_labels=body_lbl,
            prop_segments=[{"id": "held_prop_0", "attach_bone_hint": "Hand_L"}],
            prop_submeshes={"held_prop_0": prop_v},
            garment_submesh={
                "verts": garment_v,
                "faces": garment_q,
                "secondary_vertex_masks": {"coattail_l": coattail_garment_mask},
            },
            secondary_part_masks={"coattail_l": coattail_body_mask},
            face_mode="real_3d",
            has_buccal_pocket=True,
        )
        m = rig["rig_meta"]
        self.assertEqual(m["method"], "PuppeteerNeural+Biharmonic")
        self.assertLessEqual(m["maxWeightNormError"], 1e-6)
        self.assertLessEqual(m["dqsRestResidual"], 1e-4)
        self.assertEqual(m["secondaryChainCount"], 1)
        self.assertEqual(m["propBoneCount"], 1)
        self.assertEqual(len(rig["secondaryChains"]), 1)
        self.assertEqual(len(rig["secondaryChains"][0]["boneIds"]), 3)

        # Verify rigid prop submesh is 100% bound [1, 0, 0, 0] to Prop_held_prop_0
        prop_skin = rig["submesh_skinning"]["HeroProp:held_prop_0"]
        prop_bidx = rig["bone_index_by_name"]["Prop_held_prop_0"]
        self.assertTrue(np.all(prop_skin["joints_0"][:, 0] == prop_bidx))
        self.assertTrue(np.allclose(prop_skin["weights_0"][:, 0], 1.0))
        self.assertTrue(np.allclose(prop_skin["weights_0"][:, 1:], 0.0))

        # Verify smooth shoulder transition (<0.30 at deltoid) AND near-zero forearm/hand bleed onto torso (<0.05)!
        torso_mask = np.array([lbl == "torso" for lbl in body_lbl])
        upper_arm_bones = {rig["bone_index_by_name"][k] for k in ("UpperArm_L", "UpperArm_R")}
        distal_arm_bones = {rig["bone_index_by_name"][k] for k in ("LowerArm_L", "Hand_L", "LowerArm_R", "Hand_R")}
        torso_j = rig["joints_orig"][torso_mask]
        torso_w = rig["weights_orig"][torso_mask]
        max_upper_on_torso = max(
            (float(torso_w[torso_j == b].max()) for b in upper_arm_bones if np.any(torso_j == b)),
            default=0.0,
        )
        max_distal_on_torso = max(
            (float(torso_w[torso_j == b].max()) for b in distal_arm_bones if np.any(torso_j == b)),
            default=0.0,
        )
        self.assertLess(max_upper_on_torso, 0.30)
        self.assertLess(max_distal_on_torso, 0.05)

    def test_fail_closed_stage4_rig_error_and_license_quarantine(self) -> None:
        with self.assertRaises(cat2.Stage4RigError):
            cat2.resolve_neural_rig_backend("invalid_engine")

        with self.assertRaises(cat2.Stage4RigError):
            cat2._validate_raw_neural_output(
                np.full((10, 3), np.nan, dtype=np.float32),
                np.arange(10, dtype=np.int32) - 1,
                np.ones((100, 10), dtype=np.float32),
                100,
            )

        # Corrupt weight sum -> fail-closed STAGE4_RIG_FAILED
        with self.assertRaises(cat2.Stage4RigError):
            cat2.verify_submesh_dqs_weights_and_rest_residual(
                np.zeros((4, 3), dtype=np.float32),
                np.zeros((4, 4), dtype=np.uint16),
                np.full((4, 4), 0.1, dtype=np.float32),  # sum = 0.4 != 1.0!
                27,
            )

        # License quarantine & zero banned imports in Cat 2 module
        self.assertTrue(modal_app.assert_license_quarantine(require_no_bpy=True)["passed"])
        src = (PIPELINE_ROOT / "pipeline" / "clean_stage4_rig_neural.py").read_text(encoding="utf-8")
        for banned in ("import bpy", "import pymeshlab", "import nvdiffrast", "import pytorch3d", "import smplx"):
            self.assertNotIn(banned, src)

    def test_modal_stage4a_container_reconciled_billing_and_orchestrator_wiring(self) -> None:
        self.assertAlmostEqual(modal_app.L4_ALL_IN_USD_PER_SEC, 0.00029392, places=8)
        self.assertAlmostEqual(modal_app.L40S_CPU_RAM_USD_PER_SEC, 0.00012344, places=8)
        self.assertAlmostEqual(modal_app.L40S_ALL_IN_USD_PER_SEC, 0.00067644, places=8)
        self.assertEqual(modal_app._CLEAN_STAGE4A_L4_FN_KWARGS["gpu"], "L4")
        self.assertEqual(modal_app._CLEAN_STAGE4A_L4_FN_KWARGS["cpu"], 4.0)
        self.assertEqual(modal_app._CLEAN_STAGE4A_L4_FN_KWARGS["memory"], 16384)
        self.assertEqual(modal_app._CLEAN_STAGE4A_L4_FN_KWARGS["timeout"], 60)
        self.assertNotIn("enable_memory_snapshot", modal_app._CLEAN_STAGE4A_L4_FN_KWARGS)
        self.assertTrue(hasattr(modal_app, "clean_stage4a_neural_rig_l4"))

        m_src = (PIPELINE_ROOT / "modal_app.py").read_text(encoding="utf-8")
        self.assertIn('repo_id="Seed3D/Puppeteer"', m_src)
        self.assertIn("/opt/PuppeteerInfer", m_src)
        self.assertIn("/opt/UniRigInfer", m_src)
        self.assertIn('"KAGIT_NEURAL_RIG_BACKEND": "puppeteer"', m_src)

        # Mocked orchestrator test verifying Stage 4A L4 spawns after Stage 3 and feeds Stage 4!
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGBA", (64, 64), (200, 180, 160, 255)).save(buf, format="PNG")
        dummy_png = buf.getvalue()

        npz_buf = io.BytesIO()
        np.savez(
            npz_buf,
            raw_joints=np.zeros((18, 3), dtype=np.float32),
            raw_parents=np.arange(18, dtype=np.int32) - 1,
            sample_points=np.zeros((8192, 3), dtype=np.float32),
            sample_normals=np.ones((8192, 3), dtype=np.float32),
            raw_skin_probs=np.full((8192, 18), 1.0 / 18.0, dtype=np.float32),
        )
        neural_blob = zlib.compress(npz_buf.getvalue(), level=1)

        class _FakeCall:
            def __init__(self, res):
                self._res = res
            def get(self, timeout=None):
                return self._res

        s1_mock = mock.MagicMock()
        s1_mock.spawn.return_value = _FakeCall({
            "cel_pngs": {0: dummy_png},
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
        s4a_mock = mock.MagicMock()
        s4a_mock.spawn.return_value = _FakeCall({
            "backend": "puppeteer",
            "method": "PuppeteerNeural+Biharmonic",
            "neural_blob": neural_blob,
            "peakVramGb": 6.2,
            "elapsedSeconds": 3.4,
            "billing": {"gpuCostUsd": 0.0009, "actualCpuCostUsd": 0.0003, "totalCostUsd": 0.0012},
        })

        captured_s4_kwargs: dict = {}

        def _fake_s4(*args, **kwargs):
            captured_s4_kwargs.update(kwargs)
            return {"glb_bytes": b"glTF", "summary": {"albedo": {}, "rig": {"method": "PuppeteerNeural+Biharmonic", "boneCount": 32}, "glb": {"glbVerify": {}, "vram": {}}}}

        raw_orch = modal_app.unwrap_modal_fn(modal_app.clean_hero_parallel_orchestrator_cpu)
        with (
            mock.patch.object(modal_app, "clean_stage1_multiview_sam2_l4", s1_mock),
            mock.patch.object(modal_app, "clean_stage2_trellis2_l40s", s2_mock),
            mock.patch.object(modal_app, "clean_hero_cpu_stage3_remesh", s3_mock),
            mock.patch.object(modal_app, "clean_stage4a_neural_rig_l4", s4a_mock),
            mock.patch("pipeline.clean_stage4_uv_albedo_rig_glb.run_stage4_uv_albedo_rig_glb", _fake_s4),
        ):
            res = raw_orch(
                dummy_png,
                route="route_b_cartoon",
                tier="hero_3d",
                apose_mode="skip",
                enable_stage4a_neural_rig=True,
                neural_rig_backend="puppeteer",
            )
        self.assertEqual(s4a_mock.spawn.call_count, 1)
        self.assertIsNotNone(captured_s4_kwargs.get("stage4a_neural_result"))
        self.assertEqual(captured_s4_kwargs["stage4a_neural_result"]["method"], "PuppeteerNeural+Biharmonic")
        self.assertAlmostEqual(res["timings"]["stage4aL4Sec"], 3.4, places=2)
        self.assertGreater(res["billing"]["stage4aL4"]["gpuCostUsd"], 0.0)

    def test_glb_extras_preserves_neural_method_secondary_chains_and_use_dqs_tex(self):
        import json
        import struct
        from pipeline.clean_stage4_uv_albedo_rig_glb import pack_and_verify_glb

        verts, quads, body_lbl, _, _, _, _ = _make_apose_actor()
        n_v = len(verts)
        tris = np.asarray(
            [t for q in quads for t in ([q[0], q[1], q[2]], [q[0], q[2], q[3]])],
            dtype=np.int32,
        )
        normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n_v, 1))
        uv = np.zeros((n_v, 2), dtype=np.float32)
        orig_idx = np.arange(n_v, dtype=np.int32)
        is_buccal = np.zeros(n_v, dtype=bool)
        is_hf = np.zeros(n_v, dtype=np.float32)
        ink_w = np.zeros(n_v, dtype=np.float32)

        cape_mask = (verts[:, 1] > 0.72) & (verts[:, 1] < 1.25) & (verts[:, 2] < -0.02)
        with mock.patch.object(cat2, "_count_3d_hand_prongs", return_value=5):
            rig = cat2.build_geodesic_mat_skeleton_and_weights(
                verts,
                quads,
                verts,
                orig_idx,
                is_buccal,
                body_part_labels=body_lbl,
                secondary_part_masks={"cape_main": cape_mask},
                cleft_separation_mm=3.8,
                has10_fingers_hint=True,
                face_mode="real_3d",
                buccal_pocket_depth_mm=20.0,
                has_buccal_pocket=True,
            )
        self.assertGreater(rig["rig_meta"]["boneCount"], 64)
        self.assertTrue(rig["rig_meta"]["useDqsTex"])
        rig["rig_meta"]["method"] = "PuppeteerNeural+Biharmonic"

        albedo = np.full((64, 64, 3), 220, dtype=np.uint8)
        glb_bytes, glb_meta = pack_and_verify_glb(
            verts,
            normals,
            uv,
            normals,
            is_hf,
            ink_w,
            tris,
            rig,
            albedo,
            {"isWatertight": True, "quadCount": len(quads), "quadRatio": 1.0, "buccalPocketDepthMm": 20.0},
            {"spluMatrixSize": n_v},
        )
        c0_len = struct.unpack("<I", glb_bytes[12:16])[0]
        gltf = json.loads(glb_bytes[20 : 20 + c0_len].decode("utf-8").strip())
        extras = gltf["asset"]["extras"]
        self.assertEqual(extras["skeleton"]["method"], "PuppeteerNeural+Biharmonic")
        self.assertTrue(extras["skeleton"]["has10Fingers"])
        self.assertGreaterEqual(len(extras["skeleton"]["secondaryChains"]), 1)
        self.assertAlmostEqual(extras["meshStats"]["cleftSeparationMm"], 3.8, places=2)
        self.assertTrue(extras["skinning"]["useDqsTex"])
        self.assertLessEqual(extras["skinning"]["dqsRestResidual"], 1e-4)
        self.assertTrue(glb_meta["glbVerify"]["useDqsTex"])


if __name__ == "__main__":
    unittest.main()

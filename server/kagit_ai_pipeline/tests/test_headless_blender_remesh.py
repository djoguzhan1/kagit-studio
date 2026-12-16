"""
Unit tests for KÂĞIT Headless Blender Remesh Pipeline (Dry-Run & Specifications).
Verifies:
1. Zero-Template Invariant enforcement (rejects base mesh templates).
2. Quad deformation score calculation ($Q_{deform} \ge 0.99$).
3. Pure Python geometry validation (vertex/face count, manifoldness, watertightness).
4. Boundary-Stitched Buccal Tube bridge loops simulation (CSG boolean forbidden).
5. ModelMeta3D contract compliance (Disney / @hat_rigs parity invariants).
6. HeadlessBlenderRemesher controller dry-run execution without bpy.
"""

from __future__ import annotations

import inspect
import sys
import time
import unittest
from pathlib import Path

# Ensure server/kagit_ai_pipeline is in sys.path
PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from pipeline.headless_blender_remesh import (
    validate_zero_template_flag,
    calculate_quad_deformation_index,
    validate_geometry,
    simulate_buccal_tube_bridge_loops,
    generate_bones_hierarchy,
    generate_model_meta,
    HeadlessBlenderRemesher,
    run_headless_remesh,
    run_blender_with_qf_watchdog,
    run_cpu_facial_topology_surgery,
    _count_eyeball_orbital_clip_verts,
    Q_DEFORM_THRESHOLD,
    MIN_CLEFT_SEPARATION_MM,
    BUCCAL_POCKET_DEPTH_MM,
    BUCCAL_POCKET_MIN_DEPTH_MM,
    BUCCAL_POCKET_MAX_DEPTH_MM,
    SKINNING_METHOD,
    HAS_BPY,
)


class TestHeadlessBlenderRemesh(unittest.TestCase):
    """Test suite verifying the Headless Blender Remesh specifications and contracts."""

    def test_zero_template_invariant(self):
        """Zero-Template must be strictly true; false values must raise ValueError."""
        self.assertTrue(validate_zero_template_flag(True))
        with self.assertRaises(ValueError):
            validate_zero_template_flag(False)

    def test_quad_deformation_index_calculation(self):
        """Validates Q_deform = quads / total_faces calculation and >= 0.99 threshold."""
        # 100 quads
        pure_quads = [[0, 1, 2, 3] for _ in range(100)]
        q_score = calculate_quad_deformation_index(pure_quads)
        self.assertEqual(q_score, 1.0)
        self.assertGreaterEqual(q_score, Q_DEFORM_THRESHOLD)

        # 99 quads, 1 tri -> 0.99
        quads_with_one_tri = [[0, 1, 2, 3] for _ in range(99)] + [[0, 1, 2]]
        q_score_99 = calculate_quad_deformation_index(quads_with_one_tri)
        self.assertAlmostEqual(q_score_99, 0.99, places=2)
        self.assertGreaterEqual(q_score_99, Q_DEFORM_THRESHOLD)

        # 80 quads, 20 tris -> 0.80 (below threshold)
        tri_heavy = [[0, 1, 2, 3] for _ in range(80)] + [[0, 1, 2] for _ in range(20)]
        q_score_low = calculate_quad_deformation_index(tri_heavy)
        self.assertAlmostEqual(q_score_low, 0.80, places=2)
        self.assertLess(q_score_low, Q_DEFORM_THRESHOLD)

    def test_validate_geometry_cube(self):
        """Verifies topological analysis of a simple watertight manifold quad cube."""
        # Standard unit cube with 8 vertices and 6 quad faces
        cube_verts = [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]
        ]
        cube_faces = [
            [0, 1, 2, 3],  # bottom
            [4, 5, 6, 7],  # top
            [0, 1, 5, 4],  # front
            [2, 3, 7, 6],  # back
            [0, 3, 7, 4],  # left
            [1, 2, 6, 5],  # right
        ]

        result = validate_geometry(cube_verts, cube_faces)
        self.assertEqual(result["vertex_count"], 8)
        self.assertEqual(result["face_count"], 6)
        self.assertEqual(result["quad_ratio"], 1.0)
        self.assertTrue(result["is_manifold"])
        self.assertTrue(result["is_watertight"])
        self.assertEqual(result["boundary_edges"], 0)
        self.assertEqual(result["non_manifold_edges"], 0)

    def test_validate_geometry_degenerate_rejection(self):
        """Verifies that degenerate geometry (< 4 vertices or faces) is rejected."""
        with self.assertRaises(ValueError):
            validate_geometry([[0, 0, 0]], [[0, 0, 0]])

    def test_buccal_tube_bridge_loops_simulation(self):
        """
        Verifies Boundary-Stitched Buccal Tube loop bridging:
        - Must connect matching loops without using CSG boolean.
        - Clamps depth to 25.0 - 35.0 mm.
        """
        mouth_loop = list(range(0, 16))
        tube_rim = list(range(16, 32))

        # Standard depth
        res = simulate_buccal_tube_bridge_loops(mouth_loop, tube_rim, depth_mm=28.0)
        self.assertTrue(res["stitched"])
        self.assertFalse(res["csg_boolean_used"])
        self.assertEqual(res["method"], "bmesh.ops.bridge_loops")
        self.assertEqual(res["bridge_quad_count"], 16)
        self.assertEqual(res["depth_mm"], 28.0)
        self.assertTrue(res["is_watertight"])

        # Depth clamping: below min (8 mm -> 12.0 mm)
        res_shallow = simulate_buccal_tube_bridge_loops(mouth_loop, tube_rim, depth_mm=8.0)
        self.assertEqual(res_shallow["depth_mm"], BUCCAL_POCKET_MIN_DEPTH_MM)

        # Depth clamping: above max (45 mm -> 35.0 mm)
        res_deep = simulate_buccal_tube_bridge_loops(mouth_loop, tube_rim, depth_mm=45.0)
        self.assertEqual(res_deep["depth_mm"], BUCCAL_POCKET_MAX_DEPTH_MM)

    def test_buccal_tube_bridge_loops_mismatch_rejection(self):
        """Vertex count mismatch between mouth and tube rims must be rejected."""
        mouth_loop = [0, 1, 2, 3]
        tube_rim = [4, 5, 6]  # 4 vs 3
        with self.assertRaises(ValueError):
            simulate_buccal_tube_bridge_loops(mouth_loop, tube_rim)

        # Loop with < 3 vertices
        with self.assertRaises(ValueError):
            simulate_buccal_tube_bridge_loops([0, 1], [2, 3])

    def test_model_meta_3d_contract_compliance(self):
        """
        Verifies ModelMeta3D payload complies with Disney / @hat_rigs parity standards:
        - Q_deform >= 0.99
        - cleftSeparationMm >= 3.0 mm
        - DQS skinning method
        - 10 fingers and TMJ jaw kinematics
        """
        meta_hero = generate_model_meta(job_id="test_hero_job", tier="hero_3d", cleft_separation_mm=3.5)
        self.assertEqual(meta_hero["jobId"], "test_hero_job")
        self.assertEqual(meta_hero["qualityTier"], "hero_90_99")
        self.assertTrue(meta_hero["zeroTemplate"])

        # Mesh Stats
        mesh_stats = meta_hero["meshStats"]
        self.assertGreaterEqual(mesh_stats["deformZoneQuadPercent"], 99.0)
        self.assertGreaterEqual(mesh_stats["cleftSeparationMm"], MIN_CLEFT_SEPARATION_MM)
        self.assertTrue(mesh_stats["isWatertight"])
        self.assertTrue(mesh_stats["hasBuccalPocket"])

        # Skeleton Kinematics
        skeleton = meta_hero["skeleton"]
        self.assertTrue(skeleton["has10Fingers"])
        self.assertTrue(skeleton["hasTmjJaw"])
        self.assertGreaterEqual(skeleton["boneCount"], 50)
        self.assertEqual(skeleton["fingerBoneCount"], 39)

        # Skinning & Shaders
        skinning = meta_hero["skinning"]
        self.assertEqual(skinning["method"], SKINNING_METHOD)
        self.assertLessEqual(skinning["maxInfluencesPerVertex"], 4)
        self.assertTrue(skinning["weightsNormalized"])

        shaders = meta_hero["shaderRequirements"]
        self.assertEqual(shaders["celRampSteps"], 3)
        self.assertTrue(shaders["requiresSmoothNormalsTexCoord1"])

    def test_headless_blender_remesher_dry_run(self):
        """Verifies HeadlessBlenderRemesher executes dry-run simulation successfully."""
        remesher = HeadlessBlenderRemesher(use_gpu=False)
        meta = remesher.process_job(
            job_id="dry_run_001",
            tier="fast_draft",
            zero_template=True,
            cleft_separation_mm=3.2,
        )
        self.assertEqual(meta["jobId"], "dry_run_001")
        self.assertEqual(meta["qualityTier"], "camouflaged_75_85")
        self.assertGreaterEqual(meta["meshStats"]["deformZoneQuadPercent"], 99.0)

        # Rejection on zero_template=False
        with self.assertRaises(ValueError):
            remesher.process_job(
                job_id="dry_run_fail",
                tier="hero_3d",
                zero_template=False,
            )

    def test_run_headless_remesh_helper(self):
        """Verifies top-level run_headless_remesh entrypoint."""
        meta = run_headless_remesh(job_id="helper_test", tier="hero_3d", zero_template=True)
        self.assertIn("jobId", meta)
        self.assertEqual(meta["jobId"], "helper_test")

    def test_watchdog_concurrent_stderr_flood_no_deadlock_and_pre_qf_fallback(self):
        """
        Verifies:
        1. Default total_timeout_sec <= 45.0.
        2. 200 KB stderr flood before QF_START completes without OS pipe deadlock.
        3. Pre-QF_START hang kills primary and triggers cmd_fallback with bounded timeout.
        """
        sig = inspect.signature(run_blender_with_qf_watchdog)
        default_timeout = float(sig.parameters["total_timeout_sec"].default)
        self.assertLessEqual(default_timeout, 45.0)

        # 1. 200 KB stderr flood + QF_START + QF_DONE must succeed cleanly in < 3s
        flood_script = (
            "import sys\n"
            "sys.stderr.write('E' * 210000 + '\\n')\n"
            "sys.stderr.flush()\n"
            "print('KAGIT_STAGE:QF_START', flush=True)\n"
            "print('KAGIT_STAGE:QF_DONE', flush=True)\n"
        )
        ok_fb_script = "print('FALLBACK_OK', flush=True)\n"
        t0 = time.monotonic()
        res_flood = run_blender_with_qf_watchdog(
            cmd_primary=[sys.executable, "-c", flood_script],
            cmd_fallback=[sys.executable, "-c", ok_fb_script],
            qf_timeout_sec=2.0,
            total_timeout_sec=6.0,
        )
        elapsed = time.monotonic() - t0
        self.assertFalse(res_flood["used_fallback"])
        self.assertEqual(res_flood["returncode"], 0)
        self.assertGreaterEqual(len(res_flood["stderr"]), 200_000)
        self.assertLess(elapsed, 4.0)

        # 2. Pre-QF_START hang triggers fallback well inside total_timeout_sec
        hang_script = "import time; time.sleep(10.0)\n"
        t1 = time.monotonic()
        res_pre_qf = run_blender_with_qf_watchdog(
            cmd_primary=[sys.executable, "-c", hang_script],
            cmd_fallback=[sys.executable, "-c", ok_fb_script],
            qf_timeout_sec=0.5,
            total_timeout_sec=1.2,
        )
        elapsed_pre = time.monotonic() - t1
        self.assertTrue(res_pre_qf["used_fallback"])
        self.assertTrue(res_pre_qf.get("pre_qf_watchdog_triggered"))
        self.assertIn("FALLBACK_OK", res_pre_qf["stdout"])
        self.assertLess(elapsed_pre, 2.5)

    def test_chibi_merged_keeps_separate_eye_and_mouth_sockets_and_orbital_clip_zero(self):
        """
        Verifies chibi_merged == True preserves separate eye_l, eye_r, and mouth sockets,
        computes actual eyeball orbital rim clipping (0 after Z-clearance), and honest PSD meta.
        """
        res = run_cpu_facial_topology_surgery(
            tier="hero_3d",
            local_head_z_mm=110.0,
            chibi_mode=True,
        )
        srep = res["surgeryReport"]
        self.assertTrue(srep["chibiMerged"])
        self.assertGreaterEqual(srep["eyeSocketCount"], 2)
        self.assertEqual(srep["mouthSocketCount"], 1)
        self.assertEqual(srep["eyeballLidClipVerts"], 0)

        # Verify _count_eyeball_orbital_clip_verts detects forward clipping honestly
        import numpy as np
        rim_pts = np.array([[0.0, 0.0, 0.05], [0.02, 0.0, 0.048], [0.0, 0.02, 0.048], [-0.02, 0.0, 0.048]], dtype=np.float64)
        protruding_eb = np.array([[0.0, 0.0, 0.060], [0.005, 0.0, 0.055]], dtype=np.float64)
        cnt, max_ex = _count_eyeball_orbital_clip_verts(protruding_eb, rim_pts, (0.0, 0.0, 0.04))
        self.assertGreater(cnt, 0)
        self.assertGreater(max_ex, 0.0)

        # Honest PSD metadata
        meta_no_psd = generate_model_meta(job_id="psd_off", tier="hero_3d", include_psd_correctives=False)
        self.assertFalse(meta_no_psd["skinning"]["hasPsdMorphs"])
        self.assertEqual(meta_no_psd["skinning"]["psdCorrectiveNames"], [])
        self.assertEqual(meta_no_psd["blendshapes"]["psdCorrectiveNames"], [])

        meta_with_psd = generate_model_meta(job_id="psd_on", tier="hero_3d", include_psd_correctives=True)
        self.assertTrue(meta_with_psd["skinning"]["hasPsdMorphs"])
        self.assertGreater(len(meta_with_psd["skinning"]["psdCorrectiveNames"]), 0)
        self.assertEqual(meta_with_psd["blendshapes"]["psdCorrectiveNames"], meta_with_psd["skinning"]["psdCorrectiveNames"])

    def test_wide_shoulders_do_not_inflate_head_radius_or_float_brows(self) -> None:
        import numpy as np
        from pipeline.headless_blender_remesh import _build_cube_sphere_quads, run_cpu_facial_topology_surgery

        # Build a full-body mesh with wide shoulders at y = 1.25..1.35 (which is >= 0.78*1.65 = 1.287)
        # and a normal cranium at y = 1.40..1.65 (width ~ 0.22 m)
        body_v, body_f = _build_cube_sphere_quads(center=(0.0, 0.72, 0.0), radii=(0.50, 0.65, 0.14), n_sub=4)
        head_v, head_f = _build_cube_sphere_quads(center=(0.0, 1.52, 0.0), radii=(0.11, 0.13, 0.11), n_sub=5)
        offset = len(body_v)
        all_v = np.vstack([body_v, head_v])
        all_f = list(body_f) + [[idx + offset for idx in f] for f in head_f]

        res = run_cpu_facial_topology_surgery(vertices=all_v, faces=all_f, tier="hero_3d", route="route_b_cartoon")
        v_out = res["vertices"]
        f_out = res["faces"]
        fac_mask = res["facialFaceMask"]
        fac_verts = np.unique(np.asarray([f_out[i] for i in range(len(f_out)) if fac_mask[i]], dtype=np.int32).reshape(-1))
        self.assertGreater(len(fac_verts), 0)
        # Facial parts (brows, eyes, teeth, tongue) must stay inside the cranium [1.38, 1.66], NEVER drop to 1.32 collar or float above 1.66
        self.assertGreaterEqual(float(v_out[fac_verts, 1].min()), 1.38)
        self.assertLessEqual(float(v_out[fac_verts, 1].max()), 1.66)

    def test_solid_outer_shell_reconstructs_watertight_and_preserves_cleft(self) -> None:
        import os
        import tempfile
        import trimesh
        from pipeline.headless_blender_remesh import VOXEL_SIZE_HERO_M, _reconstruct_solid_outer_shell_ply

        # Build a broken multi-shell + inverted-winding body next to a separated limb/cane (>= 30mm gap)
        outer_body = trimesh.creation.box(extents=[0.16, 0.24, 0.12])
        inner_shell = trimesh.creation.box(extents=[0.10, 0.16, 0.08])
        inner_shell.invert()  # inverted internal wall simulating O-Voxel double-shell
        # Remove 1 face from outer_body so it is open / non-watertight
        open_body = trimesh.Trimesh(vertices=outer_body.vertices, faces=outer_body.faces[:-1], process=False)
        cane = trimesh.creation.box(extents=[0.04, 0.24, 0.04])
        cane.apply_translation([0.14, 0.0, 0.0])  # 40 mm gap between body (+0.08) and cane (+0.12)
        broken = trimesh.util.concatenate([open_body, inner_shell, cane])

        with tempfile.TemporaryDirectory(prefix="kagit_solid_test_") as td:
            in_ply = os.path.join(td, "broken_in.ply")
            out_ply = os.path.join(td, "solid_out.ply")
            broken.export(in_ply)
            res = _reconstruct_solid_outer_shell_ply(in_ply, out_ply, voxel_size_m=VOXEL_SIZE_HERO_M)
            self.assertTrue(res["reconstructed"])
            self.assertTrue(res["is_watertight"])
            self.assertTrue(res["is_winding_consistent"])
            self.assertEqual(res["components"], 2)  # body and separated cane stay cleanly separated
            self.assertGreater(res["volume"], 0.0040)

    def test_strict_quadriflow_has_no_0085_or_solidify_and_blocks_watchdog_fallback(self) -> None:
        import os
        import sys
        from pathlib import Path
        from pipeline.headless_blender_remesh import (
            VOXEL_SIZE_DRAFT_M,
            VOXEL_SIZE_HERO_M,
            run_blender_with_qf_watchdog,
        )

        self.assertAlmostEqual(VOXEL_SIZE_HERO_M, 0.0040, places=6)
        self.assertAlmostEqual(VOXEL_SIZE_DRAFT_M, 0.0048, places=6)

        src_path = Path(__file__).resolve().parent.parent / "pipeline" / "headless_blender_remesh.py"
        src_text = src_path.read_text(encoding="utf-8")
        self.assertNotIn("SolidifyManifoldPrep", src_text)
        self.assertNotIn("SolidifyRecover", src_text)
        self.assertNotIn("QFRecoveryVoxel", src_text)
        self.assertNotIn("voxel_size = 0.0085", src_text)

        prev = os.environ.get("KAGIT_STRICT_QUADRIFLOW")
        os.environ["KAGIT_STRICT_QUADRIFLOW"] = "1"
        try:
            cmd_fail = [sys.executable, "-c", "import sys; sys.exit(1)"]
            cmd_fb = [sys.executable, "-c", "print('SHOULD_NEVER_RUN')"]
            with self.assertRaises(RuntimeError) as ctx:
                run_blender_with_qf_watchdog(cmd_fail, cmd_fb, qf_timeout_sec=2.0, total_timeout_sec=5.0)
            self.assertIn("KAGIT_STRICT_QUADRIFLOW=1", str(ctx.exception))
        finally:
            if prev is None:
                os.environ.pop("KAGIT_STRICT_QUADRIFLOW", None)
            else:
                os.environ["KAGIT_STRICT_QUADRIFLOW"] = prev


if __name__ == "__main__":
    unittest.main()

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

import unittest
from pathlib import Path
import sys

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

        # Depth clamping: below min (20 mm -> 25.0 mm)
        res_shallow = simulate_buccal_tube_bridge_loops(mouth_loop, tube_rim, depth_mm=20.0)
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


if __name__ == "__main__":
    unittest.main()

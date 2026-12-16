"""Unit tests for Route A Zero-GPU CPU Medial Axis & SDF Quad Mesher (`route_a_sdf.py`)."""

from __future__ import annotations

import io
import os
import sys
import unittest

import numpy as np
from PIL import Image

PIPELINE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PIPELINE_ROOT not in sys.path:
    sys.path.insert(0, PIPELINE_ROOT)

from pipeline.route_a_sdf import (  # noqa: E402
    apply_c2_quintic_cross_layering,
    build_bishop_filleted_limb_tube,
    compute_exact_edt,
    extract_route_a_medial_graph,
    generate_5x2_face_atlas_png,
    generate_route_a_control_textures,
    match_4way_junction,
    prune_blum_residual_spurs,
    synthesize_sdf_quad_mesh,
)


def _make_stick_mask(h: int = 192, w: int = 160) -> np.ndarray:
    mask = np.zeros((h, w), dtype=bool)
    cx = w // 2
    yy, xx = np.mgrid[0:h, 0:w]
    # Circular head
    mask |= ((yy - 40) ** 2 + (xx - cx) ** 2) <= 18 ** 2
    # Torso spine
    mask |= (np.abs(xx - cx) <= 3) & (yy >= 54) & (yy <= 115)
    # Arms
    mask |= (np.abs(yy - 72) <= 3) & (xx >= cx - 44) & (xx <= cx + 44)
    # Legs
    for sign in (-1, 1):
        for t in np.linspace(0.0, 1.0, 80):
            ly = int(round(115 + t * 55))
            lx = int(round(cx + sign * t * 28))
            mask[max(0, ly - 3) : min(h, ly + 4), max(0, lx - 3) : min(w, lx + 4)] = True
    return mask


class TestRouteASdfPipeline(unittest.TestCase):
    def test_blum_spur_prune_removes_tiny_hair_spurs(self) -> None:
        r_px = np.full((64, 64), 3.0, dtype=np.float32)
        short_pts = [(10, 10), (10, 11), (10, 12)]
        long_pts = [(20, y) for y in range(10, 40)]
        branches = [
            {"points_yx": short_pts, "length_px": 2.0, "is_leaf": True},
            {"points_yx": long_pts, "length_px": 29.0, "is_leaf": True},
        ]
        kept = prune_blum_residual_spurs(branches, r_px=r_px, r_stroke=2.5, shape_hw=(64, 64))
        self.assertEqual(len(kept), 1)
        self.assertGreater(kept[0]["length_px"], 10.0)

    def test_4way_junction_matches_neck_kissing_opposite_pair(self) -> None:
        tangents = np.array(
            [
                [0.0, 1.0],   # upward torso->head
                [0.0, -1.0],  # downward torso
                [-1.0, 0.0],  # left arm
                [1.0, 0.0],   # right arm
            ],
            dtype=np.float32,
        )
        radii = np.array([3.5, 4.0, 3.0, 3.0], dtype=np.float32)
        flags = np.array([False, False, False, False], dtype=bool)
        res = match_4way_junction(tangents, radii, flags, neck_width=6.0)
        pairing = res["best_pairing"]
        self.assertEqual(len(pairing), 2)
        pair_sets = {frozenset(p) for p in pairing}
        self.assertEqual(pair_sets, {frozenset({0, 1}), frozenset({2, 3})})
        self.assertTrue(res["is_x_split"])

    def test_c2_quintic_cross_layering_vanishes_at_endpoints(self) -> None:
        r1 = 0.04
        r2 = 0.04
        limb_len = 0.5
        self.assertAlmostEqual(apply_c2_quintic_cross_layering(0.0, 0.25, r1, r2, limb_len), 0.0, places=6)
        self.assertAlmostEqual(apply_c2_quintic_cross_layering(1.0, 0.25, r1, r2, limb_len), 0.0, places=6)
        mid = apply_c2_quintic_cross_layering(0.25, 0.25, r1, r2, limb_len, sign=1.0)
        self.assertGreater(mid, 0.0)

    def test_bishop_filleted_limb_tube_builds_quads(self) -> None:
        pts = np.array([[0.0, 0.0, 0.0], [0.0, 0.25, 0.05], [0.0, 0.5, 0.0]], dtype=np.float32)
        radii = np.array([0.04, 0.035, 0.03], dtype=np.float32)
        out = build_bishop_filleted_limb_tube(pts, radii)
        self.assertGreaterEqual(len(out), 1)
        verts, faces = out[0]
        self.assertEqual(verts.ndim, 2)
        self.assertEqual(verts.shape[1], 3)
        self.assertEqual(faces.ndim, 2)
        self.assertEqual(faces.shape[1], 4)
        self.assertGreater(len(verts), 10)
        self.assertGreater(len(faces), 6)

    def test_face_atlas_5x2_and_control_textures_and_sdf_quad_mesh(self) -> None:
        atlas_bytes, meta = generate_5x2_face_atlas_png(tile_size_px=64)
        with Image.open(io.BytesIO(atlas_bytes)) as im:
            self.assertEqual(im.size, (320, 128))
            self.assertEqual(im.mode, "RGBA")
        self.assertEqual(meta["cols"] * meta["rows"], 10)
        self.assertEqual(meta["tileSizePx"], 64)

        albedo_b, ink_ao_b, ctrl_b = generate_route_a_control_textures(size=64)
        for png_b in (albedo_b, ink_ao_b, ctrl_b):
            self.assertGreater(len(png_b), 32)
            with Image.open(io.BytesIO(png_b)) as im:
                self.assertEqual(im.size, (64, 64))

        mask = _make_stick_mask()
        r_edt = compute_exact_edt(mask)
        self.assertGreater(float(r_edt.max()), 5.0)
        graph = extract_route_a_medial_graph(mask)
        self.assertTrue(graph["hasGeometry"])
        self.assertIn("junctionCount", graph)

        mesh = synthesize_sdf_quad_mesh(tier="fast_draft", zero_template=True, buccal_depth_mm=28.0)
        self.assertTrue(mesh["zeroTemplate"])
        self.assertTrue(mesh["isWatertight"])
        self.assertGreaterEqual(mesh["quadRatio"], 0.99)
        self.assertEqual(mesh["faces"].shape[1], 4)
        self.assertGreater(len(mesh["vertices"]), 100)

        # Medial-graph limb extraction & synthesis integration
        mesh_from_mask = synthesize_sdf_quad_mesh(
            turnaround_manifest={"frontMask": mask},
            tier="hero_3d",
            zero_template=True,
            buccal_depth_mm=28.0,
        )
        self.assertTrue(mesh_from_mask["usedMedialLimbGraph"])
        self.assertGreaterEqual(len(mesh_from_mask["medialGraph"]["limbPolylines"]), 2)
        self.assertGreaterEqual(mesh_from_mask["medialGraph"]["rawBranchCount"], mesh_from_mask["medialGraph"]["prunedBranchCount"])

    def test_route_a_40_to_60mm_buccal_gate_rings_and_brow_tags(self) -> None:
        from unittest import mock
        import pipeline.route_a_sdf as route_a_mod

        # Shallow head depth (50 mm in [40, 60) mm) must NOT carve buccal pocket and must retain 5x2 atlas
        shallow_graph = {
            "hasGeometry": True,
            "headCenter": [0.0, 1.44, 0.0],
            "headRadii": [0.10, 0.10, 0.025],  # 2 * 0.025 m = 50.0 mm
            "hasHat": False,
            "hasHalo": False,
            "cycleCuts": [],
            "limbPolylines": [],
        }
        with mock.patch.object(route_a_mod, "extract_route_a_medial_graph", return_value=shallow_graph):
            mesh_50 = synthesize_sdf_quad_mesh(
                turnaround_manifest={"frontMask": np.ones((32, 32), dtype=bool)},
                tier="hero_3d",
                zero_template=True,
                buccal_depth_mm=28.0,
            )
        self.assertFalse(mesh_50["hasBuccalPocket"])
        self.assertTrue(mesh_50["needs2dFaceSwap"])
        self.assertGreaterEqual(mesh_50["orbicularisOculiLoops"], 4)
        self.assertIn("brows_l", mesh_50["facialPartPerFace"])
        self.assertIn("brows_r", mesh_50["facialPartPerFace"])

        # Deep head depth (90 mm >= 60 mm) carves buccal pocket cleanly
        deep_graph = {**shallow_graph, "headRadii": [0.12, 0.13, 0.045]}  # 90.0 mm
        with mock.patch.object(route_a_mod, "extract_route_a_medial_graph", return_value=deep_graph):
            mesh_90 = synthesize_sdf_quad_mesh(
                turnaround_manifest={"frontMask": np.ones((32, 32), dtype=bool)},
                tier="hero_3d",
                zero_template=True,
                buccal_depth_mm=28.0,
            )
        self.assertTrue(mesh_90["hasBuccalPocket"])
        self.assertFalse(mesh_90["needs2dFaceSwap"])
        self.assertGreaterEqual(mesh_90["orbicularisOculiLoops"], 4)

    def test_stick_figure_diagonal_arms_preserved_and_torso_anchored_to_hip(self) -> None:
        from pipeline.route_a_sdf import extract_route_a_medial_graph, synthesize_sdf_quad_mesh

        # Draw a 160x160 stick figure with hollow circle head, vertical spine, diagonal arms, and legs
        img = np.zeros((160, 160, 4), dtype=np.uint8)
        # Hollow circle head centered at (80, 28), r=14
        yy, xx = np.mgrid[0:160, 0:160]
        dist_h = np.hypot(xx - 80.0, yy - 28.0)
        head_ring = (dist_h >= 12.0) & (dist_h <= 15.0)
        img[head_ring] = [10, 10, 10, 255]
        # Spine from y=42 to y=105
        img[42:106, 79:82] = [10, 10, 10, 255]
        # Diagonal arms from (80, 56) outward to (45, 76) and (115, 76)
        for t in np.linspace(0.0, 1.0, 50):
            ax_l = int(round(80 + 35 * t))
            ax_r = int(round(80 - 35 * t))
            ay = int(round(56 + 20 * t))
            img[ay - 1 : ay + 2, ax_l - 1 : ax_l + 2] = [10, 10, 10, 255]
            img[ay - 1 : ay + 2, ax_r - 1 : ax_r + 2] = [10, 10, 10, 255]
        # Legs from (80, 105) down to (60, 150) and (100, 150)
        for t in np.linspace(0.0, 1.0, 60):
            lx_l = int(round(80 + 20 * t))
            lx_r = int(round(80 - 20 * t))
            ly = int(round(105 + 45 * t))
            img[ly - 1 : ly + 2, lx_l - 1 : lx_l + 2] = [10, 10, 10, 255]
            img[ly - 1 : ly + 2, lx_r - 1 : lx_r + 2] = [10, 10, 10, 255]

        mg = extract_route_a_medial_graph(img[:, :, 3] > 128)
        kinds = [lp["kind"] for lp in mg["limbPolylines"]]
        self.assertIn("arm", kinds)
        self.assertIn("leg", kinds)
        self.assertLess(mg["pelvisY"], 0.72)

        mesh = synthesize_sdf_quad_mesh(
            turnaround_manifest={"rgba": img, "frontMask": img[:, :, 3] > 128},
            tier="hero_3d",
            zero_template=True,
        )
        # Verify arm tubes exist in the 3D mesh (|x| > 0.25 at y in [0.7, 1.2])
        v = mesh["vertices"]
        arm_verts = v[(v[:, 1] >= 0.65) & (v[:, 1] <= 1.25) & (np.abs(v[:, 0]) >= 0.22)]
        self.assertGreater(len(arm_verts), 10)


if __name__ == "__main__":
    unittest.main()

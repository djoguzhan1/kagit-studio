"""Unit tests for Albedo Projection, UV Partition & 3-Texture Split (`albedo_projector.py`)."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw

PIPELINE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PIPELINE_ROOT not in sys.path:
    sys.path.insert(0, PIPELINE_ROOT)

from pipeline.albedo_projector import (  # noqa: E402
    delight_and_extract_ink,
    project_albedo_and_control_maps,
    solve_mrf_128_graph_cut,
    solve_seam_band_poisson_6px,
    unwrap_disjoint_uv_atlas,
)


def _make_character_rgba(size: int = 192) -> Image.Image:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    # 1px semi-transparent paper fringe around body + clean interior
    draw.rounded_rectangle((44, 24, 148, 168), radius=18, fill=(246, 242, 234, 128))
    draw.rounded_rectangle((46, 26, 146, 166), radius=16, fill=(232, 188, 154, 255), outline=(22, 18, 22, 255), width=4)
    draw.rectangle((56, 86, 136, 162), fill=(62, 124, 198, 255), outline=(22, 18, 22, 255), width=3)
    # Thin <= 2px hair/finger tip
    draw.line((146, 100, 164, 96), fill=(22, 18, 22, 255), width=2)
    return im


def _make_simple_box_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 8-corner watertight unit character box scaled to body proportions
    verts = np.array(
        [
            [-0.25, 0.0, 0.15],
            [0.25, 0.0, 0.15],
            [0.25, 1.5, 0.15],
            [-0.25, 1.5, 0.15],
            [-0.25, 0.0, -0.15],
            [0.25, 0.0, -0.15],
            [0.25, 1.5, -0.15],
            [-0.25, 1.5, -0.15],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 1, 2], [0, 2, 3],  # front (+Z) -> make face 0..1 facial
            [5, 4, 7], [5, 7, 6],  # back (-Z)
            [4, 0, 3], [4, 3, 7],  # left
            [1, 5, 6], [1, 6, 2],  # right
            [3, 2, 6], [3, 6, 7],  # top
            [4, 5, 1], [4, 1, 0],  # bottom
        ],
        dtype=np.uint32,
    )
    facial_mask = np.zeros(len(tris), dtype=bool)
    facial_mask[0:2] = True
    return verts, tris, facial_mask


class TestAlbedoProjector(unittest.TestCase):
    def test_delight_peels_fringe_and_extracts_ink(self) -> None:
        img = _make_character_rgba(192)
        res = delight_and_extract_ink(img)
        self.assertEqual(res.albedo_srgb.shape, (192, 192, 3))
        self.assertEqual(res.m_ink.shape, (192, 192))
        self.assertGreaterEqual(res.fringe_peeled_px, 1)
        self.assertGreater(float(res.m_ink.max()), 0.3)
        self.assertLessEqual(float(res.m_ink.max()), 1.0)
        # Thin tip at y=96..100, x=156 survives fg_mask
        self.assertTrue(bool(np.any(res.fg_mask[94:103, 150:163])))

    def test_unwrap_disjoint_uv_atlas_partitions_body_and_facial_domains(self) -> None:
        verts, tris, facial_mask = _make_simple_box_mesh()
        uv_res = unwrap_disjoint_uv_atlas(verts, tris, facial_face_mask=facial_mask, atlas_size=256)
        self.assertEqual(uv_res.uv0.shape[1], 2)
        self.assertGreaterEqual(float(uv_res.uv0.min()), 0.0)
        self.assertLessEqual(float(uv_res.uv0.max()), 1.0)

        body_v = np.unique(uv_res.faces_split[uv_res.body_face_mask].reshape(-1))
        face_v = np.unique(uv_res.faces_split[uv_res.facial_face_mask].reshape(-1))
        # Body U stays <= 0.75 + tiny gutter eps; Facial U stays >= 0.75
        self.assertLessEqual(float(uv_res.uv0[body_v, 0].max()), 0.755)
        self.assertGreaterEqual(float(uv_res.uv0[face_v, 0].min()), 0.745)

    def test_mrf_128_graph_cut_and_6px_seam_poisson(self) -> None:
        g = 32
        data_costs = np.ones((2, g, g), dtype=np.float32) * 5.0
        data_costs[0, :, : g // 2] = 0.05
        data_costs[1, :, g // 2 :] = 0.05
        view_colors = np.zeros((2, g, g, 3), dtype=np.float32)
        view_colors[0] = [0.6, 0.4, 0.3]
        view_colors[1] = [0.2, 0.25, 0.5]
        valid = np.ones((g, g), dtype=bool)

        labels = solve_mrf_128_graph_cut(data_costs, view_colors, valid, seam_lambda=0.45, n_sweeps=2)
        self.assertEqual(labels.shape, (g, g))
        self.assertEqual(int(labels[g // 2, 2]), 0)
        self.assertEqual(int(labels[g // 2, g - 3]), 1)

        composite = np.where(labels[:, :, None] == 0, view_colors[0], view_colors[1]).astype(np.float32)
        blended = solve_seam_band_poisson_6px(composite, view_colors, labels, valid, band_px=6)
        self.assertEqual(blended.shape, (g, g, 3))
        # Seam jump across midpoint must soften relative to raw hard cut
        raw_jump = float(np.linalg.norm(composite[g // 2, g // 2] - composite[g // 2, g // 2 - 1]))
        new_jump = float(np.linalg.norm(blended[g // 2, g // 2] - blended[g // 2, g // 2 - 1]))
        self.assertLess(new_jump, raw_jump)

    def test_project_albedo_and_3_texture_split_single_and_multiview(self) -> None:
        verts, tris, facial_mask = _make_simple_box_mesh()
        front = _make_character_rgba(192)
        res1 = project_albedo_and_control_maps(
            verts,
            tris,
            front,
            facial_face_mask=facial_mask,
            tier="fast_draft",
        )
        self.assertEqual(res1.albedo_rgba.shape, (1024, 1024, 4))
        self.assertEqual(res1.ink_ao_rgba.shape, (512, 512, 4))
        self.assertEqual(res1.material_ctrl_rgba.shape, (256, 256, 4))
        # Albedo alpha is strictly opaque (255)
        self.assertTrue(bool(np.all(res1.albedo_rgba[:, :, 3] == 255)))
        self.assertGreater(len(res1.albedo_png), 64)
        self.assertGreater(len(res1.ink_ao_png), 64)
        self.assertGreater(len(res1.material_ctrl_png), 64)

        back = Image.new("RGBA", (192, 192), (55, 110, 185, 255))
        res2 = project_albedo_and_control_maps(
            verts,
            tris,
            front,
            facial_face_mask=facial_mask,
            multiview_images={0: front, 180: back},
            tier="fast_draft",
        )
        self.assertEqual(res2.material_control_meta.get("tier"), "fast_draft")
        self.assertGreater(len(res2.albedo_png), 64)
        self.assertEqual(res2.albedo_rgba.shape, (1024, 1024, 4))

    def test_brow_tag_parity_maps_both_singular_and_plural_into_brow_rects(self) -> None:
        from pipeline.albedo_projector import BROWS_UV_RECT_L, BROWS_UV_RECT_R, _pack_facial_part_uvs

        verts = np.array(
            [
                [-0.08, 1.48, 0.12], [-0.02, 1.48, 0.12], [-0.02, 1.50, 0.12], [-0.08, 1.50, 0.12],
                [0.02, 1.48, 0.12], [0.08, 1.48, 0.12], [0.08, 1.50, 0.12], [0.02, 1.50, 0.12],
            ],
            dtype=np.float32,
        )
        tris = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.uint32)

        for l_tag, r_tag in (("brows_l", "brows_r"), ("brow_l", "brow_r")):
            f_out, uvs, _ = _pack_facial_part_uvs(verts, tris, [r_tag, r_tag, l_tag, l_tag], atlas_size=1024)
            self.assertEqual(f_out.shape, (4, 3))
            r_verts = np.unique(f_out[0:2].reshape(-1))
            l_verts = np.unique(f_out[2:4].reshape(-1))
            self.assertGreaterEqual(float(uvs[l_verts, 0].min()), BROWS_UV_RECT_L[0])
            self.assertLessEqual(float(uvs[l_verts, 0].max()), BROWS_UV_RECT_L[2])
            self.assertGreaterEqual(float(uvs[l_verts, 1].min()), BROWS_UV_RECT_L[1])
            self.assertLessEqual(float(uvs[l_verts, 1].max()), BROWS_UV_RECT_L[3])
            self.assertGreaterEqual(float(uvs[r_verts, 0].min()), BROWS_UV_RECT_R[0])
            self.assertLessEqual(float(uvs[r_verts, 0].max()), BROWS_UV_RECT_R[2])

    def test_route_a_hollow_circle_head_stays_paper_white_not_black_ball(self) -> None:
        from PIL import Image
        from pipeline.albedo_projector import project_route_a_albedo
        from pipeline.route_a_sdf import synthesize_sdf_quad_mesh

        # Hollow black circle head on transparent background
        img = np.zeros((160, 160, 4), dtype=np.uint8)
        yy, xx = np.mgrid[0:160, 0:160]
        dist_h = np.hypot(xx - 80.0, yy - 28.0)
        img[(dist_h >= 12.0) & (dist_h <= 15.0)] = [12, 12, 12, 255]
        img[42:140, 79:82] = [12, 12, 12, 255]

        mesh = synthesize_sdf_quad_mesh(
            turnaround_manifest={"rgba": img, "frontMask": img[:, :, 3] > 128},
            tier="fast_draft",
            zero_template=True,
        )
        res = project_route_a_albedo(
            vertices=mesh["vertices"],
            faces=mesh["faces"],
            front_image=Image.fromarray(img, mode="RGBA"),
            normals=mesh["normals"],
            head_mask=mesh["headMask"],
            facial_face_mask=mesh["facialFaceMask"],
            facial_part_per_face=mesh["facialPartPerFace"],
            texcoord_0=mesh["texcoord_0"],
        )
        # Head UVs are in [0, 0.72] x [0.75, 0.98] (v=1 at bottom of array when v_body = y/1.65); check median brightness is paper-white, NOT black!
        alb = res.albedo_rgba
        h_a, w_a = alb.shape[:2]
        head_patch = alb[int(0.78 * h_a) : int(0.95 * h_a), int(0.1 * w_a) : int(0.65 * w_a), :3]
        self.assertGreater(float(np.median(head_patch)), 210.0)


if __name__ == "__main__":
    unittest.main()

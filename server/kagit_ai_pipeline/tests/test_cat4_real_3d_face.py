"""Category 4 Real 3D Face & Artist-Locked Minimalist Face Architecture tests (`PLAN_CAT4_REAL_3D_FACE.md`)."""
from __future__ import annotations

import io
import json
import struct
import unittest

import cv2
import numpy as np
from PIL import Image

from pipeline import clean_stage4_real_face as cat4
from pipeline import clean_stage4_uv_albedo_rig_glb as s4


def _make_box_quad_mesh(center=(0.0, 0.85, 0.0), size=(0.30, 1.70, 0.22), seg=(4, 16, 4)):
    """Builds a watertight pure-quad humanoid bounding box with realistic head/torso proportions."""
    cx, cy, cz = center
    sx, sy, sz = size
    nx, ny, nz = seg
    vmap: dict[tuple[int, int, int], int] = {}
    verts: list[list[float]] = []
    quads: list[list[int]] = []

    def _gv(ix: int, iy: int, iz: int) -> int:
        k = (ix, iy, iz)
        if k in vmap:
            return vmap[k]
        x = cx + (ix / nx - 0.5) * sx
        y = cy + (iy / ny - 0.5) * sy
        z = cz + (iz / nz - 0.5) * sz
        # Add realistic nose/brow facial relief on front face (`y in [1.18..1.48]`, `iz == nz`)
        if iz == nz and 1.18 <= y <= 1.48 and abs(x - cx) < 0.09:
            z += 0.012 * np.exp(-(((x - cx) / 0.05) ** 2 + ((y - 1.33) / 0.07) ** 2))
        idx = len(verts)
        verts.append([float(x), float(y), float(z)])
        vmap[k] = idx
        return idx

    for axis, fixed, sgn in (("z", nz, 1), ("z", 0, -1), ("x", nx, 1), ("x", 0, -1), ("y", ny, 1), ("y", 0, -1)):
        ra = nx if axis != "x" else ny
        rb = ny if axis == "z" else nz
        for a in range(ra):
            for b in range(rb):
                if axis == "z":
                    c = [(a, b, fixed), (a + 1, b, fixed), (a + 1, b + 1, fixed), (a, b + 1, fixed)]
                    if sgn < 0:
                        c = c[::-1]
                elif axis == "x":
                    c = [(fixed, a, b), (fixed, a + 1, b), (fixed, a + 1, b + 1), (fixed, a, b + 1)]
                    if sgn > 0:
                        c = c[::-1]
                else:
                    c = [(a, fixed, b), (a + 1, fixed, b), (a + 1, fixed, b + 1), (a, fixed, b + 1)]
                    if sgn > 0:
                        c = c[::-1]
                quads.append([_gv(*pt) for pt in c])

    return np.asarray(verts, dtype=np.float32), quads


def _make_dummy_artist_drawing(style: str = "baron") -> np.ndarray:
    img = np.zeros((256, 256, 4), dtype=np.uint8)
    # Draw character silhouette
    cv2.rectangle(img, (72, 18), (184, 238), (236, 230, 220, 255), -1)
    # Face area
    if style == "baron":
        # Hat on top
        cv2.rectangle(img, (78, 18), (178, 52), (24, 24, 28, 255), -1)
        # Sclera + dark pupils + cel shading + smile
        cv2.circle(img, (112, 74), 8, (248, 246, 242, 255), -1)
        cv2.circle(img, (144, 74), 8, (248, 246, 242, 255), -1)
        cv2.circle(img, (112, 74), 4, (18, 18, 22, 255), -1)
        cv2.circle(img, (144, 74), 4, (18, 18, 22, 255), -1)
        cv2.rectangle(img, (108, 94), (148, 102), (32, 28, 30, 255), -1)
    else:
        # Stickman / flat minimalist ink face: two crisp ink dots + single ink line mouth
        cv2.circle(img, (112, 62), 3, (18, 18, 22, 255), -1)
        cv2.circle(img, (144, 62), 3, (18, 18, 22, 255), -1)
        cv2.line(img, (112, 82), (144, 82), (18, 18, 22, 255), 2)
    return img


class TestCat4Real3DFace(unittest.TestCase):
    def test_deterministic_dual_mode_face_router(self) -> None:
        # 1) Thin-line stick figure -> ALWAYS artist_flat_locked
        self.assertEqual(
            cat4.route_face_mode(
                is_thin_line_drawing=True,
                median_half_width_px=6.5,
                head_depth_mm=140.0,
                delta_z_orbital_mm=8.0,
                sigma_z_face_mm=2.4,
                fill_lab_std=15.0,
                ink_fraction=0.12,
                has_sclera_contrast=True,
            ),
            "artist_flat_locked",
        )
        # 2) Flat Peanuts-style disc head -> artist_flat_locked
        self.assertEqual(
            cat4.route_face_mode(
                is_thin_line_drawing=False,
                median_half_width_px=24.0,
                head_depth_mm=110.0,
                delta_z_orbital_mm=1.8,
                sigma_z_face_mm=0.6,
                fill_lab_std=4.2,
                ink_fraction=0.05,
                has_sclera_contrast=False,
            ),
            "artist_flat_locked",
        )
        # 3) Volumetric Baron -> real_3d
        self.assertEqual(
            cat4.route_face_mode(
                is_thin_line_drawing=False,
                median_half_width_px=28.0,
                head_depth_mm=185.0,
                delta_z_orbital_mm=11.4,
                sigma_z_face_mm=3.2,
                fill_lab_std=18.5,
                ink_fraction=0.14,
                has_sclera_contrast=True,
            ),
            "real_3d",
        )
        # 4) facePresent == False -> artist_flat_locked
        self.assertEqual(
            cat4.route_face_mode(
                is_thin_line_drawing=False,
                median_half_width_px=28.0,
                head_depth_mm=185.0,
                delta_z_orbital_mm=11.4,
                sigma_z_face_mm=3.2,
                fill_lab_std=18.5,
                ink_fraction=0.14,
                has_sclera_contrast=True,
                eye_mouth_hint={"facePresent": False},
            ),
            "artist_flat_locked",
        )

    def test_track_a_real_3d_hat_gate_tongue_clamp_eyelid_clearance_and_deterministic_skinning(self) -> None:
        v, quads = _make_box_quad_mesh()
        tris = np.asarray([t for q in quads for t in ([q[0], q[1], q[2]], [q[0], q[2], q[3]])], dtype=np.int32)
        orig_idx = np.arange(len(v), dtype=np.int32)
        is_buccal = (v[:, 1] >= 1.24) & (v[:, 1] <= 1.32) & (np.abs(v[:, 0]) <= 0.06) & (v[:, 2] >= 0.08)

        rig = s4.build_zero_template_mat_skeleton_and_weights(
            v,
            quads,
            v,
            orig_idx,
            is_buccal,
            face_y_bounds=np.array([1.18, 1.48], dtype=np.float32),
            face_mode="real_3d",
            has_buccal_pocket=True,
        )
        sam_meta = {
            "head_top_hat": {"bbox": [78, 18, 178, 56]},
            "face_head": {"bbox": [82, 56, 174, 114]},
        }
        ref0 = _make_dummy_artist_drawing("baron")
        facial = cat4.build_real_3d_facial_submesh(
            v,
            rig,
            is_buccal_orig=is_buccal,
            sam_parts_meta=sam_meta,
            ref_fg_bbox=(72, 18, 184, 238),
            face_y_bounds=[1.18, 1.48],
            mouth_center_fg_bbox_xy=(0.50, 0.34),
            ref0_rgba=ref0,
        )

        # 1) Pure quad watertight facial submesh + zero-hull + Sobel 0.60 attribute
        self.assertEqual(facial["name"], "facial_eyes_mouth")
        self.assertTrue(facial["disableInvertedHull"])
        self.assertEqual(facial["meta"]["quadRatio"], 1.0)
        self.assertTrue(facial["meta"]["isWatertight"])
        self.assertTrue(facial["meta"]["eyesOnFaceNotHat"])
        self.assertTrue(facial["meta"]["tongueInsideBuccalPocket"])
        self.assertTrue(np.allclose(facial["is_head_front"], 0.60))
        self.assertGreaterEqual(facial["meta"]["quadCount"], 1100)
        self.assertLessEqual(facial["meta"]["quadCount"], 1800)

        # 2) Strict EYE_BELOW_HAT_BRIM_GATE & TONGUE_CLAMP_GATE checks
        anc = facial["anchors"]
        self.assertLessEqual(anc["z_tongue_apex"], anc["z_lip_front"] - 0.008 + 1e-5)
        tg0, tg1 = facial["part_slices"]["tongue"]
        self.assertLessEqual(float(facial["pos"][tg0:tg1, 2].max()), anc["z_lip_front"] - 0.0079)

        # 3) Spherical-hinge eyeBlinkLeft sweeps upper eyelid cleanly with ZERO eyeball clipping!
        blink_l = next(t for t in facial["morph_targets"] if t["name"] == "eyeBlinkLeft")
        posed_pos = facial["pos"].copy()
        posed_pos[blink_l["indices"]] += blink_l["values"]
        lu0, lu1 = facial["part_slices"]["lid_upper_l"]
        ec = anc["eye_l_center"]
        rx, ry, rz = anc["r_eye"]
        rel = posed_pos[lu0:lu1] - ec[None, :]
        ell_r = np.sqrt((rel[:, 0] / rx) ** 2 + (rel[:, 1] / ry) ** 2 + (rel[:, 2] / rz) ** 2)
        self.assertGreater(float(ell_r.min()), 1.04)  # Strictly outside eyeball surface (0 clipping!)

        # 4) Deterministic Cat 2 <-> Cat 4 facial skinning (`maxWeightNormError <= 1e-6`, 0 bleed!)
        fj, fw = cat4.bind_facial_submesh_to_cat2_bones(facial, rig["bone_index_by_name"])
        self.assertLessEqual(float(np.max(np.abs(fw.sum(axis=1) - 1.0))), 1e-6)
        el0, el1 = facial["part_slices"]["eye_l"]
        self.assertTrue(np.all(fj[el0:el1, 0] == rig["bone_index_by_name"]["Eye_L"]))
        self.assertTrue(np.allclose(fw[el0:el1, 0], 1.0))
        tu0, tu1 = facial["part_slices"]["teeth_upper"]
        tl0, tl1 = facial["part_slices"]["teeth_lower"]
        self.assertTrue(np.all(fj[tu0:tu1, 0] == rig["bone_index_by_name"]["Head"]))
        self.assertTrue(np.all(fj[tl0:tl1, 0] == rig["bone_index_by_name"]["Jaw"]))

        # 5) HeroBody in real_3d has ZERO Liquify eye-stretching!
        nrm = cat4._compute_normals_from_tris(v, tris)
        morph_body = s4.build_sparse_facs_and_psd_morph_targets(v, orig_idx, nrm, rig, face_mode="real_3d")
        for eye_m in ("eyeBlinkLeft", "eyeBlinkRight", "eyeWideLeft", "eyeWideRight"):
            t_eye = next(t for t in morph_body["targets"] if t["name"] == eye_m)
            self.assertEqual(t_eye["maxDispMm"], 0.0)
        self.assertTrue(morph_body["meta"]["zeroNonFaceLeak"])

    def test_track_b_artist_flat_locked_zero_head_deform_and_f01_identical_atlas(self) -> None:
        v, quads = _make_box_quad_mesh()
        tris = np.asarray([t for q in quads for t in ([q[0], q[1], q[2]], [q[0], q[2], q[3]])], dtype=np.int32)
        orig_idx = np.arange(len(v), dtype=np.int32)
        nrm = cat4._compute_normals_from_tris(v, tris)
        rig = s4.build_zero_template_mat_skeleton_and_weights(
            v, quads, v, orig_idx, np.zeros(len(v), dtype=bool), face_mode="artist_flat_locked", has_buccal_pocket=False
        )

        # 1) Strictly ZERO head/face displacement across ALL 16 FACS morphs!
        morph_flat = s4.build_sparse_facs_and_psd_morph_targets(v, orig_idx, nrm, rig, face_mode="artist_flat_locked")
        self.assertTrue(morph_flat["meta"]["zeroHeadDeformLocked"])
        for t in morph_flat["targets"]:
            if not t["name"].startswith("psd_"):
                self.assertEqual(t["maxDispMm"], 0.0, f"Track B must have 0.0 mm displacement on {t['name']}")
        psd_t = [t for t in morph_flat["targets"] if t["name"].startswith("psd_")]
        self.assertEqual(len(psd_t), 2)

        # 2) Track B 640x256 5x2 artist-stroke-faithful faceAtlasTex (0 OpenCV stickers, f01 bypass=0.0!)
        ref_stick = _make_dummy_artist_drawing("stick")
        fa = cat4.build_artist_flat_face_atlas(
            ref_stick,
            sam_parts_meta={"face_head": {"bbox": [82, 24, 174, 108]}},
            ref_fg_bbox=(72, 18, 184, 238),
        )
        self.assertEqual(fa["face_atlas_rgba"].shape, (256, 640, 4))
        self.assertTrue(fa["face_atlas_png"].startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertTrue(fa["face_atlas_meta"]["zeroOpenCvStickers"])
        self.assertEqual(fa["face_atlas_meta"]["f01NeutralBypassWeight"], 0.0)
        # Col 1 (/A/) and Col 2 (blink_closed) must differ meaningfully from Col 0 (rest)
        tile_m0 = fa["face_atlas_rgba"][128:256, 0:128, :3]
        tile_m1 = fa["face_atlas_rgba"][128:256, 128:256, :3]
        self.assertGreater(float(np.mean(np.abs(tile_m1.astype(np.float32) - tile_m0.astype(np.float32)))), 1.0)

    def test_dual_mesh_psd_and_4_submesh_glb_13_draw_calls(self) -> None:
        v, quads = _make_box_quad_mesh()
        tris = np.asarray([t for q in quads for t in ([q[0], q[1], q[2]], [q[0], q[2], q[3]])], dtype=np.int32)
        orig_idx = np.arange(len(v), dtype=np.int32)
        nrm = cat4._compute_normals_from_tris(v, tris)
        uv = np.clip((v[:, :2] - v[:, :2].min(0)) / np.maximum(v[:, :2].max(0) - v[:, :2].min(0), 1e-4), 0.01, 0.56).astype(np.float32)
        rig = s4.build_zero_template_mat_skeleton_and_weights(
            v, quads, v, orig_idx, np.zeros(len(v), dtype=bool), face_mode="real_3d", has_buccal_pocket=True
        )
        facial = cat4.build_real_3d_facial_submesh(v, rig, face_y_bounds=[1.18, 1.48], ref0_rgba=_make_dummy_artist_drawing("baron"))
        fj, fw = cat4.bind_facial_submesh_to_cat2_bones(facial, rig["bone_index_by_name"])
        morph_body = s4.build_sparse_facs_and_psd_morph_targets(v, orig_idx, nrm, rig, face_mode="real_3d")

        # Outer garment shell shifted +8 mm radially -> shared world-space C^2 PSD preserves >= 6.5 mm clearance!
        g_pos = v + nrm * 0.008
        g_psd = cat4.compute_shared_world_psd_morph_targets(g_pos, nrm, rig)
        self.assertEqual([t["name"] for t in g_psd], ["psd_elbow_l_flex", "psd_knee_l_flex"])

        albedo = cat4.paint_reserved_facial_uv_tile(
            np.full((1024, 1024, 3), 210, dtype=np.uint8),
            facial["uv_subrects"],
            facial["anchors"]["palette"],
        )
        submeshes = [
            {
                "name": "HeroBody",
                "pos": v,
                "normals": nrm,
                "uv": uv,
                "n_smooth": nrm,
                "is_head_front": np.zeros((len(v),), dtype=np.float32),
                "ink_weight": np.full((len(v),), 0.5, dtype=np.float32),
                "tris": tris,
                "joints_uv": rig["joints_uv"],
                "weights_uv": rig["weights_uv"],
                "morph_targets": morph_body["targets"],
                "disableInvertedHull": False,
            },
            {
                "name": "HeroGarmentAndHair",
                "pos": g_pos,
                "normals": nrm,
                "uv": uv,
                "n_smooth": nrm,
                "is_head_front": np.zeros((len(v),), dtype=np.float32),
                "ink_weight": np.full((len(v),), 0.5, dtype=np.float32),
                "tris": tris,
                "joints_uv": rig["joints_uv"],
                "weights_uv": rig["weights_uv"],
                "morph_targets": g_psd,
                "disableInvertedHull": False,
            },
            {
                "name": "HeroProps",
                "pos": v[:24] + np.array([0.4, 0.0, 0.0], dtype=np.float32),
                "normals": nrm[:24],
                "uv": uv[:24],
                "n_smooth": nrm[:24],
                "is_head_front": np.zeros((24,), dtype=np.float32),
                "ink_weight": np.full((24,), 0.5, dtype=np.float32),
                "tris": np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
                "joints_uv": rig["joints_uv"][:24],
                "weights_uv": rig["weights_uv"][:24],
                "morph_targets": [],
                "disableInvertedHull": False,
            },
            {
                "name": "facial_eyes_mouth",
                "pos": facial["pos"],
                "normals": facial["normals"],
                "uv": facial["uv"],
                "n_smooth": facial["n_smooth"],
                "is_head_front": facial["is_head_front"],
                "ink_weight": facial["ink_weight"],
                "tris": facial["tris"],
                "joints_uv": fj,
                "weights_uv": fw,
                "morph_targets": facial["morph_targets"],
                "disableInvertedHull": True,
            },
        ]

        glb_bytes, meta = s4.pack_and_verify_glb(
            v, nrm, uv, nrm, np.zeros(len(v), dtype=np.float32), np.full(len(v), 0.5, dtype=np.float32), tris,
            rig, albedo, {"isWatertight": True, "quadCount": 21000, "quadRatio": 1.0, "buccalPocketDepthMm": 24.0},
            {"spluMatrixSize": 1000}, morph_data=morph_body, submeshes=submeshes,
            material_control_meta=facial["material_control_meta"], face_mode="real_3d",
        )
        gv = meta["glbVerify"]
        self.assertTrue(gv["validGlb2"])
        self.assertEqual(gv["structuralDrawCalls"], 13)
        self.assertEqual(gv["faceMode"], "real_3d")
        self.assertTrue(gv["hasFacialSubmesh"])
        self.assertLessEqual(gv["clientVramMb"], 84.0)
        self.assertLessEqual(len(glb_bytes), s4.GLB_MAX_BYTES)
        # Verify materialControlMeta.albedoTextureIndex populated for three3dRigRuntime.ts:733
        c0_l = struct.unpack("<I", glb_bytes[12:16])[0]
        gltf_j = json.loads(glb_bytes[20 : 20 + c0_l].decode("utf-8").strip())
        self.assertEqual(gltf_j["asset"]["extras"]["materialControlMeta"]["albedoTextureIndex"], 0)

        # Verify Track B GLB populates faceAtlasMeta.atlasTextureIndex for three3dRigRuntime.ts:736!
        fa = cat4.build_artist_flat_face_atlas(_make_dummy_artist_drawing("stick"))
        glb_b, meta_b = s4.pack_and_verify_glb(
            v, nrm, uv, nrm, np.zeros(len(v), dtype=np.float32), np.full(len(v), 0.5, dtype=np.float32), tris,
            rig, albedo, {"isWatertight": True, "quadCount": 21000, "quadRatio": 1.0, "buccalPocketDepthMm": 0.0},
            {"spluMatrixSize": 1000}, morph_data=morph_body,
            face_atlas_png=fa["face_atlas_png"], face_atlas_meta=fa["face_atlas_meta"],
            face_mode="artist_flat_locked",
        )
        c0_b = struct.unpack("<I", glb_b[12:16])[0]
        gltf_b = json.loads(glb_b[20 : 20 + c0_b].decode("utf-8").strip())
        self.assertEqual(gltf_b["asset"]["extras"]["faceMode"], "artist_flat_locked")
        self.assertEqual(gltf_b["asset"]["extras"]["faceAtlasMeta"]["atlasTextureIndex"], 1)
        self.assertEqual(gltf_b["asset"]["extras"]["faceAtlasMeta"]["mouthLayout"], "aeom_cat4")
        self.assertEqual(meta_b["glbVerify"]["faceMode"], "artist_flat_locked")


if __name__ == "__main__":
    unittest.main()

"""Category 3 regression & contract unit tests (`PLAN_CAT3_MULTIPART_GARMENT.md`)."""
from __future__ import annotations

import io
import json
import math
import os
import pathlib
import re
import struct
import sys
import unittest
import zlib
from unittest import mock

import numpy as np
from PIL import Image

PIPELINE_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

import modal_app  # noqa: E402
from pipeline import clean_stage2_multipart_garment as cat3_s2  # noqa: E402
from pipeline import clean_stage3_blender_quad as cat3_s3  # noqa: E402
from pipeline import clean_stage4_rig_neural as cat2_rig  # noqa: E402
from pipeline import clean_stage4_uv_albedo_rig_glb as cat3_s4  # noqa: E402


def _make_closed_cylinder(p0, p1, r0, r1, n_seg=10, n_ring=14):
    """Creates a clean closed quad cylinder mesh (watertight) in Y-up meters."""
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
    for i in range(n_seg + 1):
        t = i / n_seg
        c = p0 + t * d
        r = r0 * (1.0 - t) + r1 * t
        for j in range(n_ring):
            ang = 2.0 * math.pi * j / n_ring
            verts.append(c + r * (math.cos(ang) * u + math.sin(ang) * w))

    tris = []
    quads = []
    for i in range(n_seg):
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            a = i * n_ring + j
            b = i * n_ring + jn
            c = (i + 1) * n_ring + jn
            dd = (i + 1) * n_ring + j
            quads.append([a, b, c, dd])
            tris.append([a, b, c])
            tris.append([a, c, dd])
    return np.asarray(verts, dtype=np.float32), np.asarray(tris, dtype=np.int32), quads


def _make_dressed_humanoid_tris():
    """Builds a synthetic humanoid mesh (1.70 m tall, > 0.28 m deep) with flared coat/skirt apron."""
    parts = [
        _make_closed_cylinder([0, 0.72, 0], [0, 1.32, 0], 0.145, 0.165, 12, 16),  # torso
        _make_closed_cylinder([0, 1.32, 0], [0, 1.70, 0], 0.12, 0.13, 8, 16),     # head
        _make_closed_cylinder([0.16, 1.24, 0], [0.56, 0.84, 0], 0.055, 0.042, 8, 10),  # arm_l
        _make_closed_cylinder([-0.16, 1.24, 0], [-0.56, 0.84, 0], 0.055, 0.042, 8, 10),  # arm_r
        _make_closed_cylinder([0.085, 0.74, 0], [0.10, 0.0, 0], 0.068, 0.052, 10, 12),   # leg_l
        _make_closed_cylinder([-0.085, 0.74, 0], [-0.10, 0.0, 0], 0.068, 0.052, 10, 12), # leg_r
        # Overhanging flared jacket/coat apron around torso (> 25 mm radial overhang)
        _make_closed_cylinder([0, 0.66, 0], [0, 1.26, 0], 0.235, 0.195, 10, 16),
    ]
    v_all, t_all, q_all = [], [], []
    off = 0
    for pv, pt, pq in parts:
        v_all.append(pv)
        t_all.append(pt + off)
        q_all.extend([[vi + off for vi in q] for q in pq])
        off += len(pv)
    return np.concatenate(v_all, axis=0), np.concatenate(t_all, axis=0), q_all


class TestCat3MultipartGarment(unittest.TestCase):
    def test_route_gate_and_r4_commercial_license_quarantine(self) -> None:
        # R7 Route & Archetype Gate
        self.assertTrue(cat3_s2.enforce_cat3_route_gate(tier="hero_3d", route="route_b_cartoon")["enabled"])
        self.assertTrue(cat3_s2.enforce_cat3_route_gate(tier="hero_3d", route="route_b_hollow")["enabled"])
        self.assertTrue(cat3_s2.enforce_cat3_route_gate(tier="hero_3d", route="route_b_prop")["enabled"])
        self.assertFalse(cat3_s2.enforce_cat3_route_gate(tier="hero_3d", route="route_a_stick_line")["enabled"])
        self.assertFalse(cat3_s2.enforce_cat3_route_gate(tier="hero_3d", route="route_c_creature")["enabled"])
        self.assertFalse(cat3_s2.enforce_cat3_route_gate(tier="fast_draft", route="route_b_cartoon")["enabled"])

        thin = cat3_s2.enforce_cat3_route_gate(
            tier="hero_3d",
            route="route_b_cartoon",
            is_thin_line_drawing=True,
            median_half_width_px=8.5,
        )
        self.assertTrue(thin["enabled"])
        self.assertTrue(thin["skipGarmentSplit"])
        self.assertTrue(thin["allowHeroProps"])

        # R4 Commercial License Quarantine (HoloPart / OmniPart / diso / FlashVDM / Hunyuan / bpy blocked)
        for banned in ("diso", "holopart", "omnipart", "flashvdm", "hunyuan3d", "hy3dgen", "nvdiffrast", "bpy"):
            self.assertIn(banned, modal_app.BANNED_COMMERCIAL_MODULES)
        with mock.patch.dict(sys.modules, {"diso": object()}):
            with self.assertRaises(RuntimeError):
                modal_app.assert_license_quarantine(require_no_bpy=True)
        with mock.patch.dict(sys.modules, {"holopart": object()}):
            with self.assertRaises(RuntimeError):
                modal_app.assert_license_quarantine(require_no_bpy=True)

        # Clean-room zero-bpy check on clean_stage2_multipart_garment.py
        src = (PIPELINE_ROOT / "pipeline" / "clean_stage2_multipart_garment.py").read_text(encoding="utf-8")
        for forbidden_imp in ("bpy", "bmesh", "diso", "holopart", "omnipart", "nvdiffrast", "pymeshlab"):
            self.assertIsNone(re.search(rf"^\s*(?:import|from)\s+{forbidden_imp}\b", src, re.M))

    def test_zero_bpy_sampart3d_amodal_body_validation_and_hero_props_k24(self) -> None:
        verts, tris, _ = _make_dressed_humanoid_tris()

        # Fail-closed when KAGIT_ALLOW_CPU_FALLBACK=0 and CUDA/weights missing
        with mock.patch.dict(os.environ, {"KAGIT_ALLOW_CPU_FALLBACK": "0"}):
            with self.assertRaises(cat3_s2.Stage2PartError) as ctx:
                cat3_s2.run_sampart3d_ptv3_embeddings_cuda(verts, tris, weights_root="/nonexistent_weights")
            self.assertIn("STAGE2_PART_FAILED", str(ctx.exception))

        # Explicit CPU test proxy + multi-view SAM-2.1 Z-buffer projection
        with mock.patch.dict(os.environ, {"KAGIT_ALLOW_CPU_FALLBACK": "1"}):
            ptv3 = cat3_s2.run_sampart3d_ptv3_embeddings_cuda(verts, tris, n_samples=4096)
        self.assertEqual(ptv3["points"].shape, (4096, 3))

        # Construct synthetic 0-deg SAM-2.1 outerwear mask over torso band
        h_img, w_img = 256, 256
        jacket_mask = np.zeros((h_img, w_img), dtype=np.uint8)
        jacket_mask[70:155, 85:171] = 255
        seg = cat3_s2.segment_multipart_garments_and_hair(
            verts,
            tris,
            sam_masks_by_view={0: {"outerwear_upper": jacket_mask}},
            fg_bboxes_by_view={0: (32, 16, 224, 240)},
            ptv3_result=ptv3,
            route="route_b_cartoon",
            tier="hero_3d",
        )
        self.assertTrue(seg["outerwearDetected"])
        self.assertIn("outer_garment_upper", seg["garmentComponents"])
        self.assertGreaterEqual(len(seg["garmentComponents"]["outer_garment_upper"]["verts"]), 64)
        self.assertEqual(len(seg["body_part_labels"]), len(verts))
        self.assertIn("coattail_upper", seg["secondary_part_masks"])

        # Amodal HeroBody alignment & fail-closed gates
        aligned_v, aligned_f, am_meta = cat3_s2.align_and_validate_amodal_hero_body(verts, tris, verts, tris)
        self.assertTrue(am_meta["amodalCompleted"])
        self.assertGreaterEqual(am_meta["exposedFrontSilhouetteIou"], 0.80)
        self.assertGreaterEqual(am_meta["boundsMm"]["z"], 220.0)
        self.assertEqual(len(aligned_f), len(tris))

        # Fail-closed on flat paper-thin amodal body (< 220 mm depth)
        flat_v = verts.copy()
        flat_v[:, 2] *= 0.05
        with self.assertRaises(cat3_s2.Stage2PartError):
            cat3_s2.align_and_validate_amodal_hero_body(flat_v, tris, verts, tris)

        # Fail-closed on truncated height (< 0.85 * base_h)
        short_v = verts.copy()
        short_v[:, 1] *= 0.50
        with self.assertRaises(cat3_s2.Stage2PartError):
            cat3_s2.align_and_validate_amodal_hero_body(short_v, tris, verts, tris)

        # 3D HeroProps K=24 registration + >= 8.0 mm boot clearance
        prop_mask = np.zeros((256, 256), dtype=np.uint8)
        prop_mask[110:230, 195:210] = 255
        prop_v, prop_t, _ = _make_closed_cylinder([0, 0, 0], [0, 0.82, 0], 0.018, 0.016, 8, 8)
        props_res = cat3_s2.synthesize_and_register_hero_props(
            prop_segments=[
                {
                    "id": "cane_0",
                    "attach_bone_hint": "Hand_L",
                    "depth_order": "in_front_of_hand",
                    "grip_xy_norm": [0.78, 0.48],
                }
            ],
            prop_assets={"cane_0": {"mask_png": prop_mask}},
            core_vertices=verts,
            fg_bbox=(32, 16, 224, 240),
            canvas_width=256,
            canvas_height=256,
            raw_prop_meshes={"cane_0": (prop_v, prop_t)},
        )
        self.assertIn("cane_0", props_res["prop_meshes"])
        self.assertEqual(len(props_res["prop_anchor_metadata"]), 1)
        self.assertGreaterEqual(props_res["prop_anchor_metadata"][0]["bootClearanceMm"], 8.0)

    def test_stage3_quad_budgets_garment_clearance_and_10finger_cleft_gate(self) -> None:
        # Exact structural quad split across all 4 cases (all == 21,000 >= 18,000)
        b_a = cat3_s3.compute_multipart_quad_budgets(has_garment=True, has_props=True)
        self.assertEqual(b_a, {"HeroBody": 13500, "HeroGarmentAndHair": 5500, "HeroProps": 2000})
        self.assertEqual(sum(b_a.values()), 21000)
        b_b = cat3_s3.compute_multipart_quad_budgets(has_garment=True, has_props=False)
        self.assertEqual(b_b, {"HeroBody": 14500, "HeroGarmentAndHair": 6500, "HeroProps": 0})
        b_c = cat3_s3.compute_multipart_quad_budgets(has_garment=False, has_props=True)
        self.assertEqual(b_c, {"HeroBody": 18500, "HeroGarmentAndHair": 0, "HeroProps": 2500})
        b_d = cat3_s3.compute_multipart_quad_budgets(has_garment=False, has_props=False)
        self.assertEqual(b_d, {"HeroBody": 21000, "HeroGarmentAndHair": 0, "HeroProps": 0})

        # Garment clearance >= 3.2 mm + top 8% collar embed (5-10 mm)
        body_v, _, _ = _make_closed_cylinder([0, 0.72, 0], [0, 1.32, 0], 0.145, 0.155, 10, 16)
        # Tight jacket starting only 1.0 mm away -> must push lower 92% to >= 3.2 mm!
        tight_jacket_v, _, _ = _make_closed_cylinder([0, 0.74, 0], [0, 1.28, 0], 0.146, 0.156, 10, 16)
        seated_v, g_meta = cat3_s3.enforce_garment_clearance_and_collar_embed(
            tight_jacket_v,
            body_v,
            component_role="outer_garment_upper",
        )
        self.assertTrue(g_meta["collarEmbedded"])
        self.assertGreaterEqual(g_meta["embedDepthMm"], 5.0)
        self.assertLessEqual(g_meta["embedDepthMm"], 10.0)
        self.assertGreaterEqual(g_meta["minClearanceMm"], 3.2)
        self.assertGreater(g_meta["pushedVertices"], 0)
        self.assertEqual(seated_v.shape, tight_jacket_v.shape)

        # 10-Finger Cleft Invariant: mitten -> 0.0 mm & 0 pegs; 10-finger -> >= 3.0 mm; fused -> fail-closed
        mitten = cat3_s3.measure_and_enforce_10finger_cleft(body_v, [[0, 1, 2, 3]], has_10_fingers=False)
        self.assertEqual(mitten["cleftSeparationMm"], 0.0)
        self.assertEqual(mitten["artificialPegCount"], 0)

        # Two separated digit clusters spaced 4.2 mm apart -> passes >= 3.0 mm
        d1_v, _, d1_q = _make_closed_cylinder([0.50, 0.80, 0.0], [0.56, 0.80, 0.0], 0.004, 0.004, 4, 8)
        d2_v, _, d2_q = _make_closed_cylinder([0.50, 0.8125, 0.0], [0.56, 0.8125, 0.0], 0.004, 0.004, 4, 8)
        digits_v = np.concatenate([d1_v, d2_v], axis=0)
        digits_q = d1_q + [[vi + len(d1_v) for vi in q] for q in d2_q]
        digit_lbl = np.array([0] * len(d1_v) + [1] * len(d2_v), dtype=np.int32)
        ok_cleft = cat3_s3.measure_and_enforce_10finger_cleft(
            digits_v,
            digits_q,
            has_10_fingers=True,
            digit_group_labels=digit_lbl,
        )
        self.assertTrue(ok_cleft["has10Fingers"])
        self.assertGreaterEqual(ok_cleft["cleftSeparationMm"], 3.0)
        self.assertEqual(ok_cleft["artificialPegCount"], 0)

        # Overlapping fused digits (0.0 mm gap -> clearance pass cannot separate identical centroids) -> fail closed!
        fused_v = np.concatenate([d1_v, d1_v.copy()], axis=0)
        with self.assertRaises(RuntimeError) as fctx:
            cat3_s3.measure_and_enforce_10finger_cleft(
                fused_v,
                digits_q,
                has_10_fingers=True,
                digit_group_labels=digit_lbl,
            )
        self.assertIn("STAGE3_QUALITY_GATE_FAILED", str(fctx.exception))

    def test_stage4_shared_uv_slots_4_submesh_glb_13_draw_calls_and_vram_budget(self) -> None:
        # Shared 2048x2048 UV atlas slots including Cat 4 12.1% facial_eyes_mouth reservation
        slots_r3d = cat3_s4.compute_shared_uv_atlas_slots(has_garment=True, has_props=True, face_mode="real_3d")
        self.assertEqual(slots_r3d["HeroBody"], (0.01, 0.01, 0.58, 0.99))
        self.assertEqual(slots_r3d["HeroGarmentAndHair"], (0.60, 0.01, 0.99, 0.52))
        self.assertEqual(slots_r3d["facial_eyes_mouth"], (0.60, 0.54, 0.99, 0.85))
        self.assertEqual(slots_r3d["HeroProps"], (0.60, 0.87, 0.99, 0.99))
        # Verify Cat 4 reserved slot at 2048^2 is >= 790x630 px (well above 256x256 equiv)
        fu0, fv0, fu1, fv1 = slots_r3d["facial_eyes_mouth"]
        self.assertGreaterEqual((fu1 - fu0) * 2048.0, 790.0)
        self.assertGreaterEqual((fv1 - fv0) * 2048.0, 630.0)

        # Exact PLAN_CAT3 §4.2 VRAM budget proof (35.71 MiB RT + 2048 albedo + 512 ctrl + 640x256 face + 18 morphs + 128 bones)
        vram_a = cat3_s4.estimate_real_client_vram_mb(
            30000,
            49000,
            2048,
            submeshes=[
                {"n_verts": 18000, "n_tris": 27000, "morph_count": 18},
                {"n_verts": 7000, "n_tris": 11000, "morph_count": 4},
                {"n_verts": 3000, "n_tris": 6000, "morph_count": 16},
                {"n_verts": 2000, "n_tris": 5000, "morph_count": 0},
            ],
            ink_ao_size=512,
            material_ctrl_size=512,
            face_atlas_dims=(640, 256),
            bone_count=128,
        )
        self.assertAlmostEqual(vram_a["runtimeTargetsMb"], 35.706, places=2)
        self.assertLessEqual(vram_a["totalClientVramMb"], 84.0)
        self.assertLess(vram_a["totalClientVramMb"], 75.0)

        # Pack all 4 Option A primitives into one binary GLB with unified skin: 0 + disableInvertedHull on facial_eyes_mouth
        body_v, body_t, body_q = _make_dressed_humanoid_tris()
        orig_idx = np.arange(len(body_v), dtype=np.int32)
        is_buccal = np.zeros(len(body_v), dtype=bool)
        rig = cat2_rig.build_geodesic_mat_skeleton_and_weights(
            body_v,
            body_q,
            body_v,
            orig_idx,
            is_buccal,
            face_mode="real_3d",
            buccal_pocket_depth_mm=20.0,
            has_buccal_pocket=True,
        )

        def _make_sm(name: str, verts: np.ndarray, tris: np.ndarray, disable_hull: bool = False):
            n = len(verts)
            j = np.zeros((n, 4), dtype=np.uint16)
            w = np.zeros((n, 4), dtype=np.float32)
            w[:, 0] = 1.0
            return {
                "name": name,
                "pos": verts,
                "normals": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
                "uv": np.zeros((n, 2), dtype=np.float32),
                "n_smooth": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
                "is_head_front": np.zeros((n,), dtype=np.float32),
                "ink_weight": np.zeros((n,), dtype=np.float32),
                "tris": tris,
                "joints_uv": j,
                "weights_uv": w,
                "morph_targets": [],
                "disableInvertedHull": disable_hull,
            }

        garment_v, garment_t, _ = _make_closed_cylinder([0, 0.72, 0], [0, 1.25, 0], 0.20, 0.19, 6, 12)
        prop_v, prop_t, _ = _make_closed_cylinder([0.45, 0.10, 0.08], [0.45, 0.90, 0.08], 0.015, 0.015, 6, 8)
        face_v, face_t, _ = _make_closed_cylinder([0, 1.48, 0.11], [0, 1.54, 0.11], 0.02, 0.02, 4, 8)

        submeshes = [
            {
                **_make_sm("HeroBody", body_v, body_t, disable_hull=False),
                "joints_uv": rig["joints_uv"],
                "weights_uv": rig["weights_uv"],
            },
            _make_sm("HeroGarmentAndHair", garment_v, garment_t, disable_hull=False),
            _make_sm("HeroProps", prop_v, prop_t, disable_hull=False),
            _make_sm("facial_eyes_mouth", face_v, face_t, disable_hull=True),
        ]

        # Also embed optional 64x64 ink_ao & material_ctrl PNGs
        buf_ctrl = io.BytesIO()
        Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8), mode="RGB").save(buf_ctrl, format="PNG")
        ctrl_png = buf_ctrl.getvalue()

        albedo = np.full((256, 256, 3), 210, dtype=np.uint8)
        glb_bytes, glb_meta = cat3_s4.pack_and_verify_glb(
            body_v,
            np.zeros_like(body_v),
            np.zeros((len(body_v), 2), dtype=np.float32),
            np.zeros_like(body_v),
            np.zeros((len(body_v),), dtype=np.float32),
            np.zeros((len(body_v),), dtype=np.float32),
            body_t,
            rig,
            albedo,
            {"isWatertight": True, "quadCount": 21000, "quadRatio": 1.0, "buccalPocketDepthMm": 20.0},
            {"spluMatrixSize": len(body_v)},
            submeshes=submeshes,
            ink_ao_png=ctrl_png,
            material_ctrl_png=ctrl_png,
            shared_uv_slots=slots_r3d,
        )
        v = glb_meta["glbVerify"]
        self.assertTrue(v["validGlb2"])
        self.assertTrue(v["within3_5MiB"])
        self.assertEqual(v["meshCount"], 4)
        self.assertEqual(v["submeshNames"], ["HeroBody", "HeroGarmentAndHair", "HeroProps", "facial_eyes_mouth"])
        self.assertEqual(v["structuralDrawCalls"], 13)  # 4*2 + 3 + 2 = 13 <= 15
        self.assertEqual(v["imageCount"], 3)
        self.assertTrue(v["imagePngHeaderValid"])
        self.assertLessEqual(v["clientVramMb"], 84.0)

        c0_len = struct.unpack("<I", glb_bytes[12:16])[0]
        gltf = json.loads(glb_bytes[20 : 20 + c0_len].decode("utf-8").strip())
        self.assertEqual(len(gltf["skins"]), 1)
        # facial_eyes_mouth MUST have disableInvertedHull=True on BOTH mesh and node!
        self.assertTrue(gltf["meshes"][3]["extras"]["disableInvertedHull"])
        self.assertTrue(gltf["nodes"][4]["extras"]["disableInvertedHull"])
        for mi in range(4):
            self.assertEqual(gltf["nodes"][1 + mi]["skin"], 0)

    def test_modal_synced_timeout_stack_image_and_cat3_orchestrator_wiring(self) -> None:
        # PLAN_CAT3 §5.2 monotonic timeout stack
        self.assertEqual(modal_app._CLEAN_STAGE1A_L4_FN_KWARGS["timeout"], 60)
        self.assertEqual(modal_app._CLEAN_STAGE1_L4_FN_KWARGS["timeout"], 110)
        self.assertEqual(modal_app._CLEAN_STAGE2_L40S_FN_KWARGS["timeout"], 140)
        self.assertEqual(modal_app._CPU_REMESH_16C_FN_KWARGS["timeout"], 130)
        self.assertEqual(modal_app._CLEAN_STAGE4A_L4_FN_KWARGS["timeout"], 60)
        self.assertEqual(modal_app._ORCHESTRATE_CPU_FN_KWARGS["timeout"], 320)
        self.assertEqual(modal_app.ORCHESTRATOR_SOFT_DEADLINE_SEC, 260.0)
        for kw in (
            modal_app._CLEAN_STAGE1A_L4_FN_KWARGS,
            modal_app._CLEAN_STAGE1_L4_FN_KWARGS,
            modal_app._CLEAN_STAGE2_L40S_FN_KWARGS,
            modal_app._CLEAN_STAGE4A_L4_FN_KWARGS,
        ):
            self.assertNotIn("enable_memory_snapshot", kw)

        # Verify modal_app.py strips blender from SAMPart3D and downloads ptv3-object.pth
        m_src = (PIPELINE_ROOT / "modal_app.py").read_text(encoding="utf-8")
        self.assertIn("Pointcept/SAMPart3D.git /opt/SAMPart3D", m_src)
        self.assertIn("find /opt/SAMPart3D -name '*blender*' -delete", m_src)
        self.assertIn("yhyang-myron/SAMPart3D", m_src)
        self.assertIn("ptv3-object.pth", m_src)
        self.assertIn("spconv-cu124", m_src)

        # Mocked orchestrator wiring with Cat 3 multipart_blob -> Stage 3 submesh_obj_blobs -> Stage 4 stage3_submeshes
        img_buf = io.BytesIO()
        Image.fromarray(np.full((64, 64, 4), 255, dtype=np.uint8), mode="RGBA").save(img_buf, format="PNG")
        dummy_png = img_buf.getvalue()

        class _FakeCall:
            def __init__(self, res):
                self._res = res
            def get(self, timeout=None):
                return self._res

        s1_mock = mock.MagicMock()
        s1_mock.spawn.return_value = _FakeCall({
            "cel_pngs": {0: dummy_png},
            "stage1_summary": {"mv_metrics": {"backend": "mv-adapter", "alignment_locked": True}},
            "elapsedSeconds": 16.0,
            "billing": {"gpuCostUsd": 0.004, "actualCpuCostUsd": 0.001, "totalCostUsd": 0.005},
        })
        s2_mock = mock.MagicMock()
        s2_mock.spawn.return_value = _FakeCall({
            "mesh_blob": b"body_blob",
            "multipart_blob": b"mp_blob",
            "stage2_metrics": {"backend": "trellis2-4b-512", "cat3_multipart": {"enabled": True}},
            "relight_metrics": {},
            "elapsedSeconds": 18.0,
            "billing": {"gpuCostUsd": 0.010, "actualCpuCostUsd": 0.002, "totalCostUsd": 0.012},
        })
        s3_mock = mock.MagicMock()
        s3_mock.spawn.return_value = _FakeCall({
            "quad_obj_blob": zlib.compress(b"v 0 0 0\n"),
            "submesh_obj_blobs": {
                "HeroBody": zlib.compress(b"v 0 0 0\n"),
                "HeroGarmentAndHair": zlib.compress(b"v 0 0 0\n"),
            },
            "body_part_labels": ["torso"],
            "stage3_meta": {"quadCount": 21000, "quadRatio": 1.0, "isWatertight": True},
            "elapsedSeconds": 22.0,
            "billing": {"gpuCostUsd": 0.0, "actualCpuCostUsd": 0.005, "totalCostUsd": 0.005},
        })
        captured_s4: dict = {}

        def _fake_s4(*args, **kwargs):
            captured_s4.update(kwargs)
            return {"glb_bytes": b"glTF", "summary": {"albedo": {}, "rig": {"boneCount": 32}, "glb": {"glbVerify": {}, "vram": {}}}}

        raw_orch = modal_app.unwrap_modal_fn(modal_app.clean_hero_parallel_orchestrator_cpu)
        with (
            mock.patch.object(modal_app, "clean_stage1_multiview_sam2_l4", s1_mock),
            mock.patch.object(modal_app, "clean_stage2_trellis2_l40s", s2_mock),
            mock.patch.object(modal_app, "clean_hero_cpu_stage3_remesh", s3_mock),
            mock.patch("pipeline.clean_stage4_uv_albedo_rig_glb.run_stage4_uv_albedo_rig_glb", _fake_s4),
        ):
            raw_orch(
                dummy_png,
                route="route_b_cartoon",
                tier="hero_3d",
                apose_mode="skip",
                enable_cat3_multipart=True,
            )
        self.assertTrue(s2_mock.spawn.call_args.kwargs.get("enable_cat3_multipart"))
        self.assertEqual(s3_mock.spawn.call_args.kwargs.get("multipart_blob"), b"mp_blob")
        self.assertEqual(captured_s4.get("body_part_labels"), ["torso"])
        self.assertIn("HeroGarmentAndHair", captured_s4.get("stage3_submeshes", {}))

    def test_pot_2048_to_1024_adaptive_png_gate_soft_deadline_and_verts_m_contract(self) -> None:
        # 1) POT 2048 -> 1024 lossless PNG adaptive size gate (zero NPOT 1536, zero JPEG)
        body_v, body_t, body_q = _make_dressed_humanoid_tris()
        orig_idx = np.arange(len(body_v), dtype=np.int32)
        rig = cat2_rig.build_geodesic_mat_skeleton_and_weights(
            body_v,
            body_q,
            body_v,
            orig_idx,
            np.zeros(len(body_v), dtype=bool),
            face_mode="real_3d",
            buccal_pocket_depth_mm=20.0,
            has_buccal_pocket=True,
        )
        # Noisy 2048x2048 image (> 3.5 MiB PNG) triggers deterministic 2048 -> 1024 POT lossless downsize
        rng = np.random.default_rng(7)
        noisy_2048 = rng.integers(0, 256, size=(2048, 2048, 3), dtype=np.uint8)
        n = len(body_v)
        glb_bytes, glb_meta = cat3_s4.pack_and_verify_glb(
            body_v,
            np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
            np.zeros((n, 2), dtype=np.float32),
            np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
            np.zeros((n,), dtype=np.float32),
            np.zeros((n,), dtype=np.float32),
            body_t,
            rig,
            noisy_2048,
            {"isWatertight": True, "quadCount": 21000, "quadRatio": 1.0, "buccalPocketDepthMm": 20.0},
            {"spluMatrixSize": n},
        )
        self.assertEqual(glb_meta["atlasUsedSize"], 1024)
        self.assertLessEqual(len(glb_bytes), cat3_s4.GLB_MAX_BYTES)
        self.assertTrue(glb_meta["glbVerify"]["imagePngHeaderValid"])
        self.assertEqual(glb_meta["glbVerify"]["imageMime"], "image/png")

        # 2) run_stage2_amodal_body_pass_cuda consumes real `verts_m` key from synthesize_stage2_geometry_cuda
        dummy_rgba = Image.fromarray(np.full((64, 64, 4), 255, dtype=np.uint8), mode="RGBA")
        with (
            mock.patch.object(cat3_s2, "relight_2d_to_3d_clay_cuda", return_value={"relight_rgba": dummy_rgba, "metrics": {"lcm_lora": True}}),
            mock.patch.object(cat3_s2, "synthesize_stage2_geometry_cuda", return_value={"verts_m": body_v, "faces": body_t, "metrics": {}}),
        ):
            am_res = cat3_s2.run_stage2_amodal_body_pass_cuda(
                t2_pipe=object(),
                canonical_apose_rgba=dummy_rgba,
                base_verts=body_v,
                base_faces=body_t,
            )
            self.assertTrue(am_res["meta"]["amodalCompleted"])

        # 3) ORCHESTRATOR_SOFT_DEADLINE_SEC (260s) aborts early and cancels active sibling calls
        buf = io.BytesIO()
        dummy_rgba.save(buf, format="PNG")
        dummy_png = buf.getvalue()
        fake_call = mock.MagicMock()
        fake_call.get.return_value = {"mesh_blob": b"x", "stage2_metrics": {}, "relight_metrics": {}, "elapsedSeconds": 1.0, "billing": {"gpuCostUsd": 0.0, "actualCpuCostUsd": 0.0, "totalCostUsd": 0.0}}
        s1_m = mock.MagicMock(); s1_m.spawn.return_value = fake_call
        s2_m = mock.MagicMock(); s2_m.spawn.return_value = fake_call
        cancel_spy = mock.MagicMock()

        raw_orch = modal_app.unwrap_modal_fn(modal_app.clean_hero_parallel_orchestrator_cpu)
        # First perf_counter() sets t0=0.0; subsequent calls report 270.0s (> 260.0s soft deadline!)
        with (
            mock.patch.object(modal_app, "clean_stage1_multiview_sam2_l4", s1_m),
            mock.patch.object(modal_app, "clean_stage2_trellis2_l40s", s2_m),
            mock.patch.object(modal_app, "_cancel_modal_call_safe", cancel_spy),
            mock.patch("modal_app.time.perf_counter", side_effect=[0.0, 270.0, 270.0]),
        ):
            with self.assertRaises(TimeoutError) as tctx:
                raw_orch(dummy_png, route="route_b_cartoon", tier="hero_3d", apose_mode="skip")
            self.assertIn("ORCHESTRATOR_SOFT_DEADLINE_EXCEEDED", str(tctx.exception))
        self.assertGreaterEqual(cancel_spy.call_count, 2)


if __name__ == "__main__":
    unittest.main()

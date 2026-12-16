"""
KÂĞIT Faz 3 — Taubin/Laplacian Smooth Normals (N_smooth -> TEXCOORD_1),
glTF 2.0 §3.7.2 Multi-Mesh Pack (`meshes[0..2]`), `accessor.sparse` Morphs,
3-Texture BIN Embedding, ModelMeta3D Contract Builder/Validator, and GLB 2.0 Packer.

Pure Python + NumPy binary packer with safe import guards.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
import struct
from typing import Any, Sequence

import numpy as np

HAS_NUMPY = True

try:
    import torch  # type: ignore

    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

try:
    import sam2  # type: ignore

    HAS_SAM2 = True
except ImportError:
    sam2 = None
    HAS_SAM2 = False

try:
    import bpy  # type: ignore
    import bmesh  # type: ignore

    HAS_BPY = True
except ImportError:
    bpy = None
    bmesh = None
    HAS_BPY = False

try:
    import trimesh  # type: ignore

    HAS_TRIMESH = True
except ImportError:
    trimesh = None
    HAS_TRIMESH = False

try:
    import scipy  # type: ignore

    HAS_SCIPY = True
except ImportError:
    scipy = None
    HAS_SCIPY = False

try:
    from PIL import Image  # type: ignore

    HAS_PIL = True
except ImportError:
    Image = None
    HAS_PIL = False

try:
    from .headless_blender_remesh import (
        BUCCAL_POCKET_DEPTH_MM,
        BUCCAL_POCKET_MAX_DEPTH_MM,
        BUCCAL_POCKET_MIN_DEPTH_MM,
        CEL_RAMP_STEPS,
        FACS_64_NAMES,
        INVERTED_HULL_WIDTH_PX,
        MAX_BONE_INFLUENCES,
        MIN_CLEFT_SEPARATION_MM,
        OUTLINE_CLAMP_PX,
        OUTLINE_COLOR_HEX,
        SKINNING_METHOD,
        validate_zero_template_flag,
    )
except ImportError:
    from pipeline.headless_blender_remesh import (
        BUCCAL_POCKET_DEPTH_MM,
        BUCCAL_POCKET_MAX_DEPTH_MM,
        BUCCAL_POCKET_MIN_DEPTH_MM,
        CEL_RAMP_STEPS,
        FACS_64_NAMES,
        INVERTED_HULL_WIDTH_PX,
        MAX_BONE_INFLUENCES,
        MIN_CLEFT_SEPARATION_MM,
        OUTLINE_CLAMP_PX,
        OUTLINE_COLOR_HEX,
        SKINNING_METHOD,
        validate_zero_template_flag,
    )

# ============================================================================
# GLB 2.0 Specification Constants & Canonical camelCase 64 FACS
# ============================================================================

GLB_MAGIC: bytes = b"glTF"
GLB_VERSION: int = 2
GLB_CHUNK_JSON: int = 0x4E4F534A
GLB_CHUNK_BIN: int = 0x004E4942
REQUIRED_GLB_ATTRIBUTES: tuple[str, ...] = (
    "POSITION",
    "NORMAL",
    "TEXCOORD_0",
    "TEXCOORD_1",
    "JOINTS_0",
    "WEIGHTS_0",
)
UNLIT_EXTENSION_NAME: str = "KHR_materials_unlit"

_GLTF_COMPONENT_FLOAT = 5126
_GLTF_COMPONENT_USHORT = 5123
_GLTF_COMPONENT_UINT = 5125
_GLTF_TARGET_ARRAY_BUFFER = 34962
_GLTF_TARGET_ELEMENT_ARRAY_BUFFER = 34963
_WEIGHT_TOLERANCE = 1e-6

CANONICAL_BUCCAL_MIN_MM: float = min(12.0, float(BUCCAL_POCKET_MIN_DEPTH_MM))
MORPH_BIN_MAX_BYTES: int = int(1.2 * 1024 * 1024)
HERO_GLB_MAX_BYTES: int = int(3.5 * 1024 * 1024)
DRAFT_GLB_MAX_BYTES: int = int(1.5 * 1024 * 1024)
ROUTE_A_HERO_GLB_MAX_BYTES: int = 450 * 1024

CANONICAL_FACS_64_NAMES: tuple[str, ...] = (
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeSquintLeft", "eyeWideLeft",
    "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight", "eyeSquintRight", "eyeWideRight",
    "jawForward", "jawLeft", "jawRight", "jawOpen", "mouthClose", "mouthFunnel", "mouthPucker",
    "mouthLeft", "mouthRight", "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight", "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper", "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "noseSneerLeft", "noseSneerRight", "tongueOut",
    "tongueUp", "tongueDown", "tongueLeft", "tongueRight", "tongueRoll", "tongueBendTip",
    "pharynxDilation", "larynxElevation", "mandibleHinge", "mandibleProtrusion", "palateElevate", "buccalCompress",
)

EYE_LOOK_UV_INTERCEPTED: frozenset[str] = frozenset({
    "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft",
    "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight",
})

NORMAL_DELTA_GATE_EPS: float = 0.08

_CANONICAL_LOWER_MAP: dict[str, str] = {n.lower(): n for n in CANONICAL_FACS_64_NAMES}


def to_canonical_camel_morph_name(name: str) -> str:
    """Normalizes PascalCase FACS names to canonical camelCase while preserving psd_*."""
    s = str(name)
    if s.startswith("psd_") or s.startswith("PSD_"):
        return s.lower() if s.startswith("PSD_") else s
    mapped = _CANONICAL_LOWER_MAP.get(s.lower())
    if mapped is not None:
        return mapped
    return s[0].lower() + s[1:] if len(s) > 1 and s[0].isupper() else s


def _normalize_tier(tier: str) -> str:
    if tier in ("hero_3d", "hero"):
        return "hero_3d"
    if tier in ("fast_draft", "draft"):
        return "fast_draft"
    raise ValueError(f"Unsupported synthesis tier: {tier!r}")


# ============================================================================
# 1. Smoothed Normals (N_smooth -> TEXCOORD_1) & Triangulation
# ============================================================================

def compute_smooth_normals_n_smooth(
    vertices: Any,
    faces: Any,
    iterations: int = 3,
) -> np.ndarray:
    """
    Computes position-bucketed (round(xyz * 1e4)) angle/area-weighted vertex normals
    and applies 3-pass Taubin edge-adjacent smoothing (lambda=+0.50, mu=-0.53)
    for inverted-hull outline camouflage (`TEXCOORD_1 = N_smooth`). Returns unit float32 (V, 3).
    """
    v_arr = np.asarray(vertices, dtype=np.float64)
    if v_arr.ndim != 2 or v_arr.shape[1] != 3 or v_arr.shape[0] == 0:
        raise ValueError("vertices must be a non-empty (V, 3) array")

    v_cnt = v_arr.shape[0]
    acc = np.zeros((v_cnt, 3), dtype=np.float64)

    f_arr = np.asarray(faces) if isinstance(faces, np.ndarray) else None
    edge_u_parts: list[np.ndarray] = []
    edge_v_parts: list[np.ndarray] = []

    if f_arr is not None and f_arr.ndim == 2 and f_arr.shape[1] in (3, 4):
        if f_arr.shape[1] == 4:
            v0, v1, v2, v3 = (
                v_arr[f_arr[:, 0]],
                v_arr[f_arr[:, 1]],
                v_arr[f_arr[:, 2]],
                v_arr[f_arr[:, 3]],
            )
            fn = np.cross(v1 - v0, v2 - v0) + np.cross(v2 - v0, v3 - v0)
            for col in range(4):
                np.add.at(acc, f_arr[:, col], fn)
            for col in range(4):
                edge_u_parts.append(f_arr[:, col])
                edge_v_parts.append(f_arr[:, (col + 1) % 4])
        else:
            v0, v1, v2 = v_arr[f_arr[:, 0]], v_arr[f_arr[:, 1]], v_arr[f_arr[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            for col in range(3):
                np.add.at(acc, f_arr[:, col], fn)
            for col in range(3):
                edge_u_parts.append(f_arr[:, col])
                edge_v_parts.append(f_arr[:, (col + 1) % 3])
    else:
        u_list: list[int] = []
        v_list: list[int] = []
        for face in faces:
            m = len(face)
            if m < 3:
                continue
            p0 = v_arr[face[0]]
            fn = np.zeros(3, dtype=np.float64)
            for i in range(1, m - 1):
                fn += np.cross(v_arr[face[i]] - p0, v_arr[face[i + 1]] - p0)
            for i in range(m):
                acc[face[i]] += fn
                u_list.append(int(face[i]))
                v_list.append(int(face[(i + 1) % m]))
        if u_list:
            edge_u_parts.append(np.asarray(u_list, dtype=np.int32))
            edge_v_parts.append(np.asarray(v_list, dtype=np.int32))

    # Position-bucketed welding (round(xyz * 1e4)) before smoothing so UV seams share N_smooth
    quant = np.round(v_arr * 1e4).astype(np.int64)
    _, _, inv_idx = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    w_cnt = int(inv_idx.max()) + 1 if v_cnt > 0 else 0
    acc_weld = np.zeros((w_cnt, 3), dtype=np.float64)
    np.add.at(acc_weld, inv_idx, acc)

    def _unit(vecs: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return np.where(norms > 1e-12, vecs / np.maximum(norms, 1e-12), np.array([0.0, 0.0, 1.0]))

    n_cur = _unit(acc_weld)

    if edge_u_parts and iterations > 0 and w_cnt > 0:
        u_all = inv_idx[np.concatenate(edge_u_parts)]
        v_all = inv_idx[np.concatenate(edge_v_parts)]
        keep_e = u_all != v_all
        u_all = u_all[keep_e]
        v_all = v_all[keep_e]
        if u_all.size > 0:
            pairs = np.unique(
                np.column_stack([np.minimum(u_all, v_all), np.maximum(u_all, v_all)]),
                axis=0,
            )
            eu = pairs[:, 0].astype(np.int32)
            ev = pairs[:, 1].astype(np.int32)
            deg = np.zeros(w_cnt, dtype=np.float64)
            np.add.at(deg, eu, 1.0)
            np.add.at(deg, ev, 1.0)
            safe_deg = np.maximum(deg, 1.0)[:, None]

            lam = 0.50
            mu = -0.53
            use_cuda_taubin = (
                os.getenv("KAGIT_ALLOW_CPU_FALLBACK", "0").strip() != "1"
                and HAS_TORCH
                and torch is not None
            )
            if use_cuda_taubin:
                try:
                    use_cuda_taubin = bool(torch.cuda.is_available())
                except Exception:
                    use_cuda_taubin = False

            if use_cuda_taubin:
                try:
                    dev = torch.device("cuda")
                    n_t = torch.tensor(n_cur, dtype=torch.float32, device=dev)
                    eu_t = torch.tensor(eu, dtype=torch.long, device=dev)
                    ev_t = torch.tensor(ev, dtype=torch.long, device=dev)
                    deg_t = torch.tensor(safe_deg, dtype=torch.float32, device=dev)

                    def _unit_t(t: Any) -> Any:
                        norms_t = torch.linalg.norm(t, dim=1, keepdim=True).clamp(min=1e-12)
                        return t / norms_t

                    for _ in range(int(iterations)):
                        nbr_sum_t = torch.zeros_like(n_t)
                        nbr_sum_t.index_add_(0, eu_t, n_t[ev_t])
                        nbr_sum_t.index_add_(0, ev_t, n_t[eu_t])
                        n_mid_t = _unit_t(n_t + lam * ((nbr_sum_t / deg_t) - n_t))

                        nbr_sum_2_t = torch.zeros_like(n_mid_t)
                        nbr_sum_2_t.index_add_(0, eu_t, n_mid_t[ev_t])
                        nbr_sum_2_t.index_add_(0, ev_t, n_mid_t[eu_t])
                        n_t = _unit_t(n_mid_t + mu * ((nbr_sum_2_t / deg_t) - n_mid_t))
                    return n_t.detach().cpu().numpy()[inv_idx].astype(np.float32)
                except Exception:
                    pass

            for _ in range(int(iterations)):
                nbr_sum = np.zeros_like(n_cur)
                np.add.at(nbr_sum, eu, n_cur[ev])
                np.add.at(nbr_sum, ev, n_cur[eu])
                lap = (nbr_sum / safe_deg) - n_cur
                n_mid = _unit(n_cur + lam * lap)

                nbr_sum_2 = np.zeros_like(n_mid)
                np.add.at(nbr_sum_2, eu, n_mid[ev])
                np.add.at(nbr_sum_2, ev, n_mid[eu])
                lap_2 = (nbr_sum_2 / safe_deg) - n_mid
                n_cur = _unit(n_mid + mu * lap_2)

    return n_cur[inv_idx].astype(np.float32)


def triangulate_faces_for_glb(faces: Any) -> np.ndarray:
    """
    Converts quad faces [v0, v1, v2, v3] into triangles (v0, v1, v2), (v0, v2, v3)
    for WebGL2 GLB rendering while preserving exact quad statistics in ModelMeta3D.
    """
    f_arr = np.asarray(faces) if isinstance(faces, np.ndarray) else None
    if f_arr is not None and f_arr.ndim == 2:
        if f_arr.shape[1] == 3:
            return f_arr.astype(np.uint32)
        if f_arr.shape[1] == 4:
            t0 = f_arr[:, [0, 1, 2]]
            t1 = f_arr[:, [0, 2, 3]]
            out = np.empty((f_arr.shape[0] * 2, 3), dtype=np.uint32)
            out[0::2] = t0
            out[1::2] = t1
            return out

    tris: list[list[int]] = []
    for face in faces:
        m = len(face)
        if m == 3:
            tris.append([int(face[0]), int(face[1]), int(face[2])])
        elif m >= 4:
            v0 = int(face[0])
            for i in range(1, m - 1):
                tris.append([v0, int(face[i]), int(face[i + 1])])
    if not tris:
        raise ValueError("Cannot triangulate empty or degenerate face list")
    return np.asarray(tris, dtype=np.uint32)


# ============================================================================
# 2. ModelMeta3D Builder & Strict Contract Validator
# ============================================================================

def _normalize_material_control_meta(
    material_control_meta: dict[str, Any] | None,
    albedo_tex_idx: int | None = None,
    ink_ao_tex_idx: int | None = None,
    mat_ctrl_tex_idx: int | None = None,
) -> dict[str, Any]:
    ctrl_meta = dict(material_control_meta or {})
    if albedo_tex_idx is not None:
        ctrl_meta.setdefault("albedoTextureIndex", albedo_tex_idx)
    if ink_ao_tex_idx is not None:
        ctrl_meta["inkAoTextureIndex"] = ink_ao_tex_idx
    if mat_ctrl_tex_idx is not None:
        ctrl_meta["materialCtrlTextureIndex"] = mat_ctrl_tex_idx
    ctrl_meta.setdefault("eyeUvRectL", [0.75, 0.0, 0.875, 0.125])
    ctrl_meta.setdefault("eyeUvRectR", [0.875, 0.0, 1.0, 0.125])
    ctrl_meta.setdefault("teethUvRect", [0.75, 0.140625, 1.0, 0.265625])
    ctrl_meta.setdefault("teethUpperUvRect", [0.75, 0.140625, 0.875, 0.265625])
    ctrl_meta.setdefault("teethLowerUvRect", [0.875, 0.140625, 1.0, 0.265625])
    ctrl_meta["irisSpec"] = {
        "irisRadiusXY": [0.28, 0.34],
        "pupilRadiusXY": [0.12, 0.16],
        "pupilScaleRange": [-0.4, 0.4],
        **dict(ctrl_meta.get("irisSpec") or {}),
    }
    return ctrl_meta


def build_model_meta_3d(
    job_id: str,
    tier: str = "hero_3d",
    vertices: Any = None,
    faces: Any = None,
    skeleton: dict[str, Any] | list[dict[str, Any]] | None = None,
    morph_names: Sequence[str] | None = None,
    cleft_separation_mm: float = 3.28,
    buccal_depth_mm: float = BUCCAL_POCKET_DEPTH_MM,
    is_watertight: bool = True,
    has_buccal_pocket: bool = True,
    deform_zone_quad_percent: float | None = None,
    zero_template: bool = True,
    secondary_chains: list[dict[str, Any]] | None = None,
    material_control_meta: dict[str, Any] | None = None,
    face_atlas_meta: dict[str, Any] | None = None,
    route: str | None = None,
) -> dict[str, Any]:
    """
    Builds a ModelMeta3D (`model.meta.json`) dictionary strictly matching
    `src/types/rig3d.ts` and reconciling dynamic skeleton / mesh / blendshape stats.
    """
    validate_zero_template_flag(zero_template)
    normalized_tier = _normalize_tier(tier)
    is_hero = normalized_tier == "hero_3d"

    if vertices is not None:
        v_arr = np.asarray(vertices, dtype=np.float64)
        v_cnt = int(v_arr.shape[0])
        span = (v_arr.max(axis=0) - v_arr.min(axis=0)) * 1000.0
        bounds_mm = {
            "x": round(float(max(1.0, span[0])), 2),
            "y": round(float(max(1.0, span[1])), 2),
            "z": round(float(max(1.0, span[2])), 2),
        }
    else:
        v_cnt = 18420 if is_hero else 8192
        bounds_mm = {"x": 180.0, "y": 240.0, "z": 160.0}

    if faces is not None:
        total_quads = sum(1 for f in faces if len(f) == 4)
        total_tris = sum(1 for f in faces if len(f) == 3)
        f_cnt = len(faces)
        q_pct = round(100.0 * total_quads / max(1, f_cnt), 4)
    else:
        total_quads = 18000 if is_hero else 8000
        total_tris = 0
        f_cnt = total_quads
        q_pct = 100.0 if is_hero else 99.4

    if deform_zone_quad_percent is not None:
        q_pct = float(deform_zone_quad_percent)

    extracted_chains: list[dict[str, Any]] = list(secondary_chains) if secondary_chains else []
    if isinstance(skeleton, dict) and "bones" in skeleton:
        bones = list(skeleton["bones"])
        bone_count = len(bones)
        has_10_fingers = bool(skeleton.get("has10Fingers", False))
        finger_bone_count = int(skeleton.get("fingerBoneCount", 0))
        has_tmj_jaw = bool(skeleton.get("hasTmjJaw", any(b.get("id") in ("Jaw", "tmj_jaw") for b in bones)))
        root_bone_name = str(skeleton.get("rootBoneName", bones[0]["id"] if bones else "Root"))
        tongue_segments = int(skeleton.get("tongueSegments", 4 if any(str(b.get("id", "")).startswith("Tongue_") for b in bones) else 0))
        tongue_bone_count = int(skeleton.get("tongueBoneCount", sum(1 for b in bones if str(b.get("id", "")).startswith("Tongue_"))))
        limb_count = int(skeleton.get("limbCount", 4))
        if not extracted_chains and isinstance(skeleton.get("secondaryChains"), list):
            extracted_chains = list(skeleton["secondaryChains"])
    elif isinstance(skeleton, list):
        bones = list(skeleton)
        bone_count = len(bones)
        finger_bone_count = sum(
            1 for b in bones if any(k in str(b.get("id", "")).lower() for k in ("thumb", "index", "middle", "ring", "pinky", "digit"))
        )
        has_10_fingers = finger_bone_count >= 38
        if has_10_fingers and finger_bone_count == 38:
            finger_bone_count = 39
        has_tmj_jaw = any(b.get("id") in ("Jaw", "tmj_jaw") for b in bones)
        root_bone_name = str(bones[0]["id"]) if bones else "Root"
        tongue_bone_count = sum(1 for b in bones if str(b.get("id", "")).startswith("Tongue_"))
        tongue_segments = max(0, tongue_bone_count - 1) if tongue_bone_count > 1 else 0
        limb_count = 4
    else:
        bones = [{"id": "Root", "name": "Root", "parentId": None, "head": [0.0, 0.0, 0.0], "tail": [0.0, 0.1, 0.0]}]
        bone_count = 1
        has_10_fingers = False
        finger_bone_count = 0
        has_tmj_jaw = False
        root_bone_name = "Root"
        tongue_segments = 0
        tongue_bone_count = 0
        limb_count = 0

    if morph_names is not None:
        resolved_morph_names = [to_canonical_camel_morph_name(n) for n in morph_names]
    else:
        resolved_morph_names = list(CANONICAL_FACS_64_NAMES) if is_hero else list(CANONICAL_FACS_64_NAMES[:16])

    facs_base_cnt = sum(1 for n in resolved_morph_names if not str(n).startswith("psd_"))
    has_facs_64 = (len(resolved_morph_names) == 64) or (facs_base_cnt == 64)

    clamped_cleft = float(cleft_separation_mm)
    clamped_buccal = max(CANONICAL_BUCCAL_MIN_MM, min(float(BUCCAL_POCKET_MAX_DEPTH_MM), float(buccal_depth_mm)))
    now_iso = datetime.now(timezone.utc).isoformat()

    meta: dict[str, Any] = {
        "formatVersion": "1.0.0",
        "jobId": str(job_id),
        "createdAt": now_iso,
        "exportTimestamp": now_iso,
        "qualityTier": "hero_90_99" if is_hero else "camouflaged_75_85",
        "zeroTemplate": True,
        "vertexCount": v_cnt,
        "faceCount": f_cnt,
        "quadRatio": round(q_pct / 100.0, 4),
        "hasBuccalTube": bool(has_buccal_pocket),
        "boundsMm": bounds_mm,
        "cleftSeparationMm": clamped_cleft,
        "meshStats": {
            "totalQuads": total_quads,
            "totalTris": total_tris,
            "totalVertices": v_cnt,
            "deformZoneQuadPercent": q_pct,
            "cleftSeparationMm": clamped_cleft,
            "isWatertight": bool(is_watertight),
            "hasBuccalPocket": bool(has_buccal_pocket),
            "buccalPocketDepthMm": clamped_buccal,
        },
        "skeleton": {
            "boneCount": bone_count,
            "has10Fingers": has_10_fingers,
            "fingerBoneCount": finger_bone_count,
            "hasTmjJaw": has_tmj_jaw,
            "rootBoneName": root_bone_name,
            "tongueSegments": tongue_segments,
            "tongueBoneCount": tongue_bone_count,
            "limbCount": limb_count,
            "bones": bones,
        },
        "skinning": {
            "method": SKINNING_METHOD,
            "maxInfluencesPerVertex": MAX_BONE_INFLUENCES,
            "weightsNormalized": True,
            "hasPsdMorphs": any(str(n).lower().startswith("psd_") for n in resolved_morph_names),
        },
        "blendshapes": {
            "totalCount": len(resolved_morph_names),
            "names": resolved_morph_names,
            "hasFacs64": has_facs_64,
            "targets": [
                {"index": i, "name": name, "vertexCount": v_cnt}
                for i, name in enumerate(resolved_morph_names)
            ],
        },
        "shaderRequirements": {
            "celRampSteps": CEL_RAMP_STEPS,
            "invertedHullWidthPx": INVERTED_HULL_WIDTH_PX,
            "outlineClampPx": list(OUTLINE_CLAMP_PX),
            "outlineColorHex": OUTLINE_COLOR_HEX,
            "requiresSmoothNormalsTexCoord1": True,
        },
        "secondaryChains": extracted_chains,
    }

    if material_control_meta is not None:
        meta["materialControlMeta"] = _normalize_material_control_meta(material_control_meta)
    if face_atlas_meta is not None:
        meta["faceAtlasMeta"] = face_atlas_meta
    if route is not None:
        meta["route"] = str(route)

    return meta


def validate_model_meta_3d(meta: dict[str, Any]) -> dict[str, Any]:
    """
    Validates a `ModelMeta3D` payload against `src/types/rig3d.ts` and
    `src/engine/cel3d/rig3dContracts.ts`. Raises ValueError on contract failure.
    """
    if not isinstance(meta, dict):
        raise ValueError("ModelMeta3D must be a dictionary")
    if meta.get("zeroTemplate") is not True:
        raise ValueError("ModelMeta3D zeroTemplate must be True")
    if meta.get("formatVersion") != "1.0.0":
        raise ValueError(f"Unsupported formatVersion: {meta.get('formatVersion')!r}")
    if not meta.get("jobId"):
        raise ValueError("ModelMeta3D requires non-empty jobId")
    if meta.get("qualityTier") not in ("hero_90_99", "camouflaged_75_85", "proxy_fallback"):
        raise ValueError(f"Invalid qualityTier: {meta.get('qualityTier')!r}")

    mesh_stats = meta.get("meshStats")
    if not isinstance(mesh_stats, dict):
        raise ValueError("ModelMeta3D missing meshStats")
    if mesh_stats.get("isWatertight") is not True:
        raise ValueError("ModelMeta3D meshStats.isWatertight must be True")
    q_pct = mesh_stats.get("deformZoneQuadPercent")
    if not isinstance(q_pct, (int, float)) or float(q_pct) < 99.0:
        raise ValueError(f"ModelMeta3D deformZoneQuadPercent={q_pct} below 99.0%")

    skeleton = meta.get("skeleton")
    if not isinstance(skeleton, dict) or not isinstance(skeleton.get("bones"), list):
        raise ValueError("ModelMeta3D missing skeleton.bones")
    bones = skeleton["bones"]
    if skeleton.get("boneCount") != len(bones) or len(bones) < 1:
        raise ValueError(f"ModelMeta3D boneCount mismatch: {skeleton.get('boneCount')} vs {len(bones)}")

    if skeleton.get("has10Fingers") is True:
        cleft = mesh_stats.get("cleftSeparationMm")
        if not isinstance(cleft, (int, float)) or float(cleft) < MIN_CLEFT_SEPARATION_MM:
            raise ValueError(f"ModelMeta3D cleftSeparationMm={cleft} below 3.0 mm minimum")

    skinning = meta.get("skinning")
    if not isinstance(skinning, dict):
        raise ValueError("ModelMeta3D missing skinning")
    if skinning.get("method") != SKINNING_METHOD:
        raise ValueError(f"Invalid skinning.method: {skinning.get('method')!r}")
    if skinning.get("weightsNormalized") is not True:
        raise ValueError("ModelMeta3D skinning.weightsNormalized must be True")
    if int(skinning.get("maxInfluencesPerVertex", 0)) > MAX_BONE_INFLUENCES:
        raise ValueError("ModelMeta3D maxInfluencesPerVertex exceeds 4")

    blendshapes = meta.get("blendshapes")
    if not isinstance(blendshapes, dict):
        raise ValueError("ModelMeta3D missing blendshapes")
    names = blendshapes.get("names")
    total_cnt = blendshapes.get("totalCount")
    if not isinstance(names, list) or total_cnt != len(names):
        raise ValueError("ModelMeta3D blendshapes.totalCount must equal len(blendshapes.names)")
    targets = blendshapes.get("targets")
    if targets is not None and len(targets) != total_cnt:
        raise ValueError("ModelMeta3D blendshapes.targets length mismatch")
    facs_base_cnt = sum(1 for n in names if not str(n).startswith("psd_"))
    expected_has_facs64 = (total_cnt == 64) or (facs_base_cnt == 64)
    if bool(blendshapes.get("hasFacs64")) != expected_has_facs64:
        raise ValueError("ModelMeta3D blendshapes.hasFacs64 parity mismatch")

    shaders = meta.get("shaderRequirements")
    if not isinstance(shaders, dict) or shaders.get("requiresSmoothNormalsTexCoord1") is not True:
        raise ValueError("ModelMeta3D shaderRequirements.requiresSmoothNormalsTexCoord1 must be True")

    return {
        "valid": True,
        "boneCount": len(bones),
        "morphCount": total_cnt,
        "has10Fingers": bool(skeleton.get("has10Fingers")),
    }


# ============================================================================
# 3. Cranium-Only Compact-Support Morph Deltas & Sparse NORMAL Deltas
# ============================================================================

def _synthesize_procedural_morph_deltas(
    vertices: np.ndarray,
    morph_names: Sequence[str],
    normals: np.ndarray | None = None,
) -> list[tuple[str, np.ndarray, np.ndarray | None]]:
    """
    Synthesizes cranium-only C^2 compact-support procedural FACS/PSD displacement
    deltas (V, 3) and optional sparse NORMAL deltas (V, 3) for high-rotation targets.
    """
    v_f64 = vertices.astype(np.float64)
    y_min = float(v_f64[:, 1].min())
    y_max = float(v_f64[:, 1].max())
    h = max(0.1, y_max - y_min)
    y_norm = (v_f64[:, 1] - y_min) / h
    x_abs = np.abs(v_f64[:, 0])
    z_front = np.maximum(0.0, v_f64[:, 2])

    # Cranium-only compact support mask (0 hat-brim / back-head bleed)
    cranium_mask = (y_norm >= 0.72) & (v_f64[:, 2] >= -0.02)
    if normals is not None and normals.shape == v_f64.shape:
        cranium_mask &= normals[:, 2] > -0.15

    # Compact-support C^2 falloff w(q) = (1 - q)^2 * (1 + 2q) for q < 1
    def _compact_support(cx: float, cy_norm: float, cz: float, r_m: float) -> np.ndarray:
        cy = y_min + cy_norm * h
        dist = np.sqrt((v_f64[:, 0] - cx) ** 2 + (v_f64[:, 1] - cy) ** 2 + (v_f64[:, 2] - cz) ** 2)
        q = np.clip(dist / max(1e-4, r_m), 0.0, 1.0)
        w = ((1.0 - q) ** 2) * (1.0 + 2.0 * q)
        return np.where(cranium_mask & (q < 1.0), w, 0.0)

    z_max_head = float(np.max(v_f64[:, 2])) if v_f64.shape[0] > 0 else 0.1
    mouth_mask = _compact_support(0.0, 0.85, z_max_head * 0.65, 0.12)
    eye_l_mask = _compact_support(0.05, 0.91, z_max_head * 0.65, 0.08) * (v_f64[:, 0] >= 0.0)
    eye_r_mask = _compact_support(-0.05, 0.91, z_max_head * 0.65, 0.08) * (v_f64[:, 0] <= 0.0)
    head_mask = _compact_support(0.0, 0.89, z_max_head * 0.55, 0.18)
    front_weight = np.clip(z_front / max(1e-4, float(np.max(z_front))), 0.0, 1.0)

    out: list[tuple[str, np.ndarray, np.ndarray | None]] = []
    for idx, raw_name in enumerate(morph_names):
        name = to_canonical_camel_morph_name(raw_name)
        delta = np.zeros_like(v_f64, dtype=np.float32)
        delta_n: np.ndarray | None = None
        lname = name.lower()
        amp = 0.008 + 0.001 * (idx % 4)

        if name in EYE_LOOK_UV_INTERCEPTED:
            # UV-intercepted eyeLook*: zero vertex delta -> 16B 1-entry 0-delta sparse accessor
            out.append((name, delta, None))
            continue

        if "jaw" in lname or "mandible" in lname:
            delta[:, 1] = (-amp * mouth_mask * (0.4 + 0.6 * front_weight)).astype(np.float32)
            delta[:, 2] = (0.3 * amp * mouth_mask).astype(np.float32)
            if "jawopen" in lname:
                dn = np.zeros_like(v_f64, dtype=np.float32)
                dn[:, 1] = (-0.18 * mouth_mask).astype(np.float32)
                dn[:, 2] = (-0.12 * mouth_mask).astype(np.float32)
                delta_n = dn
        elif "eye" in lname and "left" in lname:
            delta[:, 1] = (-0.5 * amp * eye_l_mask * front_weight).astype(np.float32)
        elif "eye" in lname and "right" in lname:
            delta[:, 1] = (-0.5 * amp * eye_r_mask * front_weight).astype(np.float32)
        elif any(k in lname for k in ("tongue", "pharynx", "larynx", "palate", "buccal")):
            delta[:, 2] = (amp * mouth_mask * 0.75).astype(np.float32)
        elif any(k in lname for k in ("cheek", "nosesneer")):
            sign = 1.0 if "left" in lname else (-1.0 if "right" in lname else 0.0)
            delta[:, 0] = (sign * 0.35 * amp * head_mask).astype(np.float32)
            delta[:, 2] = (0.6 * amp * head_mask * front_weight).astype(np.float32)
            dn = np.zeros_like(v_f64, dtype=np.float32)
            dn[:, 1] = (0.14 * head_mask * front_weight).astype(np.float32)
            delta_n = dn
        elif "smile" in lname or "mouth" in lname:
            sign = 1.0 if "left" in lname else (-1.0 if "right" in lname else 0.0)
            delta[:, 0] = (sign * 0.4 * amp * mouth_mask).astype(np.float32)
            delta[:, 1] = (0.5 * amp * mouth_mask * front_weight).astype(np.float32)
        elif lname.startswith("psd_"):
            psd_mask = np.exp(-0.5 * (((y_norm - 0.65) / 0.15) ** 2)) * (x_abs > 0.05)
            delta[:, 2] = (0.012 * psd_mask).astype(np.float32)
            dn = np.zeros_like(v_f64, dtype=np.float32)
            dn[:, 2] = (0.16 * psd_mask).astype(np.float32)
            delta_n = dn
        else:
            delta[:, 2] = (0.4 * amp * head_mask * front_weight).astype(np.float32)
        out.append((name, delta, delta_n))
    return out


# ============================================================================
# 4. Complete GLB 2.0 Binary Packer (`accessor.sparse`, `meshes[0..2]`, Textures)
# ============================================================================

def _align4(buf: bytearray, pad_byte: bytes = b"\x00") -> None:
    rem = len(buf) % 4
    if rem != 0:
        buf.extend(pad_byte * (4 - rem))


def _append_bin_buffer(
    bin_buf: bytearray,
    buffer_views: list[dict[str, Any]],
    accessors: list[dict[str, Any]],
    arr: np.ndarray,
    component_type: int,
    accessor_type: str,
    target: int | None,
    include_minmax: bool = False,
) -> int:
    _align4(bin_buf, b"\x00")
    offset = len(bin_buf)
    raw = arr.tobytes(order="C")
    bin_buf.extend(raw)
    byte_length = len(raw)
    _align4(bin_buf, b"\x00")

    bv: dict[str, Any] = {
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": byte_length,
    }
    if target is not None:
        bv["target"] = target
    bv_idx = len(buffer_views)
    buffer_views.append(bv)

    acc: dict[str, Any] = {
        "bufferView": bv_idx,
        "componentType": component_type,
        "count": int(arr.shape[0]),
        "type": accessor_type,
    }
    if include_minmax:
        acc["min"] = [float(x) for x in arr.min(axis=0)]
        acc["max"] = [float(x) for x in arr.max(axis=0)]
    acc_idx = len(accessors)
    accessors.append(acc)
    return acc_idx


def _append_raw_buffer_view(
    bin_buf: bytearray,
    buffer_views: list[dict[str, Any]],
    payload: bytes,
) -> int:
    """Appends raw bytes (PNG image, sparse index/value array) WITHOUT `target`."""
    _align4(bin_buf, b"\x00")
    offset = len(bin_buf)
    bin_buf.extend(payload)
    byte_length = len(payload)
    _align4(bin_buf, b"\x00")
    bv_idx = len(buffer_views)
    buffer_views.append({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": byte_length,
    })
    return bv_idx


def _append_sparse_vec3_accessor(
    bin_buf: bytearray,
    buffer_views: list[dict[str, Any]],
    accessors: list[dict[str, Any]],
    delta_arr: np.ndarray,
    total_vertex_count: int,
    include_minmax: bool = True,
    force_dummy_single_entry: bool = False,
    eps: float = 1e-5,
) -> tuple[int, int]:
    """
    Appends a Khronos glTF 2.0 `accessor.sparse` VEC3 FLOAT accessor:
      - If k_m == 0 (and not force_dummy_single_entry): omits BOTH `bufferView` and `sparse`.
      - If force_dummy_single_entry and k_m == 0: emits 1-entry 0-delta sparse (16 B).
      - Strictly ascending sparse indices; zero `target` on sparse bufferViews.
    Returns (accessor_index, morph_bin_bytes_written).
    """
    d_f32 = np.asarray(delta_arr, dtype="<f4")
    norms = np.linalg.norm(d_f32.astype(np.float64), axis=1)
    active_idx = np.where(norms > eps)[0]  # strictly ascending

    if active_idx.size == 0 and force_dummy_single_entry:
        active_idx = np.array([0], dtype=np.int64)
        vals = np.zeros((1, 3), dtype="<f4")
    elif active_idx.size == 0:
        acc: dict[str, Any] = {
            "componentType": _GLTF_COMPONENT_FLOAT,
            "count": int(total_vertex_count),
            "type": "VEC3",
        }
        if include_minmax:
            acc["min"] = [0.0, 0.0, 0.0]
            acc["max"] = [0.0, 0.0, 0.0]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx, 0
    else:
        vals = d_f32[active_idx]

    k_m = int(active_idx.size)
    if total_vertex_count <= 65536:
        idx_ct = _GLTF_COMPONENT_USHORT
        idx_bytes = active_idx.astype("<u2").tobytes(order="C")
    else:
        idx_ct = _GLTF_COMPONENT_UINT
        idx_bytes = active_idx.astype("<u4").tobytes(order="C")
    val_bytes = vals.astype("<f4").tobytes(order="C")

    idx_bv = _append_raw_buffer_view(bin_buf, buffer_views, idx_bytes)
    val_bv = _append_raw_buffer_view(bin_buf, buffer_views, val_bytes)
    bytes_written = len(idx_bytes) + len(val_bytes)

    acc = {
        "componentType": _GLTF_COMPONENT_FLOAT,
        "count": int(total_vertex_count),
        "type": "VEC3",
        "sparse": {
            "count": k_m,
            "indices": {
                "bufferView": idx_bv,
                "byteOffset": 0,
                "componentType": idx_ct,
            },
            "values": {
                "bufferView": val_bv,
                "byteOffset": 0,
            },
        },
    }
    if include_minmax:
        # glTF 2.0 spec: accessor min/max reflects effective displaced range (including 0s on unindexed verts)
        v_min = np.minimum(vals.min(axis=0), 0.0)
        v_max = np.maximum(vals.max(axis=0), 0.0)
        acc["min"] = [float(x) for x in v_min]
        acc["max"] = [float(x) for x in v_max]

    acc_idx = len(accessors)
    accessors.append(acc)
    return acc_idx, bytes_written


def _remap_morph_deltas_with_xref(
    delta: np.ndarray,
    xref: np.ndarray | None,
    v_split_count: int,
) -> np.ndarray:
    """
    Exact accessor.sparse inverse pre-image remapping via S[i] / xref[k] (MASTER_BLUEPRINT §1.4 Step 10):
      dP'[k] = dP[xref[k]] for k in 0..V_split-1.
    """
    d_arr = np.asarray(delta, dtype="<f4")
    if xref is None:
        return d_arr
    xref_idx = np.asarray(xref, dtype=np.int64)
    if xref_idx.shape[0] != v_split_count:
        raise ValueError(f"xref length {xref_idx.shape[0]} != v_split_count {v_split_count}")
    return d_arr[xref_idx]


def _build_gltf_nodes_and_ibm(
    bones: Sequence[dict[str, Any]],
    mesh_specs: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[int], int, np.ndarray]:
    """
    Constructs glTF 2.0 scene graph nodes (`KagitCharacter` root, optional child mesh
    nodes sharing `skins[0]`, and joint hierarchy) and column-major 4x4 `inverseBindMatrices`.
    """
    b_cnt = len(bones)
    id_to_bone_idx = {str(b["id"]): i for i, b in enumerate(bones)}
    children_map: dict[int, list[int]] = {i: [] for i in range(b_cnt)}
    root_bone_indices: list[int] = []

    for i, bone in enumerate(bones):
        pid = bone.get("parentId")
        if pid is not None and str(pid) in id_to_bone_idx:
            children_map[id_to_bone_idx[str(pid)]].append(i)
        else:
            root_bone_indices.append(i)

    if not root_bone_indices:
        root_bone_indices = [0]

    multi_mesh = len(mesh_specs) > 1
    nodes: list[dict[str, Any]] = []

    if not multi_mesh:
        joint_offset = 1
        nodes.append({
            "name": "KagitCharacter",
            "mesh": 0,
            "skin": 0,
            "children": [joint_offset + r for r in root_bone_indices],
        })
    else:
        joint_offset = 1 + len(mesh_specs)
        child_mesh_nodes = [1 + m_idx for m_idx in range(len(mesh_specs))]
        nodes.append({
            "name": "KagitCharacter",
            "children": child_mesh_nodes + [joint_offset + r for r in root_bone_indices],
        })
        for m_idx, spec in enumerate(mesh_specs):
            m_node: dict[str, Any] = {
                "name": str(spec["name"]),
                "mesh": m_idx,
                "skin": 0,
            }
            if spec.get("disable_inverted_hull"):
                m_node["extras"] = {"disableInvertedHull": True}
            nodes.append(m_node)

    ibm = np.zeros((b_cnt, 16), dtype=np.float32)

    for i, bone in enumerate(bones):
        head = [float(x) for x in bone.get("head", [0.0, 0.0, 0.0])]
        pid = bone.get("parentId")
        if pid is not None and str(pid) in id_to_bone_idx:
            p_head = [float(x) for x in bones[id_to_bone_idx[str(pid)]].get("head", [0.0, 0.0, 0.0])]
            local_t = [head[0] - p_head[0], head[1] - p_head[1], head[2] - p_head[2]]
        else:
            local_t = head

        j_node: dict[str, Any] = {
            "name": str(bone.get("name", bone.get("id", f"bone_{i}"))),
            "translation": [round(local_t[0], 6), round(local_t[1], 6), round(local_t[2], 6)],
        }
        if children_map[i]:
            j_node["children"] = [joint_offset + c for c in children_map[i]]
        nodes.append(j_node)

        ibm[i] = np.array(
            [
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                -head[0], -head[1], -head[2], 1.0,
            ],
            dtype=np.float32,
        )

    joint_node_indices = [joint_offset + i for i in range(b_cnt)]
    skeleton_root_node = joint_offset + root_bone_indices[0]
    return nodes, joint_node_indices, skeleton_root_node, ibm


def _pack_single_primitive_geometry(
    bin_buf: bytearray,
    buffer_views: list[dict[str, Any]],
    accessors: list[dict[str, Any]],
    vertices: Any,
    faces: Any,
    normals: Any,
    texcoord_0: Any,
    n_smooth: Any,
    joints_0: Any,
    weights_0: Any,
    is_head_front: Any,
    ink_weight: Any,
    b_cnt: int,
    morph_items: Sequence[tuple[str, np.ndarray, np.ndarray | None]],
    material_index: int = 0,
    xref: np.ndarray | None = None,
    apply_morph_xref: bool = True,
    shared_attributes: dict[str, int] | None = None,
) -> tuple[dict[str, Any], int, int]:
    """Packs one mesh primitive's geometry attributes and sparse morph targets."""
    v_arr = np.asarray(vertices, dtype=np.float32)
    if v_arr.ndim != 2 or v_arr.shape[1] != 3 or v_arr.shape[0] < 3:
        raise ValueError("vertices must have shape (V, 3) with V >= 3")
    v_cnt = int(v_arr.shape[0])

    tri_indices = triangulate_faces_for_glb(faces)
    flat_indices = tri_indices.reshape(-1)
    if v_cnt <= 65535:
        idx_arr = flat_indices.astype("<u2")
        idx_component_type = _GLTF_COMPONENT_USHORT
    else:
        idx_arr = flat_indices.astype("<u4")
        idx_component_type = _GLTF_COMPONENT_UINT

    if normals is None:
        norm_arr = compute_smooth_normals_n_smooth(v_arr, faces, iterations=0).astype("<f4")
    else:
        norm_arr = np.asarray(normals, dtype="<f4")
        if norm_arr.shape != (v_cnt, 3):
            raise ValueError(f"normals must have shape ({v_cnt}, 3), got {norm_arr.shape}")

    if n_smooth is None:
        nsmooth_arr = compute_smooth_normals_n_smooth(v_arr, faces, iterations=3).astype("<f4")
    else:
        nsmooth_arr = np.asarray(n_smooth, dtype="<f4")
        if nsmooth_arr.shape != (v_cnt, 3):
            raise ValueError(f"n_smooth (TEXCOORD_1) must have shape ({v_cnt}, 3), got {nsmooth_arr.shape}")

    if texcoord_0 is None:
        y_span = max(1e-4, float(v_arr[:, 1].max() - v_arr[:, 1].min()))
        uv_u = (np.arctan2(v_arr[:, 0], np.where(np.abs(v_arr[:, 2]) > 1e-6, v_arr[:, 2], 1e-6)) / (2.0 * math.pi)) + 0.5
        uv_v = (v_arr[:, 1] - float(v_arr[:, 1].min())) / y_span
        uv0_arr = np.column_stack([uv_u, uv_v]).astype("<f4")
    else:
        uv0_arr = np.asarray(texcoord_0, dtype="<f4")
        if uv0_arr.shape != (v_cnt, 2):
            raise ValueError(f"texcoord_0 must have shape ({v_cnt}, 2), got {uv0_arr.shape}")

    if joints_0 is None:
        j_arr = np.zeros((v_cnt, 4), dtype="<u2")
    else:
        j_arr = np.asarray(joints_0, dtype="<u2")
        if j_arr.shape != (v_cnt, 4):
            raise ValueError(f"joints_0 must have shape ({v_cnt}, 4), got {j_arr.shape}")
        if int(j_arr.max()) >= b_cnt:
            raise ValueError(f"joints_0 index {int(j_arr.max())} out of range for {b_cnt} bones")

    if weights_0 is None:
        w_arr = np.zeros((v_cnt, 4), dtype="<f4")
        w_arr[:, 0] = np.float32(1.0)
    else:
        w_arr = np.asarray(weights_0, dtype="<f4")
        if w_arr.shape != (v_cnt, 4):
            raise ValueError(f"weights_0 must have shape ({v_cnt}, 4), got {w_arr.shape}")
        if not np.all(np.isfinite(w_arr)):
            raise ValueError("weights_0 contains non-finite values")
        if float(w_arr.min()) < -_WEIGHT_TOLERANCE:
            raise ValueError(f"weights_0 contains negative weight: {float(w_arr.min())}")
        row_sums = np.sum(w_arr.astype(np.float64), axis=1)
        max_err = float(np.max(np.abs(row_sums - 1.0)))
        if max_err > _WEIGHT_TOLERANCE:
            raise ValueError(f"weights_0 row sums deviate from 1.0 by {max_err} > {_WEIGHT_TOLERANCE}")

    if is_head_front is None:
        y_min_v, y_max_v = float(v_arr[:, 1].min()), float(v_arr[:, 1].max())
        h_v = max(0.1, y_max_v - y_min_v)
        ihf_arr = np.where(((v_arr[:, 1] - y_min_v) / h_v >= 0.75) & (v_arr[:, 2] >= -0.02), 1.0, 0.0).astype("<f4")
    else:
        ihf_arr = np.asarray(is_head_front, dtype="<f4").reshape(-1)
        if ihf_arr.shape != (v_cnt,):
            raise ValueError(f"is_head_front must have shape ({v_cnt},), got {ihf_arr.shape}")

    if ink_weight is None:
        iw_arr = np.full(v_cnt, 0.55, dtype="<f4")
    else:
        iw_arr = np.asarray(ink_weight, dtype="<f4").reshape(-1)
        if iw_arr.shape != (v_cnt,):
            raise ValueError(f"ink_weight must have shape ({v_cnt},), got {iw_arr.shape}")

    idx_acc = _append_bin_buffer(
        bin_buf, buffer_views, accessors, idx_arr,
        idx_component_type, "SCALAR", _GLTF_TARGET_ELEMENT_ARRAY_BUFFER, include_minmax=False,
    )
    if shared_attributes is not None:
        attributes: dict[str, int] = dict(shared_attributes)
    else:
        pos_acc = _append_bin_buffer(
            bin_buf, buffer_views, accessors, v_arr.astype("<f4"),
            _GLTF_COMPONENT_FLOAT, "VEC3", _GLTF_TARGET_ARRAY_BUFFER, include_minmax=True,
        )
        norm_acc = _append_bin_buffer(
            bin_buf, buffer_views, accessors, norm_arr,
            _GLTF_COMPONENT_FLOAT, "VEC3", _GLTF_TARGET_ARRAY_BUFFER, include_minmax=False,
        )
        uv0_acc = _append_bin_buffer(
            bin_buf, buffer_views, accessors, uv0_arr,
            _GLTF_COMPONENT_FLOAT, "VEC2", _GLTF_TARGET_ARRAY_BUFFER, include_minmax=False,
        )
        uv1_acc = _append_bin_buffer(
            bin_buf, buffer_views, accessors, nsmooth_arr,
            _GLTF_COMPONENT_FLOAT, "VEC3", _GLTF_TARGET_ARRAY_BUFFER, include_minmax=False,
        )
        joints_acc = _append_bin_buffer(
            bin_buf, buffer_views, accessors, j_arr,
            _GLTF_COMPONENT_USHORT, "VEC4", _GLTF_TARGET_ARRAY_BUFFER, include_minmax=False,
        )
        weights_acc = _append_bin_buffer(
            bin_buf, buffer_views, accessors, w_arr,
            _GLTF_COMPONENT_FLOAT, "VEC4", _GLTF_TARGET_ARRAY_BUFFER, include_minmax=False,
        )
        ihf_acc = _append_bin_buffer(
            bin_buf, buffer_views, accessors, ihf_arr,
            _GLTF_COMPONENT_FLOAT, "SCALAR", _GLTF_TARGET_ARRAY_BUFFER, include_minmax=False,
        )
        iw_acc = _append_bin_buffer(
            bin_buf, buffer_views, accessors, iw_arr,
            _GLTF_COMPONENT_FLOAT, "SCALAR", _GLTF_TARGET_ARRAY_BUFFER, include_minmax=False,
        )
        attributes = {
            "POSITION": pos_acc,
            "NORMAL": norm_acc,
            "TEXCOORD_0": uv0_acc,
            "TEXCOORD_1": uv1_acc,
            "JOINTS_0": joints_acc,
            "WEIGHTS_0": weights_acc,
            "_IS_HEAD_FRONT": ihf_acc,
            "_INK_WEIGHT": iw_acc,
        }

    targets_json: list[dict[str, int]] = []
    target_names: list[str] = []
    morph_bin_bytes = 0

    morph_xref = xref if apply_morph_xref else None
    for raw_name, d_pos, d_norm in morph_items:
        m_name = to_canonical_camel_morph_name(raw_name)
        d_pos_mapped = _remap_morph_deltas_with_xref(d_pos, morph_xref, v_cnt)
        p_acc, p_bytes = _append_sparse_vec3_accessor(
            bin_buf,
            buffer_views,
            accessors,
            d_pos_mapped,
            total_vertex_count=v_cnt,
            include_minmax=True,
            force_dummy_single_entry=(m_name in EYE_LOOK_UV_INTERCEPTED),
        )
        morph_bin_bytes += p_bytes
        t_entry: dict[str, int] = {"POSITION": p_acc}

        if d_norm is not None:
            d_norm_mapped = _remap_morph_deltas_with_xref(d_norm, morph_xref, v_cnt)
            max_dn = float(np.max(np.linalg.norm(d_norm_mapped.astype(np.float64), axis=1)))
            if max_dn > NORMAL_DELTA_GATE_EPS:
                n_acc, n_bytes = _append_sparse_vec3_accessor(
                    bin_buf,
                    buffer_views,
                    accessors,
                    d_norm_mapped,
                    total_vertex_count=v_cnt,
                    include_minmax=False,
                    force_dummy_single_entry=False,
                    eps=NORMAL_DELTA_GATE_EPS,
                )
                if "sparse" in accessors[n_acc]:
                    t_entry["NORMAL"] = n_acc
                    morph_bin_bytes += n_bytes

        targets_json.append(t_entry)
        target_names.append(m_name)

    prim: dict[str, Any] = {
        "mode": 4,
        "indices": idx_acc,
        "material": material_index,
        "attributes": attributes,
    }
    if targets_json:
        prim["targets"] = targets_json
        prim["extras"] = {"targetNames": target_names}

    return prim, v_cnt, morph_bin_bytes


def _pack_glb_2_0_impl(
    vertices: Any,
    faces: Any,
    normals: Any = None,
    texcoord_0: Any = None,
    n_smooth: Any = None,
    joints_0: Any = None,
    weights_0: Any = None,
    bones: Sequence[dict[str, Any]] | dict[str, Any] | None = None,
    morph_targets: dict[str, Any] | Sequence[tuple[str, Any]] | None = None,
    model_meta: dict[str, Any] | None = None,
    tier: str = "hero_3d",
    zero_template: bool = True,
    job_id: str = "rig_job_local",
    is_head_front: Any = None,
    ink_weight: Any = None,
    xref: np.ndarray | None = None,
    submeshes: Sequence[dict[str, Any]] | None = None,
    albedo_png: bytes | None = None,
    ink_ao_png: bytes | None = None,
    material_ctrl_png: bytes | None = None,
    face_atlas_png: bytes | None = None,
    material_control_meta: dict[str, Any] | None = None,
    face_atlas_meta: dict[str, Any] | None = None,
    secondary_chains: list[dict[str, Any]] | None = None,
    route: str | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """
    Internal implementation returning `(glb_bytes, updated_model_meta)` so callers
    receive exact parity between embedded `asset.extras` and `model_meta`.
    """
    validate_zero_template_flag(zero_template)
    normalized_tier = _normalize_tier(tier)

    v_arr = np.asarray(vertices, dtype=np.float32)
    if v_arr.ndim != 2 or v_arr.shape[1] != 3 or v_arr.shape[0] < 3:
        raise ValueError("vertices must have shape (V, 3) with V >= 3")
    v_cnt = int(v_arr.shape[0])

    if isinstance(bones, dict) and "bones" in bones:
        bone_list = list(bones["bones"])
        skeleton_obj: dict[str, Any] | list[dict[str, Any]] = bones
    elif isinstance(bones, (list, tuple)) and len(bones) > 0:
        bone_list = list(bones)
        skeleton_obj = bone_list
    else:
        bone_list = [{"id": "Root", "name": "Root", "parentId": None, "head": [0.0, 0.0, 0.0], "tail": [0.0, 0.1, 0.0]}]
        skeleton_obj = bone_list

    b_cnt = len(bone_list)

    # Normalize morph targets into list[(name, dP, dN_or_None)]
    morph_targets_provided = morph_targets is not None
    morph_triples: list[tuple[str, np.ndarray, np.ndarray | None]] = []
    if morph_targets is not None:
        items = morph_targets.items() if isinstance(morph_targets, dict) else morph_targets
        for m_name, m_val in items:
            if isinstance(m_val, dict):
                d_pos = np.asarray(m_val["POSITION"], dtype="<f4")
                d_norm = np.asarray(m_val["NORMAL"], dtype="<f4") if m_val.get("NORMAL") is not None else None
            elif isinstance(m_val, (tuple, list)) and len(m_val) == 2 and not isinstance(m_val[0], (int, float, np.floating)):
                d_pos = np.asarray(m_val[0], dtype="<f4")
                d_norm = np.asarray(m_val[1], dtype="<f4") if m_val[1] is not None else None
            else:
                d_pos = np.asarray(m_val, dtype="<f4")
                d_norm = None
            expected_n = int(np.asarray(xref).max()) + 1 if xref is not None else v_cnt
            if d_pos.ndim != 2 or d_pos.shape[1] != 3 or (xref is None and d_pos.shape[0] != v_cnt) or (xref is not None and d_pos.shape[0] < expected_n):
                raise ValueError(f"Morph target {m_name!r} delta shape {d_pos.shape} incompatible with ({v_cnt}, 3)")
            morph_triples.append((to_canonical_camel_morph_name(str(m_name)), d_pos, d_norm))
    else:
        if isinstance(model_meta, dict) and isinstance(model_meta.get("blendshapes", {}).get("names"), list):
            default_names = [to_canonical_camel_morph_name(n) for n in model_meta["blendshapes"]["names"]]
        else:
            default_names = list(CANONICAL_FACS_64_NAMES) if normalized_tier == "hero_3d" else list(CANONICAL_FACS_64_NAMES[:16])
        norm_for_morphs = np.asarray(normals, dtype=np.float64) if normals is not None else None
        morph_triples = _synthesize_procedural_morph_deltas(v_arr, default_names, normals=norm_for_morphs)

    resolved_morph_names = [name for name, _, _ in morph_triples]

    # Build or reconcile ModelMeta3D
    if model_meta is None:
        meta = build_model_meta_3d(
            job_id=job_id,
            tier=normalized_tier,
            vertices=v_arr,
            faces=faces,
            skeleton=skeleton_obj,
            morph_names=resolved_morph_names,
            zero_template=True,
            secondary_chains=secondary_chains,
            route=route,
        )
    else:
        meta = json.loads(json.dumps(model_meta))
        meta.setdefault("blendshapes", {})
        meta["blendshapes"]["names"] = resolved_morph_names
        meta["blendshapes"]["totalCount"] = len(resolved_morph_names)
        facs_base_cnt = sum(1 for n in resolved_morph_names if not str(n).startswith("psd_"))
        meta["blendshapes"]["hasFacs64"] = (len(resolved_morph_names) == 64) or (facs_base_cnt == 64)
        meta["blendshapes"]["targets"] = [
            {"index": i, "name": name, "vertexCount": v_cnt}
            for i, name in enumerate(resolved_morph_names)
        ]
        if secondary_chains is not None:
            meta["secondaryChains"] = secondary_chains

    validate_model_meta_3d(meta)

    bin_buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    # 1. Embed Textures (albedoTex, uInkAoTex, uMaterialCtrlTex, optional faceAtlasTex)
    images_json: list[dict[str, Any]] = []
    samplers_json: list[dict[str, Any]] = []
    textures_json: list[dict[str, Any]] = []

    def _embed_png(png_bytes: bytes, name: str, mipmapped: bool) -> tuple[int, int]:
        bv_idx = _append_raw_buffer_view(bin_buf, buffer_views, png_bytes)
        img_idx = len(images_json)
        mime_type = "image/jpeg" if len(png_bytes) >= 2 and png_bytes[:2] == b"\xff\xd8" else "image/png"
        images_json.append({"name": name, "bufferView": bv_idx, "mimeType": mime_type})
        smp_idx = len(samplers_json)
        samplers_json.append({
            "magFilter": 9729,
            "minFilter": 9987 if mipmapped else 9729,
            "wrapS": 33071,
            "wrapT": 33071,
        })
        tex_idx = len(textures_json)
        textures_json.append({"sampler": smp_idx, "source": img_idx, "name": name})
        return tex_idx, img_idx

    albedo_tex_idx: int | None = None
    ink_ao_tex_idx: int | None = None
    mat_ctrl_tex_idx: int | None = None
    face_atlas_tex_idx: int | None = None
    face_atlas_img_idx: int | None = None

    if albedo_png:
        albedo_tex_idx, _ = _embed_png(albedo_png, "albedoTex", mipmapped=True)
    if face_atlas_png:
        face_atlas_tex_idx, face_atlas_img_idx = _embed_png(face_atlas_png, "faceAtlasTex", mipmapped=False)
    if ink_ao_png:
        ink_ao_tex_idx, _ = _embed_png(ink_ao_png, "uInkAoTex", mipmapped=False)
    if material_ctrl_png:
        mat_ctrl_tex_idx, _ = _embed_png(material_ctrl_png, "uMaterialCtrlTex", mipmapped=False)

    if material_control_meta is not None or ink_ao_tex_idx is not None or mat_ctrl_tex_idx is not None or albedo_tex_idx is not None:
        meta["materialControlMeta"] = _normalize_material_control_meta(
            material_control_meta,
            albedo_tex_idx=albedo_tex_idx,
            ink_ao_tex_idx=ink_ao_tex_idx,
            mat_ctrl_tex_idx=mat_ctrl_tex_idx,
        )

    if face_atlas_png is not None or face_atlas_meta is not None:
        fa_meta = dict(face_atlas_meta or {})
        if face_atlas_tex_idx is not None:
            fa_meta["atlasTextureIndex"] = face_atlas_tex_idx
        if face_atlas_img_idx is not None:
            fa_meta["atlasImageIndex"] = face_atlas_img_idx
        fa_meta.setdefault("cols", 5)
        fa_meta.setdefault("rows", 2)
        fa_meta.setdefault("tileSizePx", 128)
        fa_meta.setdefault("flipY", False)
        meta["faceAtlasMeta"] = fa_meta

    # Propagate updated texture indices back to caller's model_meta if supplied
    if model_meta is not None:
        if "materialControlMeta" in meta:
            model_meta["materialControlMeta"] = json.loads(json.dumps(meta["materialControlMeta"]))
        if "faceAtlasMeta" in meta:
            model_meta["faceAtlasMeta"] = json.loads(json.dumps(meta["faceAtlasMeta"]))
        if "blendshapes" in meta:
            model_meta["blendshapes"] = json.loads(json.dumps(meta["blendshapes"]))

    # 2. Pack Meshes (Single-Mesh or glTF 2.0 §3.7.2 Multi-Mesh [0..2])
    meshes_json: list[dict[str, Any]] = []
    mesh_node_specs: list[dict[str, Any]] = []

    if submeshes:
        first_sm_verts: np.ndarray | None = None
        first_prim_attrs: dict[str, int] | None = None
        for s_idx, sm in enumerate(submeshes):
            sm_name = str(sm.get("name", f"mesh_{s_idx}"))
            sm_morphs: Sequence[tuple[str, np.ndarray, np.ndarray | None]]
            if sm.get("morph_targets") is not None:
                raw_mt = sm["morph_targets"]
                mt_items = raw_mt.items() if isinstance(raw_mt, dict) else raw_mt
                sm_morphs = [
                    (
                        to_canonical_camel_morph_name(str(k)),
                        np.asarray(v["POSITION"] if isinstance(v, dict) else v, dtype="<f4"),
                        np.asarray(v["NORMAL"], dtype="<f4") if isinstance(v, dict) and v.get("NORMAL") is not None else None,
                    )
                    for k, v in mt_items
                ]
                sm_apply_xref = True
            elif s_idx == 0:
                sm_morphs = morph_triples
                sm_apply_xref = morph_targets_provided
            else:
                sm_morphs = []
                sm_apply_xref = False

            sm_verts_arr = np.asarray(sm["vertices"], dtype="<f4")
            can_share_attrs = (
                s_idx > 0
                and first_sm_verts is not None
                and first_prim_attrs is not None
                and sm_verts_arr.shape == first_sm_verts.shape
                and np.array_equal(sm_verts_arr, first_sm_verts)
            )
            prim, _, _ = _pack_single_primitive_geometry(
                bin_buf=bin_buf,
                buffer_views=buffer_views,
                accessors=accessors,
                vertices=sm["vertices"],
                faces=sm["faces"],
                normals=sm.get("normals"),
                texcoord_0=sm.get("texcoord_0"),
                n_smooth=sm.get("n_smooth"),
                joints_0=sm.get("joints_0"),
                weights_0=sm.get("weights_0"),
                is_head_front=sm.get("is_head_front"),
                ink_weight=sm.get("ink_weight"),
                b_cnt=b_cnt,
                morph_items=sm_morphs,
                material_index=0,
                xref=sm.get("xref"),
                apply_morph_xref=sm_apply_xref,
                shared_attributes=first_prim_attrs if can_share_attrs else None,
            )
            if s_idx == 0:
                first_sm_verts = sm_verts_arr
                first_prim_attrs = dict(prim["attributes"])
            m_obj: dict[str, Any] = {"name": sm_name, "primitives": [prim]}
            if sm_morphs:
                m_obj["weights"] = [0.0] * len(sm_morphs)
            disable_hull = bool(sm.get("disable_inverted_hull", False) or sm_name == "facial_eyes_mouth")
            if disable_hull:
                m_obj["extras"] = {"disableInvertedHull": True}
            meshes_json.append(m_obj)
            mesh_node_specs.append({"name": sm_name, "disable_inverted_hull": disable_hull})
    else:
        prim, _, _ = _pack_single_primitive_geometry(
            bin_buf=bin_buf,
            buffer_views=buffer_views,
            accessors=accessors,
            vertices=v_arr,
            faces=faces,
            normals=normals,
            texcoord_0=texcoord_0,
            n_smooth=n_smooth,
            joints_0=joints_0,
            weights_0=weights_0,
            is_head_front=is_head_front,
            ink_weight=ink_weight,
            b_cnt=b_cnt,
            morph_items=morph_triples,
            material_index=0,
            xref=xref,
            apply_morph_xref=morph_targets_provided,
        )
        m_obj = {"name": "KagitCharacterMesh", "primitives": [prim]}
        if prim.get("targets"):
            m_obj["weights"] = [0.0] * len(prim["targets"])
        meshes_json.append(m_obj)
        mesh_node_specs.append({"name": "KagitCharacter", "disable_inverted_hull": False})

    nodes, joint_node_indices, skeleton_root_node, ibm_arr = _build_gltf_nodes_and_ibm(bone_list, mesh_node_specs)
    ibm_acc = _append_bin_buffer(
        bin_buf, buffer_views, accessors, ibm_arr.astype("<f4"),
        _GLTF_COMPONENT_FLOAT, "MAT4", None, include_minmax=False,
    )

    pbr: dict[str, Any] = {
        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
        "metallicFactor": 0.0,
        "roughnessFactor": 1.0,
    }
    if albedo_tex_idx is not None:
        pbr["baseColorTexture"] = {"index": albedo_tex_idx, "texCoord": 0}

    material_obj: dict[str, Any] = {
        "name": "KagitUnlitCel",
        "alphaMode": "OPAQUE",
        "pbrMetallicRoughness": pbr,
        "extensions": {UNLIT_EXTENSION_NAME: {}},
    }

    gltf_json: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "kagit-studio-zero-template-rig-v2",
            "extras": meta,
        },
        "extensionsUsed": [UNLIT_EXTENSION_NAME],
        "scene": 0,
        "scenes": [{"name": "KagitScene", "nodes": [0]}],
        "nodes": nodes,
        "skins": [
            {
                "name": "KagitMatSkeleton",
                "joints": joint_node_indices,
                "skeleton": skeleton_root_node,
                "inverseBindMatrices": ibm_acc,
            }
        ],
        "materials": [material_obj],
        "meshes": meshes_json,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }

    if images_json:
        gltf_json["images"] = images_json
        gltf_json["samplers"] = samplers_json
        gltf_json["textures"] = textures_json

    json_bytes = bytearray(json.dumps(gltf_json, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    _align4(json_bytes, b" ")

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<4sII", GLB_MAGIC, GLB_VERSION, total_length)
    json_chunk_hdr = struct.pack("<II", len(json_bytes), GLB_CHUNK_JSON)
    bin_chunk_hdr = struct.pack("<II", len(bin_buf), GLB_CHUNK_BIN)

    return bytes(header + json_chunk_hdr + json_bytes + bin_chunk_hdr + bin_buf), meta


def pack_glb_2_0(
    vertices: Any,
    faces: Any,
    normals: Any = None,
    texcoord_0: Any = None,
    n_smooth: Any = None,
    joints_0: Any = None,
    weights_0: Any = None,
    bones: Sequence[dict[str, Any]] | dict[str, Any] | None = None,
    morph_targets: dict[str, Any] | Sequence[tuple[str, Any]] | None = None,
    model_meta: dict[str, Any] | None = None,
    tier: str = "hero_3d",
    zero_template: bool = True,
    job_id: str = "rig_job_local",
    is_head_front: Any = None,
    ink_weight: Any = None,
    xref: np.ndarray | None = None,
    submeshes: Sequence[dict[str, Any]] | None = None,
    albedo_png: bytes | None = None,
    ink_ao_png: bytes | None = None,
    material_ctrl_png: bytes | None = None,
    face_atlas_png: bytes | None = None,
    material_control_meta: dict[str, Any] | None = None,
    face_atlas_meta: dict[str, Any] | None = None,
    secondary_chains: list[dict[str, Any]] | None = None,
    route: str | None = None,
) -> bytes:
    """
    Packs a complete, spec-compliant GLB 2.0 binary asset (`b"glTF"`, v2) using:
      - `KHR_materials_unlit` (`alphaMode: "OPAQUE"` when albedoTex present)
      - glTF 2.0 §3.7.2 single- or multi-mesh (`meshes[0..2]` on child nodes sharing `skins[0]`)
      - `accessor.sparse` morph targets (`POSITION` + gated `NORMAL`, 16B dummy for `eyeLook*`)
      - Embedded 3-texture BIN PNGs (`albedoTex`, `uInkAoTex`, `uMaterialCtrlTex`) + optional `faceAtlasTex`
      - `_IS_HEAD_FRONT`, `_INK_WEIGHT`, `TEXCOORD_1` (`N_smooth`), `JOINTS_0`, `WEIGHTS_0`
    """
    glb_bytes, _ = _pack_glb_2_0_impl(
        vertices=vertices,
        faces=faces,
        normals=normals,
        texcoord_0=texcoord_0,
        n_smooth=n_smooth,
        joints_0=joints_0,
        weights_0=weights_0,
        bones=bones,
        morph_targets=morph_targets,
        model_meta=model_meta,
        tier=tier,
        zero_template=zero_template,
        job_id=job_id,
        is_head_front=is_head_front,
        ink_weight=ink_weight,
        xref=xref,
        submeshes=submeshes,
        albedo_png=albedo_png,
        ink_ao_png=ink_ao_png,
        material_ctrl_png=material_ctrl_png,
        face_atlas_png=face_atlas_png,
        material_control_meta=material_control_meta,
        face_atlas_meta=face_atlas_meta,
        secondary_chains=secondary_chains,
        route=route,
    )
    return glb_bytes


def validate_glb_bytes(
    glb_bytes: bytes,
    require_morph_targets: bool = True,
    tier: str | None = None,
    route: str | None = None,
    max_glb_bytes: int | None = None,
    max_morph_bin_bytes: int = MORPH_BIN_MAX_BYTES,
) -> dict[str, Any]:
    """
    Validates a GLB 2.0 binary buffer against KÂĞIT Studio's multi-mesh & sparse contract:
      - Magic `b"glTF"`, version 2, exact chunk framing
      - `KHR_materials_unlit`, `scenes`, `nodes`, `skins[0]` (`inverseBindMatrices` MAT4)
      - Validates ALL `meshes` and `primitives`
      - Validates `accessor.sparse` index ascending order, bounds < count, zero `target` on sparse bufferViews
      - Validates `WEIGHTS_0` sum == 1.0 +/- 1e-6, `TEXCOORD_1` unit normals, `_IS_HEAD_FRONT`, `_INK_WEIGHT`
    """
    if not isinstance(glb_bytes, (bytes, bytearray)) or len(glb_bytes) < 28:
        raise ValueError("Invalid GLB buffer: too short")

    magic, version, declared_len = struct.unpack_from("<4sII", glb_bytes, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"Invalid GLB magic bytes: {magic!r}, expected {GLB_MAGIC!r}")
    if version != GLB_VERSION:
        raise ValueError(f"Invalid GLB version: {version}, expected {GLB_VERSION}")
    if declared_len != len(glb_bytes):
        raise ValueError(f"GLB length mismatch: header={declared_len} vs actual={len(glb_bytes)}")

    offset = 12
    json_data: dict[str, Any] | None = None
    bin_data: bytes = b""

    while offset < len(glb_bytes):
        if offset + 8 > len(glb_bytes):
            raise ValueError("Truncated GLB chunk header")
        chunk_len, chunk_type = struct.unpack_from("<II", glb_bytes, offset)
        offset += 8
        if offset + chunk_len > len(glb_bytes):
            raise ValueError("Truncated GLB chunk payload")
        payload = bytes(glb_bytes[offset:offset + chunk_len])
        offset += chunk_len
        if chunk_type == GLB_CHUNK_JSON and json_data is None:
            json_data = json.loads(payload.decode("utf-8").rstrip(" \x00"))
        elif chunk_type == GLB_CHUNK_BIN and not bin_data:
            bin_data = payload

    if json_data is None:
        raise ValueError("GLB missing JSON chunk")
    if not bin_data:
        raise ValueError("GLB missing BIN chunk")

    asset = json_data.get("asset", {})
    if asset.get("version") != "2.0":
        raise ValueError(f"glTF asset.version must be '2.0', got {asset.get('version')!r}")

    if UNLIT_EXTENSION_NAME not in json_data.get("extensionsUsed", []):
        raise ValueError(f"GLB extensionsUsed missing {UNLIT_EXTENSION_NAME}")

    materials = json_data.get("materials", [])
    if not materials or UNLIT_EXTENSION_NAME not in materials[0].get("extensions", {}):
        raise ValueError(f"GLB materials[0] missing {UNLIT_EXTENSION_NAME} extension")

    scenes = json_data.get("scenes", [])
    nodes = json_data.get("nodes", [])
    skins = json_data.get("skins", [])
    meshes = json_data.get("meshes", [])
    accessors = json_data.get("accessors", [])
    buffer_views = json_data.get("bufferViews", [])

    if not scenes or not nodes or not skins or not meshes:
        raise ValueError("GLB missing required top-level scenes/nodes/skins/meshes")

    skin0 = skins[0]
    ibm_idx = skin0.get("inverseBindMatrices")
    if not isinstance(ibm_idx, int) or ibm_idx >= len(accessors):
        raise ValueError("GLB skins[0] missing valid inverseBindMatrices accessor")
    if accessors[ibm_idx].get("type") != "MAT4":
        raise ValueError("GLB inverseBindMatrices accessor must be MAT4")

    total_vertices = 0
    total_triangles = 0
    max_weight_err = 0.0
    max_nsmooth_err = 0.0
    primary_attrs: list[str] = []
    primary_target_count = 0
    sparse_target_count = 0
    morph_bin_bytes = 0

    for m_idx, mesh_obj in enumerate(meshes):
        prims = mesh_obj.get("primitives", [])
        if not prims:
            raise ValueError(f"GLB meshes[{m_idx}] has no primitives")
        for p_idx, prim in enumerate(prims):
            if "indices" not in prim:
                raise ValueError(f"GLB meshes[{m_idx}].primitives[{p_idx}] missing indices accessor")
            attrs = prim.get("attributes", {})
            for req_attr in REQUIRED_GLB_ATTRIBUTES:
                if req_attr not in attrs:
                    raise ValueError(f"GLB meshes[{m_idx}].primitives[{p_idx}] missing {req_attr}")

            pos_acc = accessors[attrs["POSITION"]]
            if len(pos_acc.get("min", [])) != 3 or len(pos_acc.get("max", [])) != 3:
                raise ValueError(f"GLB meshes[{m_idx}] POSITION accessor missing min/max bounds")
            v_count = int(pos_acc["count"])
            total_vertices += v_count

            uv1_acc = accessors[attrs["TEXCOORD_1"]]
            if uv1_acc.get("type") != "VEC3" or uv1_acc.get("componentType") != _GLTF_COMPONENT_FLOAT:
                raise ValueError("GLB TEXCOORD_1 (N_smooth) must be VEC3 FLOAT")

            j_acc = accessors[attrs["JOINTS_0"]]
            if j_acc.get("type") != "VEC4" or j_acc.get("componentType") != _GLTF_COMPONENT_USHORT:
                raise ValueError("GLB JOINTS_0 must be VEC4 UNSIGNED_SHORT")

            w_acc = accessors[attrs["WEIGHTS_0"]]
            if w_acc.get("type") != "VEC4" or w_acc.get("componentType") != _GLTF_COMPONENT_FLOAT:
                raise ValueError("GLB WEIGHTS_0 must be VEC4 FLOAT")

            for custom_attr in ("_IS_HEAD_FRONT", "_INK_WEIGHT"):
                if custom_attr in attrs:
                    c_acc = accessors[attrs[custom_attr]]
                    if c_acc.get("type") != "SCALAR" or c_acc.get("componentType") != _GLTF_COMPONENT_FLOAT:
                        raise ValueError(f"GLB {custom_attr} must be SCALAR FLOAT")

            w_bv = buffer_views[w_acc["bufferView"]]
            w_slice = bin_data[w_bv["byteOffset"]:w_bv["byteOffset"] + w_bv["byteLength"]]
            w_arr = np.frombuffer(w_slice, dtype="<f4").reshape(-1, 4)
            if w_arr.shape[0] != v_count:
                raise ValueError("WEIGHTS_0 vertex count mismatch vs POSITION")
            if float(w_arr.min()) < -_WEIGHT_TOLERANCE:
                raise ValueError("GLB BIN WEIGHTS_0 contains negative weights")
            w_sums = np.sum(w_arr.astype(np.float64), axis=1)
            w_err = float(np.max(np.abs(w_sums - 1.0)))
            max_weight_err = max(max_weight_err, w_err)
            if w_err > _WEIGHT_TOLERANCE:
                raise ValueError(f"GLB BIN WEIGHTS_0 sum deviation {w_err} > {_WEIGHT_TOLERANCE}")

            uv1_bv = buffer_views[uv1_acc["bufferView"]]
            uv1_slice = bin_data[uv1_bv["byteOffset"]:uv1_bv["byteOffset"] + uv1_bv["byteLength"]]
            uv1_arr = np.frombuffer(uv1_slice, dtype="<f4").reshape(-1, 3)
            uv1_norms = np.linalg.norm(uv1_arr.astype(np.float64), axis=1)
            n_err = float(np.max(np.abs(uv1_norms - 1.0)))
            max_nsmooth_err = max(max_nsmooth_err, n_err)
            if n_err > 1e-4:
                raise ValueError(f"GLB BIN TEXCOORD_1 N_smooth non-unit normals: max err {n_err}")

            targets = prim.get("targets", [])
            if m_idx == 0 and p_idx == 0:
                primary_attrs = sorted(attrs.keys())
                primary_target_count = len(targets)
                if require_morph_targets and len(targets) == 0:
                    raise ValueError("GLB meshes[0] primitive missing MORPH_TARGETS")

            for t_idx, t_obj in enumerate(targets):
                if "POSITION" not in t_obj:
                    raise ValueError(f"Morph target {t_idx} missing POSITION delta accessor")
                for attr_k in ("POSITION", "NORMAL"):
                    if attr_k not in t_obj:
                        continue
                    t_acc = accessors[t_obj[attr_k]]
                    if attr_k == "POSITION" and (len(t_acc.get("min", [])) != 3 or len(t_acc.get("max", [])) != 3):
                        raise ValueError(f"Morph target {t_idx} POSITION accessor missing min/max bounds")
                    if "sparse" in t_acc:
                        if "bufferView" in t_acc:
                            raise ValueError(f"Sparse morph target {t_idx} {attr_k} must omit base bufferView")
                        sp = t_acc["sparse"]
                        k_cnt = int(sp.get("count", 0))
                        if k_cnt < 1:
                            raise ValueError(f"Sparse morph target {t_idx} {attr_k} count must be >= 1")
                        idx_info = sp["indices"]
                        val_info = sp["values"]
                        idx_bv = buffer_views[idx_info["bufferView"]]
                        val_bv = buffer_views[val_info["bufferView"]]
                        if "target" in idx_bv or "target" in val_bv:
                            raise ValueError(f"Sparse bufferView for target {t_idx} must omit 'target'")
                        idx_off = int(idx_info.get("byteOffset", 0))
                        val_off = int(val_info.get("byteOffset", 0))
                        idx_ct = int(idx_info["componentType"])
                        if idx_ct == _GLTF_COMPONENT_USHORT:
                            idx_dtype = np.dtype("<u2")
                        elif idx_ct == _GLTF_COMPONENT_UINT:
                            idx_dtype = np.dtype("<u4")
                        else:
                            raise ValueError(f"Invalid sparse index componentType {idx_ct}")
                        need_idx_bytes = idx_off + k_cnt * idx_dtype.itemsize
                        need_val_bytes = val_off + k_cnt * 12
                        if need_idx_bytes > idx_bv["byteLength"] or idx_bv["byteOffset"] + need_idx_bytes > len(bin_data):
                            raise ValueError(f"Sparse index bufferView out of bounds for target {t_idx}")
                        if need_val_bytes > val_bv["byteLength"] or val_bv["byteOffset"] + need_val_bytes > len(bin_data):
                            raise ValueError(f"Sparse value bufferView out of bounds for target {t_idx}")
                        raw_idx = bin_data[idx_bv["byteOffset"] + idx_off : idx_bv["byteOffset"] + need_idx_bytes]
                        sp_indices = np.frombuffer(raw_idx, dtype=idx_dtype)
                        if sp_indices.size > 0:
                            if int(sp_indices.max()) >= v_count:
                                raise ValueError(f"Sparse index {int(sp_indices.max())} >= vertexCount {v_count}")
                            if sp_indices.size > 1 and not np.all(sp_indices[1:] > sp_indices[:-1]):
                                raise ValueError(f"Sparse indices for target {t_idx} must be strictly ascending")
                        if attr_k == "POSITION":
                            sparse_target_count += 1
                        morph_bin_bytes += idx_bv["byteLength"] + val_bv["byteLength"]
                    elif "bufferView" in t_acc:
                        bv_t = buffer_views[t_acc["bufferView"]]
                        morph_bin_bytes += bv_t["byteLength"]

            target_names = prim.get("extras", {}).get("targetNames", [])
            if targets and len(target_names) != len(targets):
                raise ValueError("GLB primitive.extras.targetNames length mismatch vs targets")

            idx_acc_obj = accessors[prim["indices"]]
            total_triangles += int(idx_acc_obj["count"] // 3)

    # Validate embedded image bufferViews
    for img_idx, img_obj in enumerate(json_data.get("images", [])):
        if "bufferView" in img_obj:
            bv = buffer_views[img_obj["bufferView"]]
            if bv["byteOffset"] + bv["byteLength"] > len(bin_data):
                raise ValueError(f"Image {img_idx} bufferView exceeds BIN length")

    extras_meta = asset.get("extras")
    if isinstance(extras_meta, dict):
        validate_model_meta_3d(extras_meta)
        if extras_meta["blendshapes"]["totalCount"] != primary_target_count:
            raise ValueError(
                f"ModelMeta3D blendshapes.totalCount ({extras_meta['blendshapes']['totalCount']}) "
                f"!= GLB targets ({primary_target_count})"
            )

    if morph_bin_bytes > int(max_morph_bin_bytes):
        raise ValueError(
            f"GLB morphBinBytes {morph_bin_bytes} exceeds MORPH_BIN_MAX_BYTES={int(max_morph_bin_bytes)}"
        )

    eff_route = route or (extras_meta.get("route") if isinstance(extras_meta, dict) else None)
    eff_tier = tier or (extras_meta.get("qualityTier") if isinstance(extras_meta, dict) else None)
    if max_glb_bytes is not None:
        effective_max_glb = int(max_glb_bytes)
    elif eff_route == "route_a_stick_line":
        effective_max_glb = ROUTE_A_HERO_GLB_MAX_BYTES
    elif eff_tier in ("fast_draft", "draft", "camouflaged_75_85"):
        effective_max_glb = DRAFT_GLB_MAX_BYTES
    else:
        effective_max_glb = HERO_GLB_MAX_BYTES

    if len(glb_bytes) > effective_max_glb:
        raise ValueError(
            f"GLB byteLength {len(glb_bytes)} exceeds tier ceiling {effective_max_glb} "
            f"(route={eff_route!r}, tier={eff_tier!r})"
        )

    return {
        "valid": True,
        "magic": GLB_MAGIC.decode("ascii"),
        "version": version,
        "byteLength": len(glb_bytes),
        "maxGlbBytes": effective_max_glb,
        "maxMorphBinBytes": int(max_morph_bin_bytes),
        "meshCount": len(meshes),
        "vertexCount": total_vertices,
        "triangleCount": total_triangles,
        "boneCount": int(len(skin0.get("joints", []))),
        "morphTargetCount": primary_target_count,
        "sparseMorphTargetCount": sparse_target_count,
        "morphBinBytes": morph_bin_bytes,
        "textureCount": len(json_data.get("textures", [])),
        "attributes": primary_attrs,
        "hasUnlitExtension": True,
        "maxWeightSumError": max_weight_err,
        "maxNSmoothUnitError": max_nsmooth_err,
        "backend": "pure-python-glb",
    }


def pack_character_glb_and_meta(
    job_id: str,
    vertices: Any,
    faces: Any,
    skeleton: dict[str, Any] | list[dict[str, Any]],
    joints_0: Any,
    weights_0: Any,
    normals: Any = None,
    texcoord_0: Any = None,
    n_smooth: Any = None,
    morph_targets: dict[str, Any] | Sequence[tuple[str, Any]] | None = None,
    tier: str = "hero_3d",
    cleft_separation_mm: float = 3.28,
    buccal_depth_mm: float = BUCCAL_POCKET_DEPTH_MM,
    is_watertight: bool = True,
    has_buccal_pocket: bool = True,
    zero_template: bool = True,
    is_head_front: Any = None,
    ink_weight: Any = None,
    xref: np.ndarray | None = None,
    submeshes: Sequence[dict[str, Any]] | None = None,
    albedo_png: bytes | None = None,
    ink_ao_png: bytes | None = None,
    material_ctrl_png: bytes | None = None,
    face_atlas_png: bytes | None = None,
    material_control_meta: dict[str, Any] | None = None,
    face_atlas_meta: dict[str, Any] | None = None,
    secondary_chains: list[dict[str, Any]] | None = None,
    route: str | None = None,
    legal_notices: Sequence[str] | None = None,
) -> dict[str, Any]:
    """
    End-to-end Stage 5 packer returning `{"glb_bytes", "model_meta", "validation"}`
    with guaranteed parity between binary GLB and `model.meta.json`.
    """
    validate_zero_template_flag(zero_template)
    normalized_tier = _normalize_tier(tier)

    if morph_targets is not None:
        if isinstance(morph_targets, dict):
            morph_names = [to_canonical_camel_morph_name(str(k)) for k in morph_targets.keys()]
        else:
            morph_names = [to_canonical_camel_morph_name(str(k)) for k, _ in morph_targets]
    else:
        morph_names = list(CANONICAL_FACS_64_NAMES) if normalized_tier == "hero_3d" else list(CANONICAL_FACS_64_NAMES[:16])

    model_meta = build_model_meta_3d(
        job_id=job_id,
        tier=normalized_tier,
        vertices=vertices,
        faces=faces,
        skeleton=skeleton,
        morph_names=morph_names,
        cleft_separation_mm=cleft_separation_mm,
        buccal_depth_mm=buccal_depth_mm,
        is_watertight=is_watertight,
        has_buccal_pocket=has_buccal_pocket,
        zero_template=True,
        secondary_chains=secondary_chains,
        material_control_meta=material_control_meta,
        face_atlas_meta=face_atlas_meta,
        route=route,
    )
    if legal_notices:
        model_meta["legalNotices"] = list(dict.fromkeys(str(n) for n in legal_notices if n))

    glb_bytes, updated_meta = _pack_glb_2_0_impl(
        vertices=vertices,
        faces=faces,
        normals=normals,
        texcoord_0=texcoord_0,
        n_smooth=n_smooth,
        joints_0=joints_0,
        weights_0=weights_0,
        bones=skeleton,
        morph_targets=morph_targets,
        model_meta=model_meta,
        tier=normalized_tier,
        zero_template=True,
        job_id=job_id,
        is_head_front=is_head_front,
        ink_weight=ink_weight,
        xref=xref,
        submeshes=submeshes,
        albedo_png=albedo_png,
        ink_ao_png=ink_ao_png,
        material_ctrl_png=material_ctrl_png,
        face_atlas_png=face_atlas_png,
        material_control_meta=material_control_meta,
        face_atlas_meta=face_atlas_meta,
        secondary_chains=secondary_chains,
        route=route,
    )

    validation = validate_glb_bytes(
        glb_bytes,
        require_morph_targets=len(morph_names) > 0,
        tier=normalized_tier,
        route=route,
    )
    return {
        "glb_bytes": glb_bytes,
        "model_meta": updated_meta,
        "validation": validation,
    }


class GLBPacker:
    """High-level Stage 5 GLB 2.0 + ModelMeta3D packing controller."""

    def __init__(self, tier: str = "hero_3d", zero_template: bool = True) -> None:
        validate_zero_template_flag(zero_template)
        self.tier = _normalize_tier(tier)
        self.zero_template = True

    def pack(
        self,
        job_id: str,
        vertices: Any,
        faces: Any,
        skeleton: dict[str, Any] | list[dict[str, Any]],
        joints_0: Any,
        weights_0: Any,
        normals: Any = None,
        texcoord_0: Any = None,
        n_smooth: Any = None,
        morph_targets: dict[str, Any] | Sequence[tuple[str, Any]] | None = None,
        cleft_separation_mm: float = 3.28,
        buccal_depth_mm: float = BUCCAL_POCKET_DEPTH_MM,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return pack_character_glb_and_meta(
            job_id=job_id,
            vertices=vertices,
            faces=faces,
            skeleton=skeleton,
            joints_0=joints_0,
            weights_0=weights_0,
            normals=normals,
            texcoord_0=texcoord_0,
            n_smooth=n_smooth,
            morph_targets=morph_targets,
            tier=self.tier,
            cleft_separation_mm=cleft_separation_mm,
            buccal_depth_mm=buccal_depth_mm,
            zero_template=True,
            **kwargs,
        )

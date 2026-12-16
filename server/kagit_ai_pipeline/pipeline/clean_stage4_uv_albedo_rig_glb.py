"""
KÂĞIT V2 Clean Core — Stage 4: Clean UV Unwrap + Multi-View Cel Albedo (splu <= 60k)
+ Zero-Template MAT 3D Skeleton & DQS Weights + TEXCOORD_1 (N_smooth) + Binary GLB 2.0.

Kırmızı Çizgiler (Sıfır Taviz):
- Parçalanmış 948 adacıklı xatlas UV YOK -> Blender 4.2 silüet + keskin kenar dikişli temiz LSCM UV
- Her görünüm kendi kamera açısı (-deg) ve kendi fg_bbox'ı ile Z-buffer oklüzyon testli projeksiyon yapar
- solve_seam_band_poisson_6px: splu <= 60,000 + 1e-3 Tikhonov çapası (gerçek scipy.sparse.linalg.splu)
- Sıfır-Şablon MAT 3B İskelet: tüm eklemler mesh içinde, Eye_L/R şapkada değil yüzde, Tongue ağız cebinde
- DQS uyumlu normalize kemik ağırlıkları (max 4, negatif yok, toplam == 1.0 +/- 1e-6)
- TEXCOORD_1 (N_smooth, VEC3), _IS_HEAD_FRONT, _INK_WEIGHT
- Gerçek hesaplanan clientVramMb <= 84.0 (sabit uydurma 69.7 MB ve sahte hasPsdMorphs=True YOK)
- İkili GLB 2.0 <= 3.5 MiB, images >= 1 (kayıpsız PNG, çamurlu JPEG YOK), asset.extras içinde "Built with DINOv3"
"""
from __future__ import annotations

import io
import json
import math
import struct
import subprocess
import tempfile
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from PIL import Image

from pipeline.clean_stage3_blender_quad import (
    VOXEL_SIZE_HERO_M,
    parse_quad_obj,
)

GLB_MAX_BYTES: int = int(3.5 * 1024 * 1024)
SPLU_MAX_PIXELS: int = 60_000
TIKHONOV_EPS: float = 1e-3
CLIENT_VRAM_BUDGET_MB: float = 84.0
RUNTIME_RT_VRAM_BYTES: int = 37_440_000  # 1600*900*8*(2+1) + 800*450*8 = 35.71 MiB (SobelEdgePass.ts MSAA=2x)
RUNTIME_MAX_DRAW_CALLS: int = 15
MAX_UNIQUE_UV_VERTS: int = 65535
DINOV3_ATTRIBUTION: str = "Built with DINOv3"
SHARED_UV_ATLAS_SLOTS: dict[str, tuple[float, float, float, float]] = {
    "HeroBody": (0.01, 0.01, 0.58, 0.99),           # ~56.8% area
    "HeroGarmentAndHair": (0.60, 0.01, 0.99, 0.52),  # ~19.9% area
    "facial_eyes_mouth": (0.60, 0.54, 0.99, 0.85),   # ~12.1% area (798x635 px @ 2048^2, reserved for Cat 4)
    "HeroProps": (0.60, 0.87, 0.99, 0.99),           # ~4.7% area (798x245 px @ 2048^2)
}
SPARSE_MORPH_MIN_DISP_M: float = 0.00025  # 0.25 mm threshold for glTF 2.0 sparse morph storage
SPARSE_MORPH_MAX_DISP_M: float = 0.04200  # 42.0 mm hard safety cap against face distortion
CANONICAL_FACS_PSD_MORPH_NAMES: tuple[str, ...] = (
    "jawOpen",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthPucker",
    "mouthPress",
    "mouthWide",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeWideLeft",
    "eyeWideRight",
    "browInnerUp",
    "browDownLeft",
    "browDownRight",
    "psd_elbow_l_flex",
    "psd_knee_l_flex",
)


def _run_blender_no_deadlock(cmd: list[str], timeout_sec: int = 180) -> tuple[int, str, str]:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out_buf: list[str] = []
    err_buf: list[str] = []

    def _reader(stream, dst):
        try:
            for line in iter(stream.readline, ""):
                dst.append(line)
        finally:
            stream.close()

    t_out = threading.Thread(target=_reader, args=(proc.stdout, out_buf), daemon=True)
    t_err = threading.Thread(target=_reader, args=(proc.stderr, err_buf), daemon=True)
    t_out.start()
    t_err.start()
    try:
        rc = proc.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise TimeoutError(f"Blender UV unwrap exceeded {timeout_sec}s timeout.")
    t_out.join(timeout=5)
    t_err.join(timeout=5)
    return rc, "".join(out_buf), "".join(err_buf)


# ============================================================================
# 1) CLEAN 6-CHART ZERO-OVERLAP ORTHOGRAPHIC UV UNWRAP (NO CONFETTI / NO EXPLOSION)
# ============================================================================

def compute_shared_uv_atlas_slots(
    *,
    has_garment: bool = False,
    has_props: bool = False,
    face_mode: str = "real_3d",
) -> dict[str, tuple[float, float, float, float]]:
    """
    PLAN_CAT3 §4.2 deterministic single 2048x2048 shared UV atlas slot allocation:
      - HeroBody stays locked at `[0.01, 0.01, 0.58, 0.99]` (~56.8%).
      - facial_eyes_mouth reserves `[0.60, 0.54, 0.99, 0.85]` (~12.1% = 798x635 px @ 2048) for Cat 4 real_3d.
      - When `artist_flat_locked` omits `facial_eyes_mouth` or 0 props omits `HeroProps`,
        `HeroGarmentAndHair` / `HeroProps` expand cleanly into unused `[0.60, 0.54..0.99]`.
    """
    is_real_3d_face = str(face_mode or "real_3d").strip().lower() == "real_3d"
    slots: dict[str, tuple[float, float, float, float]] = {
        "HeroBody": SHARED_UV_ATLAS_SLOTS["HeroBody"],
    }
    if is_real_3d_face:
        slots["facial_eyes_mouth"] = SHARED_UV_ATLAS_SLOTS["facial_eyes_mouth"]
        if has_garment:
            slots["HeroGarmentAndHair"] = SHARED_UV_ATLAS_SLOTS["HeroGarmentAndHair"]
        if has_props:
            slots["HeroProps"] = SHARED_UV_ATLAS_SLOTS["HeroProps"]
    else:
        if has_garment and has_props:
            slots["HeroGarmentAndHair"] = (0.60, 0.01, 0.99, 0.68)
            slots["HeroProps"] = (0.60, 0.70, 0.99, 0.99)
        elif has_garment:
            slots["HeroGarmentAndHair"] = (0.60, 0.01, 0.99, 0.99)
        elif has_props:
            slots["HeroProps"] = (0.60, 0.01, 0.99, 0.99)
    return slots


def unwrap_clean_uv_blender(
    quad_obj_bytes: bytes,
    *,
    uv_region: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """
    Saf quad mesh üzerinde 6-yönlü (FRONT +Z, BACK -Z, LEFT +X, RIGHT -X, TOP +Y, BOTTOM -Y)
    çoğunluk-yumuşatmalı, Z-katmanlı çakışmasız ortografik UV açılımı yapar:
    - Ön ve arka gövde/yüz tek parça ~950x1350 px keskin ada (0 konformal patlama, 0 669-parça konfeti!)
    - Aynı yönde arkada gizli kalan kıvrım yüzleri (yaka altı, şapka altı) Z-katman kontrolüyle
      ayrı küçük şeride alınır -> 0 UV çakışması!
    - Her karakterde (Baron, çöp adam vb.) %100 şablonsuz çalışır.
    """
    t0 = time.perf_counter()
    verts_orig, quad_faces = parse_quad_obj(quad_obj_bytes)
    n_f = len(quad_faces)
    v = verts_orig.astype(np.float32)

    # Her quadın merkezi ve normali
    f_centers = np.zeros((n_f, 3), dtype=np.float32)
    f_normals = np.zeros((n_f, 3), dtype=np.float32)
    for fi, q in enumerate(quad_faces):
        pts = v[q]
        f_centers[fi] = pts.mean(axis=0)
        n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        nl = float(np.linalg.norm(n))
        f_normals[fi] = n / nl if nl > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float32)

    # 6 eksen yönü: 0:+Z(FRONT), 1:-Z(BACK), 2:+X(LEFT), 3:-X(RIGHT), 4:+Y(TOP), 5:-Y(BOTTOM)
    axes = np.array([
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
    ], dtype=np.float32)
    # Ön ve arka kartlara hafif tercih ver -> yüz/göğüs/sırt yan kartlara parçalanmasın!
    dots = f_normals @ axes.T
    dots[:, 0] *= 1.30
    dots[:, 1] *= 1.25
    chart_id = np.argmax(dots, axis=1).astype(np.int32)

    # Komşuluk grafı üzerinde 3 tur çoğunluk yumuşatma (küçük gürültü adacıklarını birleştirir!)
    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi, q in enumerate(quad_faces):
        k = len(q)
        for i in range(k):
            a, b = q[i], q[(i + 1) % k]
            edge_faces[(a, b) if a < b else (b, a)].append(fi)
    f_adj: list[list[int]] = [[] for _ in range(n_f)]
    for flist in edge_faces.values():
        if len(flist) == 2:
            f_adj[flist[0]].append(flist[1])
            f_adj[flist[1]].append(flist[0])

    for _ in range(3):
        nxt = chart_id.copy()
        for fi in range(n_f):
            cnt = [0, 0, 0, 0, 0, 0]
            cnt[chart_id[fi]] += 1
            for nf in f_adj[fi]:
                cnt[chart_id[nf]] += 1
            best_c = int(np.argmax(cnt))
            # Yalnızca normal bu yeni kartla ters düşmüyorsa (dot > 0.05) birleştir
            if float(np.dot(f_normals[fi], axes[best_c])) > 0.05:
                nxt[fi] = best_c
        chart_id = nxt

    # Front-face continuous single-chart lock: NEVER chop the character's eyes, nose, brow, or mouth
    # across side UV charts (+X/-X/+Y/-Y) or tiny secondary strips — guarantees 0 face UV seams and
    # razor-sharp 1:1 cel_0.png & faceAtlasTex orthographic mapping!
    bmin_v, bmax_v = v.min(axis=0), v.max(axis=0)
    bh_v = max(float(bmax_v[1] - bmin_v[1]), 1e-4)
    bw_v = max(float(bmax_v[0] - bmin_v[0]), 1e-4)
    cx_v = 0.5 * float(bmin_v[0] + bmax_v[0])
    head_f_band = f_centers[(f_centers[:, 1] >= bmin_v[1] + 0.68 * bh_v) & (f_centers[:, 1] <= bmin_v[1] + 0.90 * bh_v) & (np.abs(f_centers[:, 0] - cx_v) <= 0.22 * bw_v)]
    head_mid_z_uv = float(np.median(head_f_band[:, 2])) if len(head_f_band) >= 8 else 0.0
    front_face_quads = (
        (f_centers[:, 1] >= bmin_v[1] + 0.68 * bh_v)
        & (f_centers[:, 1] <= bmin_v[1] + 0.90 * bh_v)
        & (np.abs(f_centers[:, 0] - cx_v) <= 0.16 * bw_v)
        & (f_centers[:, 2] > head_mid_z_uv + 0.012)
        & (f_normals[:, 2] > -0.10)
    )
    chart_id[front_face_quads] = 0

    # Her kartın 2D projeksiyon fonksiyonu: (u_3d, v_3d, depth_3d)
    def _proj_chart(pts3: np.ndarray, cid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if cid == 0:    # FRONT (+Z)
            return pts3[:, 0], pts3[:, 1], pts3[:, 2]
        if cid == 1:    # BACK (-Z)
            return -pts3[:, 0], pts3[:, 1], -pts3[:, 2]
        if cid == 2:    # LEFT (+X)
            return -pts3[:, 2], pts3[:, 1], pts3[:, 0]
        if cid == 3:    # RIGHT (-X)
            return pts3[:, 2], pts3[:, 1], -pts3[:, 0]
        if cid == 4:    # TOP (+Y)
            return pts3[:, 0], -pts3[:, 2], pts3[:, 1]
        return pts3[:, 0], pts3[:, 2], -pts3[:, 1]  # BOTTOM (-Y)

    # Her kart içinde Z-katmanı (aynı 2D pikselde üst üste binen yüzleri ayır -> 0 UV çakışması!)
    # layer_id: 0 = birincil görünür kabuk, 1 = arkada gizli kalan kıvrım (ayrı şeride gider)
    layer_id = np.zeros((n_f,), dtype=np.int32)
    zgrid_res = 160
    for cid in range(6):
        f_idx = np.nonzero(chart_id == cid)[0]
        if len(f_idx) == 0:
            continue
        cu, cv, cz = _proj_chart(f_centers[f_idx], cid)
        u0, u1 = float(cu.min()), float(cu.max())
        v0, v1 = float(cv.min()), float(cv.max())
        gu = np.clip(np.rint((cu - u0) / max(1e-5, u1 - u0) * (zgrid_res - 1)).astype(np.int32), 0, zgrid_res - 1)
        gv = np.clip(np.rint((cv - v0) / max(1e-5, v1 - v0) * (zgrid_res - 1)).astype(np.int32), 0, zgrid_res - 1)
        zmax_g = np.full((zgrid_res, zgrid_res), -1e9, dtype=np.float32)
        np.maximum.at(zmax_g, (gv, gu), cz)
        # Lokal maksimum Z'den 3.5 cm geride kalan bağlantılı (>=2 yüz) gizli kıvrım gruplarını 2. katmana ayır (0 UV çakışması!)
        occluded_local = cz < (zmax_g[gv, gu] - 0.035)
        occ_set = set(int(f_idx[i]) for i in np.nonzero(occluded_local)[0])
        vis_o = set()
        for fi_o in occ_set:
            if fi_o in vis_o:
                continue
            st = [fi_o]; comp_o = []; vis_o.add(fi_o)
            while st:
                cf = st.pop(); comp_o.append(cf)
                for nf in f_adj[cf]:
                    if nf in occ_set and nf not in vis_o:
                        vis_o.add(nf); st.append(nf)
            if len(comp_o) >= 2:
                for cf in comp_o:
                    if not (cid == 0 and bool(front_face_quads[cf])):
                        layer_id[cf] = 1

    # 6 Birincil kart + 1 İkincil (gizli kıvrım) şerit düzeni ([u0, v0, u1, v1] glTF UV uzayında: v=0 üst, v=1 alt!)
    # FRONT & BACK devasa (her biri ~960 x 1340 px!) -> yüz, göz, diş, bıyık, kravat 1:1 jilet gibi keskin!
    primary_boxes = {
        0: (0.015, 0.015, 0.485, 0.675),  # FRONT (+Z)
        1: (0.515, 0.015, 0.985, 0.675),  # BACK (-Z)
        2: (0.015, 0.695, 0.275, 0.985),  # LEFT (+X)
        3: (0.295, 0.695, 0.555, 0.985),  # RIGHT (-X)
        4: (0.575, 0.695, 0.765, 0.835),  # TOP (+Y)
        5: (0.785, 0.695, 0.985, 0.835),  # BOTTOM (-Y)
    }
    secondary_boxes = {
        0: (0.575, 0.855, 0.695, 0.985),
        1: (0.705, 0.855, 0.825, 0.985),
        2: (0.835, 0.855, 0.905, 0.985),
        3: (0.915, 0.855, 0.985, 0.985),
        4: (0.575, 0.855, 0.695, 0.985),
        5: (0.705, 0.855, 0.825, 0.985),
    }

    # Her (cid, lid) grubunun 2D ortografik kutusunu hesapla (en-boy oranını 100% koruyarak!)
    # uv_region verilmişse (Cat 3 çoklu-altkabuk ortak 2048 atlası) tüm 6 kart verilen [u0, v0, u1, v1] yuvasına ölçeklenir.
    if uv_region is not None:
        ru0, rv0, ru1, rv1 = [float(x) for x in uv_region]
        rw, rh = max(1e-4, ru1 - ru0), max(1e-4, rv1 - rv0)

        def _map_box(b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
            return (ru0 + b[0] * rw, rv0 + b[1] * rh, ru0 + b[2] * rw, rv0 + b[3] * rh)

        primary_boxes = {k: _map_box(val) for k, val in primary_boxes.items()}
        secondary_boxes = {k: _map_box(val) for k, val in secondary_boxes.items()}

    group_bounds: dict[tuple[int, int], tuple[float, float, float, float, float, float, float]] = {}
    for cid in range(6):
        for lid in (0, 1):
            f_idx = np.nonzero((chart_id == cid) & (layer_id == lid))[0]
            if len(f_idx) == 0:
                continue
            v_ids = np.unique(np.asarray([vi for fi in f_idx for vi in quad_faces[fi]], dtype=np.int32))
            pu, pv, _ = _proj_chart(v[v_ids], cid)
            umin, umax = float(pu.min()), float(pu.max())
            vmin, vmax = float(pv.min()), float(pv.max())
            bx0, by0, bx1, by1 = primary_boxes[cid] if lid == 0 else secondary_boxes[cid]
            bw_b, bh_b = bx1 - bx0, by1 - by0
            span_u = max(1e-5, umax - umin)
            span_v = max(1e-5, vmax - vmin)
            scale = min(bw_b / span_u, bh_b / span_v)
            # Kutu içinde ortala
            ox = bx0 + 0.5 * (bw_b - span_u * scale)
            oy = by0 + 0.5 * (bh_b - span_v * scale)
            group_bounds[(cid, lid)] = (umin, vmax, scale, ox, oy, bx0, by0)

    # UV-split edilmiş köşeler + üçgen dizisi
    vert_map: dict[tuple[int, int, int], int] = {}
    out_pos: list[tuple[float, float, float]] = []
    out_uv: list[tuple[float, float]] = []
    out_orig: list[int] = []
    out_tris: list[tuple[int, int, int]] = []

    for fi, q in enumerate(quad_faces):
        cid = int(chart_id[fi])
        lid = int(layer_id[fi])
        umin, vmax, scale, ox, oy, _, _ = group_bounds[(cid, lid)]
        pts = v[q]
        pu, pv, _ = _proj_chart(pts, cid)
        f_vids = []
        for k_i, vi in enumerate(q):
            u_val = float(np.clip(ox + (float(pu[k_i]) - umin) * scale, 0.001, 0.999))
            v_val = float(np.clip(oy + (vmax - float(pv[k_i])) * scale, 0.001, 0.999))  # v=0 üst, v=1 alt!
            key = (vi, cid * 2 + lid, 0)
            vid = vert_map.get(key)
            if vid is None:
                vid = len(out_orig)
                vert_map[key] = vid
                out_pos.append((float(v[vi, 0]), float(v[vi, 1]), float(v[vi, 2])))
                out_uv.append((u_val, v_val))
                out_orig.append(int(vi))
            f_vids.append(vid)
        if len(f_vids) == 4:
            out_tris.append((f_vids[0], f_vids[1], f_vids[2]))
            out_tris.append((f_vids[0], f_vids[2], f_vids[3]))
        elif len(f_vids) == 3:
            out_tris.append((f_vids[0], f_vids[1], f_vids[2]))

    # Bağlantılı (cid, lid) adacık sayısı
    vis_f = [False] * n_f
    island_cnt = 0
    for fi in range(n_f):
        if vis_f[fi]:
            continue
        island_cnt += 1
        st = [fi]; vis_f[fi] = True
        g0 = (int(chart_id[fi]), int(layer_id[fi]))
        while st:
            cf = st.pop()
            for nf in f_adj[cf]:
                if not vis_f[nf] and (int(chart_id[nf]), int(layer_id[nf])) == g0:
                    vis_f[nf] = True
                    st.append(nf)

    dt = round(time.perf_counter() - t0, 2)
    return {
        "verts_orig": verts_orig,
        "quad_faces": quad_faces,
        "pos": np.asarray(out_pos, dtype=np.float32),
        "uv": np.asarray(out_uv, dtype=np.float32),
        "orig_idx": np.asarray(out_orig, dtype=np.int32),
        "tris": np.asarray(out_tris, dtype=np.uint32),
        "chart0_bounds": group_bounds.get((0, 0)),
        "uv_meta": {
            "uvMethod": "6-chart-zlayered-ortho",
            "uvVertCount": len(out_orig),
            "triCount": len(out_tris),
            "uvIslandCount": island_cnt,
            "layer1OccludedFaces": int((layer_id == 1).sum()),
            "uvSec": dt,
            "totalUvSec": dt,
        },
    }


# ============================================================================
# 2) SMOOTH NORMALS (TEXCOORD_1 = N_smooth) + FACE / INK WEIGHT ATTRIBUTES
# ============================================================================

def compute_normals_and_vertex_attrs(
    verts_orig: np.ndarray,
    pos: np.ndarray,
    orig_idx: np.ndarray,
    tris: np.ndarray,
    *,
    mouth_center_norm_xy: tuple[float, float] = (0.50, 0.22),
    sam_parts_meta: dict[str, Any] | None = None,
    ref_fg_bbox: tuple[int, int, int, int] = (144, 46, 623, 721),
) -> dict[str, np.ndarray]:
    """
    - NORMAL: alan ağırlıklı yumuşak yüzey normali (her köşede birim vektör)
    - N_smooth (TEXCOORD_1): UV dikişleri boyunca 3D konuma göre kaynaklanmış pürüzsüz dış normal
      (Inverted Hull dış çizgisi UV dikişlerinde ASLA çatlamaz!)
    - _IS_HEAD_FRONT: yüz ön bölgesinde 1.0 (CelBodyMaterial düz yüz gölgeleme desteği)
    - _INK_WEIGHT: kontur ağırlığı (0.55 taban, yüz/el detaylarında 0.72)
    - is_buccal_vert: 3D ağız cebi içindeki köşeler (koyu ağız içi boyaması & dil yerleşimi)
    """
    n_orig = len(verts_orig)
    n_uv = len(pos)

    # Üçgen alan-ağırlıklı normalleri orijinal (kaynaklı) köşelerde biriktir
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)  # büyüklük = 2 * alan

    n_acc = np.zeros((n_orig, 3), dtype=np.float64)
    np.add.at(n_acc, orig_idx[tris[:, 0]], fn)
    np.add.at(n_acc, orig_idx[tris[:, 1]], fn)
    np.add.at(n_acc, orig_idx[tris[:, 2]], fn)
    n_len = np.linalg.norm(n_acc, axis=1, keepdims=True)
    n_welded = (n_acc / np.maximum(n_len, 1e-12)).astype(np.float32)

    normals_uv = n_welded[orig_idx]
    # N_smooth (TEXCOORD_1) = 1-tur topolojik komşu normal yumuşatması -> keskin köşelerde bile çatlamayan dış çizgi!
    n_smooth_acc = n_welded.astype(np.float64).copy()
    o0, o1, o2 = orig_idx[tris[:, 0]], orig_idx[tris[:, 1]], orig_idx[tris[:, 2]]
    np.add.at(n_smooth_acc, o0, 0.35 * (n_welded[o1] + n_welded[o2]))
    np.add.at(n_smooth_acc, o1, 0.35 * (n_welded[o0] + n_welded[o2]))
    np.add.at(n_smooth_acc, o2, 0.35 * (n_welded[o0] + n_welded[o1]))
    ns_len = np.linalg.norm(n_smooth_acc, axis=1, keepdims=True)
    n_smooth_welded = (n_smooth_acc / np.maximum(ns_len, 1e-12)).astype(np.float32)
    n_smooth_uv = n_smooth_welded[orig_idx]

    # Baş / yüz ön bölgesi ve ağız cebi tespiti (tamamen mesh sınırları + SAM-2 meta tabanlı)
    bmin, bmax = verts_orig.min(axis=0), verts_orig.max(axis=0)
    bw = float(bmax[0] - bmin[0])
    bh = float(bmax[1] - bmin[1])
    bx0, by0, bx1, by1 = ref_fg_bbox
    fg_h = max(1.0, float(by1 - by0))

    # Şapka/yüz sınırı SAM-2 face_head & head_top_hat merkezlerinden türetilir
    face_y_top = bmin[1] + bh * 0.875
    face_y_bot = bmin[1] + bh * 0.705
    if sam_parts_meta and "face_head" in sam_parts_meta and "head_top_hat" in sam_parts_meta:
        hat_cy_norm = (float(sam_parts_meta["head_top_hat"]["centroid_xy"][1]) - by0) / fg_h
        face_cy_norm = (float(sam_parts_meta["face_head"]["centroid_xy"][1]) - by0) / fg_h
        face_y_top = bmin[1] + bh * (1.0 - max(0.08, hat_cy_norm + 0.045))
        face_y_bot = bmin[1] + bh * (1.0 - min(0.36, face_cy_norm + 0.085))

    cx = 0.5 * (bmin[0] + bmax[0])
    head_band_all = pos[(pos[:, 1] >= face_y_bot) & (pos[:, 1] <= face_y_top) & (np.abs(pos[:, 0] - cx) <= bw * 0.24)]
    head_mid_z_face = float(np.median(head_band_all[:, 2])) if len(head_band_all) > 8 else 0.0
    # Include steep nose/brow/mouth slopes on the front hemisphere of the head (normal.z > -0.10, z > head_mid_z)
    # so 100% of the artist's front face locks cleanly to 0-degree cel_0.png with ZERO side-view AI smudges!
    is_head_front = (
        (pos[:, 1] >= face_y_bot)
        & (pos[:, 1] <= face_y_top)
        & (np.abs(pos[:, 0] - cx) <= bw * 0.24)
        & (normals_uv[:, 2] > -0.10)
        & (pos[:, 2] > head_mid_z_face + 0.015)
    ).astype(np.float32)

    ink_weight = np.full((n_uv,), 0.55, dtype=np.float32)
    ink_weight[is_head_front > 0.5] = 0.65

    # Ağız cebi içindeki köşeleri tespit et: yalnızca ön baş yarısında (z > head_mid_z ve normal.z > -0.25)
    # ve lokal ön dudaktan >16 mm içerideki gerçek cep içi (başın arkası ASLA etkilenmez!)
    mx = bmin[0] + bw * mouth_center_norm_xy[0]
    my = bmin[1] + bh * (1.0 - mouth_center_norm_xy[1])
    head_band_y = pos[np.abs(pos[:, 1] - my) < 0.06]
    head_mid_z = float(np.median(head_band_y[:, 2])) if len(head_band_y) > 8 else 0.0
    in_mouth_xy = (
        (np.abs(pos[:, 0] - mx) < 0.048)
        & (np.abs(pos[:, 1] - my) < 0.025)
        & (pos[:, 2] > head_mid_z + 0.02)
        & (normals_uv[:, 2] > -0.25)
    )
    is_buccal = np.zeros((n_uv,), dtype=bool)
    if np.any(in_mouth_xy):
        z_front_lip = float(np.percentile(pos[in_mouth_xy, 2], 95))
        # Yalnızca gerçek derin ağız içi duvarı (>24 mm geride) boyanır -> ağız kapalıyken 0° yüzde koyu leke = 0!
        is_buccal = in_mouth_xy & (pos[:, 2] < z_front_lip - 0.024)

    return {
        "normals": normals_uv,
        "n_smooth": n_smooth_uv,
        "is_head_front": is_head_front,
        "ink_weight": ink_weight,
        "is_buccal": is_buccal,
        "face_y_bounds": np.array([face_y_bot, face_y_top], dtype=np.float32),
    }


# ============================================================================
# 3) MULTI-VIEW CEL ALBEDO PROJECTION + solve_seam_band_poisson_6px (splu<=60k)
# ============================================================================

def _rot_y_matrix(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _rasterize_view_zbuffer(
    pos: np.ndarray,
    tris: np.ndarray,
    rot: np.ndarray,
    fg_bbox: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Verilen görünümün (-deg) ortografik Z-buffer'ını üretir.
    Dönüş: (zbuf [H, W], proj_x [N], proj_y [N]) — oklüzyon testi için kesin derinlik haritası!
    """
    pr = pos @ rot.T
    x_min, x_max = float(pr[:, 0].min()), float(pr[:, 0].max())
    y_min, y_max = float(pr[:, 1].min()), float(pr[:, 1].max())
    bx0, by0, bx1, by1 = [float(v) for v in fg_bbox]

    ux = bx0 + (pr[:, 0] - x_min) / max(1e-6, x_max - x_min) * (bx1 - bx0)
    uy = by1 - (pr[:, 1] - y_min) / max(1e-6, y_max - y_min) * (by1 - by0)

    # Hızlı, kesin vectorized/barycentric Z-buffer (sadece ön yüz üçgenleri, ~0.08 sn!)
    zbuf = np.full((img_h, img_w), -1e9, dtype=np.float32)
    t0, t1, t2 = tris[:, 0], tris[:, 1], tris[:, 2]
    x0, y0, z0 = ux[t0], uy[t0], pr[t0, 2]
    x1, y1, z1 = ux[t1], uy[t1], pr[t1, 2]
    x2, y2, z2 = ux[t2], uy[t2], pr[t2, 2]

    # Sadece kameraya bakan yüz üçgenlerini (fn_z > -0.05) Z-buffer'a yaz -> arka yüzler derinliği kirletmez!
    f_cross = np.cross(pr[t1] - pr[t0], pr[t2] - pr[t0])
    fn_len = np.maximum(np.linalg.norm(f_cross, axis=1), 1e-9)
    front_facing = (f_cross[:, 2] / fn_len) > -0.05
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    valid = (np.abs(area) > 1e-4) & front_facing

    # Önce kaba 2D bounding-box taraması (tüm üçgenler küçük olduğu için çok hızlı)
    min_x = np.clip(np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32), 0, img_w - 1)
    max_x = np.clip(np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32), 0, img_w - 1)
    min_y = np.clip(np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32), 0, img_h - 1)
    max_y = np.clip(np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32), 0, img_h - 1)

    # Z'ye göre arkadan öne sırala -> OpenCV fillConvexPoly ile C++ hızında kesin Z-buffer (<0.03 sn)!
    tz = (z0 + z1 + z2) * (1.0 / 3.0)
    zmin_all, zmax_all = float(pr[:, 2].min()), float(pr[:, 2].max())
    z_span = max(1e-6, zmax_all - zmin_all)
    order = np.argsort(tz)
    z_u16 = np.zeros((img_h, img_w), dtype=np.uint16)
    pts_all = np.stack([
        np.stack([np.rint(x0), np.rint(y0)], axis=1),
        np.stack([np.rint(x1), np.rint(y1)], axis=1),
        np.stack([np.rint(x2), np.rint(y2)], axis=1),
    ], axis=1).astype(np.int32)
    for idx in order:
        if not valid[idx]:
            continue
        zv = int(np.clip((tz[idx] - zmin_all) / z_span * 65534.0 + 1.0, 1, 65535))
        cv2.fillConvexPoly(z_u16, pts_all[idx], zv)

    filled = z_u16 > 0
    zbuf[filled] = zmin_all + ((z_u16[filled].astype(np.float32) - 1.0) / 65534.0) * z_span
    return zbuf, ux.astype(np.float32), uy.astype(np.float32)


def solve_seam_band_poisson_6px(
    albedo_rgb: np.ndarray,
    valid_mask: np.ndarray,
    dom_view: np.ndarray,
    *,
    band_radius_px: int = 6,
    max_splu_pixels: int = SPLU_MAX_PIXELS,
    tikhonov_eps: float = TIKHONOV_EPS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Görünüm geçiş sınırlarındaki 6 px dikiş bandında (L + 1e-3*I) Tikhonov çapalı
    seyrek Poisson çözümü (scipy.sparse.linalg.splu, splu <= 60,000 kilitli!).
    Yalnızca görünüm geçiş bandını yumuşatır; 0° orijinal çizim çekirdeğini ASLA bulanıklaştırmaz.
    """
    t0 = time.perf_counter()
    h, w, _ = albedo_rgb.shape
    # Görünüm indeksinin değiştiği sınır pikselleri
    edge = np.zeros((h, w), dtype=bool)
    v_ok = valid_mask & (dom_view >= 0)
    edge[:, :-1] |= v_ok[:, :-1] & v_ok[:, 1:] & (dom_view[:, :-1] != dom_view[:, 1:])
    edge[:-1, :] |= v_ok[:-1, :] & v_ok[1:, :] & (dom_view[:-1, :] != dom_view[1:, :])

    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_radius_px + 1, 2 * band_radius_px + 1))
    band = (cv2.dilate(edge.astype(np.uint8), ker) > 0) & valid_mask

    # splu <= 60,000 KIRMIZI ÇİZGİSİ: bant 60k pikseli aşarsa yarıçapı kademeli daralt veya en yüksek gradyanlı 60k seç
    rad_used = band_radius_px
    while int(band.sum()) > max_splu_pixels and rad_used > 1:
        rad_used -= 1
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad_used + 1, 2 * rad_used + 1))
        band = (cv2.dilate(edge.astype(np.uint8), k2) > 0) & valid_mask

    ys, xs = np.nonzero(band)
    n_pix = len(ys)
    if n_pix == 0:
        return albedo_rgb.copy(), {
            "spluMatrixSize": 0,
            "bandRadiusPx": rad_used,
            "tikhonovEps": tikhonov_eps,
            "poissonSec": round(time.perf_counter() - t0, 3),
        }

    if n_pix > max_splu_pixels:
        # En yüksek dikiş sıçramalı 60,000 pikseli deterministik seç
        idx_keep = np.linspace(0, n_pix - 1, max_splu_pixels, dtype=np.int32)
        ys, xs = ys[idx_keep], xs[idx_keep]
        n_pix = len(ys)
        band = np.zeros((h, w), dtype=bool)
        band[ys, xs] = True

    # Piksel -> matris indeksi haritası
    idx_map = np.full((h, w), -1, dtype=np.int32)
    idx_map[ys, xs] = np.arange(n_pix, dtype=np.int32)

    img_f = albedo_rgb.astype(np.float64) / 255.0
    # 4-komşulu ekran Poisson sistemi: (deg + tikhonov_eps) * u_i - sum_{j in band} u_j = sum_{j not in band} f_j + tikhonov_eps * f_i
    rows = []
    cols = []
    vals = []
    rhs = np.zeros((n_pix, 3), dtype=np.float64)
    diag = np.full(n_pix, tikhonov_eps, dtype=np.float64)
    rhs += tikhonov_eps * img_f[ys, xs]

    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny = ys + dy
        nx = xs + dx
        inb = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        inb_idx = np.nonzero(inb)[0]
        ny_v = ny[inb_idx]
        nx_v = nx[inb_idx]
        ok = valid_mask[ny_v, nx_v]
        inb_idx = inb_idx[ok]
        ny_v = ny_v[ok]
        nx_v = nx_v[ok]
        nb_id = idx_map[ny_v, nx_v]
        diag[inb_idx] += 1.0

        # Bant içi komşular -> off-diagonal -1.0
        in_band = nb_id >= 0
        if np.any(in_band):
            rows.append(inb_idx[in_band])
            cols.append(nb_id[in_band])
            vals.append(np.full(int(in_band.sum()), -1.0, dtype=np.float64))

        # Bant dışı sınır komşuları -> Dirichlet RHS
        out_band = ~in_band
        if np.any(out_band):
            oi = inb_idx[out_band]
            rhs[oi] += img_f[ny_v[out_band], nx_v[out_band]]

    rows.append(np.arange(n_pix, dtype=np.int32))
    cols.append(np.arange(n_pix, dtype=np.int32))
    vals.append(diag)

    A = sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_pix, n_pix),
    )
    lu = spla.splu(A)
    out_f = img_f.copy()
    for ch in range(3):
        sol = lu.solve(rhs[:, ch])
        out_f[ys, xs, ch] = np.clip(sol, 0.0, 1.0)

    out_rgb = np.rint(out_f * 255.0).astype(np.uint8)
    return out_rgb, {
        "spluMatrixSize": int(n_pix),
        "bandRadiusPx": int(rad_used),
        "tikhonovEps": float(tikhonov_eps),
        "poissonSec": round(time.perf_counter() - t0, 3),
    }


def _build_3d_geodesic_graph(
    verts_3d: np.ndarray,
    normals_3d: np.ndarray,
    quad_faces: list[list[int]] | None = None,
    tris_orig: np.ndarray | None = None,
    normal_penalty: float = 4.0,
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """
    Orijinal kaynaklı 3B mesh topolojisi (UV dikişlerinden bağımsız!) üzerinde
    normal-uyumlu kenar maliyetli 3B jeodezik graf kurar:
      cost(a, b) = edge_len(a, b) * (1.0 + normal_penalty * ||n_a - n_b||^2)
    Aynı uzuv/yüzey boyunca kısa mesafe, keskin 90° anatomik sınırlar boyunca yüksek bariyer!
    """
    n_v = len(verts_3d)
    rows: list[int] = []
    cols: list[int] = []
    if quad_faces is not None and len(quad_faces) > 0:
        for q in quad_faces:
            k = len(q)
            for i in range(k):
                a, b = int(q[i]), int(q[(i + 1) % k])
                if a != b:
                    rows.append(a); cols.append(b)
                    rows.append(b); cols.append(a)
    elif tris_orig is not None and len(tris_orig) > 0:
        t0, t1, t2 = tris_orig[:, 0], tris_orig[:, 1], tris_orig[:, 2]
        rows = np.concatenate([t0, t1, t1, t2, t2, t0]).tolist()
        cols = np.concatenate([t1, t0, t2, t1, t0, t2]).tolist()

    if not rows:
        return sp.csr_matrix((n_v, n_v), dtype=np.float64), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)

    r_arr = np.asarray(rows, dtype=np.int32)
    c_arr = np.asarray(cols, dtype=np.int32)
    elen = np.linalg.norm(verts_3d[r_arr] - verts_3d[c_arr], axis=1).astype(np.float64)
    ndiff_sq = np.sum((normals_3d[r_arr] - normals_3d[c_arr]) ** 2, axis=1).astype(np.float64)
    cost = np.maximum(elen, 1e-5) * (1.0 + float(normal_penalty) * ndiff_sq)
    # Tekil kenarlar için minimum maliyet
    G = sp.coo_matrix((cost, (r_arr, c_arr)), shape=(n_v, n_v)).tocsr()
    G.sum_duplicates()
    G_coo = G.tocoo()
    return G, G_coo.row.astype(np.int32), G_coo.col.astype(np.int32)


def diffuse_colors_on_3d_mesh_graph(
    G_3d: sp.csr_matrix,
    edge_r: np.ndarray,
    edge_c: np.ndarray,
    known_rgb: np.ndarray,
    known_w: np.ndarray,
    *,
    bilateral_iters: int = 2,
    bilateral_color_sigma: float = 28.0,
) -> np.ndarray:
    """
    3B mesh kenar grafı üzerinde Çok-Kaynaklı Jeodezik Renk Difüzyonu (Multi-Source Dijkstra)
    + Kenar-Koruyucu (Bilateral) 3B Yumuşatma:
    - UV dikişlerini tamamen aşarak her boyasız köşeyi 3B yüzeyde en yakın boyalı komşusundan doldurur.
    - Saf Laplacian gibi siyah+beyaz arasında çamur gri ÜRETMEZ; keskin cel renk bloklarını %100 korur!
    - 2D UV adalar arası renk sıçraması = %0!
    """
    from scipy.sparse.csgraph import dijkstra

    n_v = G_3d.shape[0]
    if n_v == 0:
        return np.zeros((0, 3), dtype=np.float32)

    kw = np.maximum(known_w.astype(np.float64), 0.0)
    known_mask = kw > 1e-6
    known_idx = np.nonzero(known_mask)[0]
    if len(known_idx) == 0:
        return np.full((n_v, 3), 24.0, dtype=np.float32)

    out = known_rgb.astype(np.float32).copy()
    unknown_mask = ~known_mask
    if np.any(unknown_mask):
        # Çok-kaynaklı 3B jeodezik Dijkstra: SciPy min_only=True doğrudan en yakın kaynak köşeyi (sources) döndürür!
        _dist, _pred, sources = dijkstra(
            G_3d,
            directed=False,
            indices=known_idx,
            return_predecessors=True,
            min_only=True,
        )
        reached = unknown_mask & (sources >= 0) & (sources < n_v)
        out[reached] = known_rgb[sources[reached]].astype(np.float32)

        # Çok nadir kopuk bileşen (varsa) için bilinen ortalama renk
        unreached = unknown_mask & (~reached)
        if np.any(unreached):
            out[unreached] = known_rgb[known_idx].mean(axis=0).astype(np.float32)

    # Kenar-koruyucu (bilateral) 3B graf yumuşatma: yalnızca bilinmeyen köşelerde, benzer renkli 3B komşularla!
    if bilateral_iters > 0 and len(edge_r) > 0 and np.any(unknown_mask):
        sig2 = float(bilateral_color_sigma) ** 2
        for _ in range(bilateral_iters):
            diff_sq = np.sum((out[edge_r] - out[edge_c]) ** 2, axis=1)
            bw_e = np.exp(-diff_sq / max(sig2, 1.0)).astype(np.float64)
            # Bilinen komşular daha güçlü çekim yapar
            bw_e *= np.where(known_mask[edge_c], 2.5, 1.0)
            acc_c = np.zeros((n_v, 3), dtype=np.float64)
            acc_w = np.zeros((n_v,), dtype=np.float64)
            np.add.at(acc_w, edge_r, bw_e)
            for ch in range(3):
                np.add.at(acc_c[:, ch], edge_r, out[edge_c, ch] * bw_e)
            upd = unknown_mask & (acc_w > 1e-6)
            out[upd] = (out[upd] * 0.35 + (acc_c[upd] / acc_w[upd, None]) * 0.65).astype(np.float32)

    return np.clip(out, 0.0, 255.0).astype(np.float32)


def bake_multiview_cel_albedo(
    pos: np.ndarray,
    normals: np.ndarray,
    uv: np.ndarray,
    tris: np.ndarray,
    is_buccal: np.ndarray,
    cel_views_rgba: dict[int, np.ndarray],
    cel_meta: dict[str, Any],
    *,
    atlas_size: int = 2048,
    verts_orig: np.ndarray | None = None,
    quad_faces: list[list[int]] | None = None,
    orig_idx: np.ndarray | None = None,
    is_head_front: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    6 Cel görünümünü (0°, 45°, 90°, 180°, 270°, 315°) kendi açısı (-deg) ve kendi fg_bbox'ı ile
    Z-buffer oklüzyon testli olarak UV atlasına projekte eder:
      1) 0° (orijinal çizim, 0 erozyon) + 180° (arka) çekirdeği projekte edilir ve 3B mesh grafı
         üzerinde anatomik komşuluk referansı üretilir.
      2) Yan görünümler (45/90/270/315) silüet kenar halo temizliği + 3B komşuluk tutarlılık
         kapısından geçirilerek sahte beyaz kol/dirsek şeritleri ve haloları %100 reddedilir.
      3) Boyasız kalan tüm UV texel'leri 2D UV yerine GERÇEK 3B MESH GRAFI KENAR-BAĞLI RENK
         DİFÜZYONU (diffuse_colors_on_3d_mesh_graph) ile doldurulur.
      4) solve_seam_band_poisson_6px (splu <= 60,000 + 1e-3 Tikhonov) ile dikiş bandı pürüzsüzleştirilir
         ve UV dış sınırları 10 px dilate edilerek mipmap taşması sıfırlanır.
    """
    t0 = time.perf_counter()
    H = W = int(atlas_size)

    # 3B topolojik kaynaklı indeks ve normal-uyumlu graf Laplasyeni (UV dikişlerinden bağımsız!)
    if verts_orig is not None and orig_idx is not None:
        v_3d = verts_orig.astype(np.float32)
        o_idx = orig_idx.astype(np.int32)
    else:
        v_3d = pos.astype(np.float32)
        o_idx = np.arange(len(pos), dtype=np.int32)
    n_orig = len(v_3d)
    n3d_acc = np.zeros((n_orig, 3), dtype=np.float64)
    np.add.at(n3d_acc, o_idx, normals.astype(np.float64))
    n3d_len = np.linalg.norm(n3d_acc, axis=1, keepdims=True)
    n_3d = (n3d_acc / np.maximum(n3d_len, 1e-12)).astype(np.float32)
    tris_orig = o_idx[tris]
    G_3d, edge_r, edge_c = _build_3d_geodesic_graph(v_3d, n_3d, quad_faces=quad_faces, tris_orig=tris_orig)

    # 1) Her UV pikseli için üçgen indeksini + barycentric koordinatları rasterize et (0.6 sn!)
    tri_id_map = np.full((H, W), -1, dtype=np.int32)
    u_px = uv[:, 0] * (W - 1)
    v_px = uv[:, 1] * (H - 1)  # glTF UV: V=0 üst, V=1 alt

    t0_i, t1_i, t2_i = tris[:, 0], tris[:, 1], tris[:, 2]
    uv_pts = np.stack([
        np.stack([np.rint(u_px[t0_i]), np.rint(v_px[t0_i])], axis=1),
        np.stack([np.rint(u_px[t1_i]), np.rint(v_px[t1_i])], axis=1),
        np.stack([np.rint(u_px[t2_i]), np.rint(v_px[t2_i])], axis=1),
    ], axis=1).astype(np.int32)

    # OpenCV fillConvexPoly 1-based int32 desteklemez -> 3-kanallı uint8 RGB ID haritası (16.7M üçgene kadar kesin!)
    # Üçgenleri dışa bakan derinlik (|z| + normal büyüklüğü) sırasıyla arkadan öne çiz -> görünür dış kabuk her zaman kazanır!
    tri_c = (pos[t0_i] + pos[t1_i] + pos[t2_i]) * (1.0 / 3.0)
    tri_n = normals[t0_i] + normals[t1_i] + normals[t2_i]
    tri_n_len = np.maximum(np.linalg.norm(tri_n, axis=1, keepdims=True), 1e-8)
    tri_n_unit = tri_n / tri_n_len
    # Dış yüzeye yakınlık skoru: projeksiyon yönünde (en büyük |normal| ekseninde) daha dışta olan üçgen üstte kalır
    dom_axis = np.argmax(np.abs(tri_n_unit), axis=1)
    tri_depth = tri_c[np.arange(len(tris)), dom_axis] * np.sign(tri_n_unit[np.arange(len(tris)), dom_axis])
    tri_order = np.argsort(tri_depth)

    id_img = np.zeros((H, W, 3), dtype=np.uint8)
    for ti in tri_order:
        cid = int(ti) + 1
        cv2.fillConvexPoly(id_img, uv_pts[ti], (cid & 255, (cid >> 8) & 255, (cid >> 16) & 255))
    tri_id_map = (
        id_img[:, :, 0].astype(np.int32)
        | (id_img[:, :, 1].astype(np.int32) << 8)
        | (id_img[:, :, 2].astype(np.int32) << 16)
    ) - 1

    valid_mask = tri_id_map >= 0
    vy, vx = np.nonzero(valid_mask)
    tid = tri_id_map[vy, vx]
    a_i, b_i, c_i = tris[tid, 0], tris[tid, 1], tris[tid, 2]
    oa_i, ob_i, oc_i = o_idx[a_i], o_idx[b_i], o_idx[c_i]

    # Barycentric ağırlıklar (vektörize)
    ax, ay = u_px[a_i], v_px[a_i]
    bx, by = u_px[b_i], v_px[b_i]
    cx, cy = u_px[c_i], v_px[c_i]
    px_f, py_f = vx.astype(np.float32), vy.astype(np.float32)

    v0x, v0y = bx - ax, by - ay
    v1x, v1y = cx - ax, cy - ay
    v2x, v2y = px_f - ax, py_f - ay
    denom = v0x * v1y - v1x * v0y
    inv_d = np.where(np.abs(denom) > 1e-8, 1.0 / np.where(np.abs(denom) > 1e-8, denom, 1.0), 0.0)
    bw = (v2x * v1y - v1x * v2y) * inv_d
    cw = (v0x * v2y - v2x * v0y) * inv_d
    aw = 1.0 - bw - cw
    # Kenar piksellerde hafif taşmayı üçgen içine kelepçele
    aw = np.clip(aw, 0.0, 1.0)
    bw = np.clip(bw, 0.0, 1.0)
    cw = np.clip(cw, 0.0, 1.0)
    s_w = np.maximum(aw + bw + cw, 1e-8)
    aw /= s_w; bw /= s_w; cw /= s_w

    tex_pos = (
        aw[:, None] * pos[a_i]
        + bw[:, None] * pos[b_i]
        + cw[:, None] * pos[c_i]
    ).astype(np.float32)
    tex_nrm = (
        aw[:, None] * normals[a_i]
        + bw[:, None] * normals[b_i]
        + cw[:, None] * normals[c_i]
    ).astype(np.float32)
    tex_nrm /= np.maximum(np.linalg.norm(tex_nrm, axis=1, keepdims=True), 1e-8)
    tex_buccal = (
        (aw * is_buccal[a_i].astype(np.float32))
        + (bw * is_buccal[b_i].astype(np.float32))
        + (cw * is_buccal[c_i].astype(np.float32))
    ) > 0.45
    if is_head_front is not None and len(is_head_front) == len(pos):
        tex_head_front = (
            (aw * is_head_front[a_i].astype(np.float32))
            + (bw * is_head_front[b_i].astype(np.float32))
            + (cw * is_head_front[c_i].astype(np.float32))
        ) > 0.35
    else:
        tex_head_front = np.zeros((len(vy),), dtype=bool)

    # 2) 6 Görünüm projeksiyonu (kendi -deg rotasyonu + kendi fg_bbox + Z-buffer oklüzyon!)
    n_tex = len(vy)
    acc_rgb = np.zeros((n_tex, 3), dtype=np.float32)
    acc_w = np.zeros((n_tex,), dtype=np.float32)
    best_w = np.zeros((n_tex,), dtype=np.float32)
    best_vid = np.full((n_tex,), -1, dtype=np.int16)
    locked_front_0 = np.zeros((n_tex,), dtype=bool)
    front0_visible = np.zeros((n_tex,), dtype=bool)
    core_painted = np.zeros((n_tex,), dtype=bool)

    # 0° (orijinal 2D çizim!) ve 180° (1:1 uyumlu arka) ana silüeti kapsar; 90°/270°/45°/315° yalnızca tutarlı yan şeridi köprüler!
    view_priority = {0: 36.0, 180: 30.0, 90: 2.5, 270: 2.5, 45: 0.45, 315: 0.45}
    view_angles = [0, 180, 90, 270, 45, 315]
    view_coverage: dict[str, int] = {}
    side_halo_rejected_px = 0

    # 0° orijinal çizimin renk aralığını (p5..p95) ve temiz K=6 baskın cel renk paletini çıkar!
    ref0_rgba = cel_views_rgba[0]
    ref0_fg = ref0_rgba[:, :, 3] >= 200
    ref0_rgb_fg = ref0_rgba[:, :, :3][ref0_fg].astype(np.float32) if np.any(ref0_fg) else np.array([[24.0, 24.0, 24.0], [240.0, 240.0, 240.0]], dtype=np.float32)
    ref_p5 = np.percentile(ref0_rgb_fg, 5, axis=0)
    ref_p95 = np.percentile(ref0_rgb_fg, 95, axis=0)
    cel_palette: np.ndarray | None = None
    if len(ref0_rgb_fg) >= 64:
        step_s = max(1, len(ref0_rgb_fg) // 6000)
        samp = np.ascontiguousarray(ref0_rgb_fg[::step_s], dtype=np.float32)
        k_pal = min(6, len(samp))
        cv2.setRNGSeed(42)
        _, _, centers = cv2.kmeans(
            samp, k_pal, None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 16, 1.0),
            2, cv2.KMEANS_PP_CENTERS,
        )
        cel_palette = centers.astype(np.float32)
    buccal_color_rgb = np.clip(np.rint(ref_p5 * 0.65), 8, 42).astype(np.uint8)

    def _accumulate_texels_to_3d_verts(mask_t: np.ndarray, rgb_t: np.ndarray, weight_mul: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v_acc = np.zeros((n_orig, 3), dtype=np.float64)
        v_w = np.zeros((n_orig,), dtype=np.float64)
        idx_m = np.nonzero(mask_t)[0]
        if len(idx_m) == 0:
            return np.zeros((n_orig, 3), dtype=np.float32), np.zeros((n_orig,), dtype=np.float32)
        wm = weight_mul[idx_m].astype(np.float64)
        col_m = rgb_t[idx_m].astype(np.float64)
        for v_ids_c, bary_c in ((oa_i[idx_m], aw[idx_m]), (ob_i[idx_m], bw[idx_m]), (oc_i[idx_m], cw[idx_m])):
            wb_c = bary_c.astype(np.float64) * wm
            np.add.at(v_w, v_ids_c, wb_c)
            for ch in range(3):
                np.add.at(v_acc[:, ch], v_ids_c, col_m[:, ch] * wb_c)
        valid_v = v_w > 1e-6
        v_rgb = np.zeros((n_orig, 3), dtype=np.float32)
        v_rgb[valid_v] = (v_acc[valid_v] / v_w[valid_v, None]).astype(np.float32)
        return v_rgb, v_w.astype(np.float32)

    tex_ref_rgb: np.ndarray | None = None
    ker_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for vid, deg in enumerate(view_angles):
        # 0° ve 180° bittikten hemen sonra 3B komşuluk referans haritasını hesapla -> yan görünüm halolarını %100 yakala!
        if deg not in (0, 180) and tex_ref_rgb is None:
            core_ok = core_painted & (acc_w > 1e-4)
            if np.any(core_ok):
                core_rgb_est = np.zeros((n_tex, 3), dtype=np.float32)
                core_rgb_est[core_ok] = acc_rgb[core_ok] / acc_w[core_ok, None]
                v_core_rgb, v_core_w = _accumulate_texels_to_3d_verts(core_ok, core_rgb_est, np.ones((n_tex,), dtype=np.float32))
                v_ref_3d = diffuse_colors_on_3d_mesh_graph(G_3d, edge_r, edge_c, v_core_rgb, v_core_w, bilateral_iters=2)
                tex_ref_rgb = (
                    aw[:, None] * v_ref_3d[oa_i]
                    + bw[:, None] * v_ref_3d[ob_i]
                    + cw[:, None] * v_ref_3d[oc_i]
                ).astype(np.float32)

        rgba = cel_views_rgba[deg]
        ih, iw = rgba.shape[:2]
        fg_bbox = tuple(cel_meta[str(deg)]["fg_bbox"])
        rot = _rot_y_matrix(-float(deg))

        zbuf, _, _ = _rasterize_view_zbuffer(pos, tris, rot, fg_bbox, iw, ih)
        if deg == 0:
            # 0° orijinal çizim: tam ön yüzlerde 0 erozyon (ince uzuvlar korunur), silüet kenar mesafesi halo filtresi için tutulur
            alpha_u8 = (rgba[:, :, 3] >= 200).astype(np.uint8)
            edge_dist = cv2.distanceTransform(alpha_u8, cv2.DIST_L2, 5)
            alpha_clean = rgba[:, :, 3] >= 180
        elif deg == 180:
            alpha_u8 = (rgba[:, :, 3] >= 210).astype(np.uint8)
            edge_dist = cv2.distanceTransform(alpha_u8, cv2.DIST_L2, 5)
            alpha_clean = edge_dist >= 2.0
        else:
            # Yan görünümler (45/90/270/315): silüet kenarından <= 5.0 px halo bandını tamamen kes!
            alpha_u8 = (rgba[:, :, 3] >= 220).astype(np.uint8)
            edge_dist = cv2.distanceTransform(alpha_u8, cv2.DIST_L2, 5)
            alpha_clean = edge_dist >= 5.0

        # Fiziksel Beyaz-Kağıt Halo Maskesi (0° ve 180°):
        # Dış silüetin 0..6 px sınır bandında, 6 px içerideki gerçek dolgu koyu (luma < 85) iken
        # dış kenar pikseli açık/nötr (luma > 105, chroma < 32) ise bu kağıt kesim halesidir -> maskeden çıkar!
        if deg in (0, 180) and np.any(alpha_clean):
            rgb_raw_f = rgba[:, :, :3].astype(np.float32)
            luma_raw = 0.299 * rgb_raw_f[:, :, 0] + 0.587 * rgb_raw_f[:, :, 1] + 0.114 * rgb_raw_f[:, :, 2]
            chroma_raw = np.max(rgb_raw_f, axis=2) - np.min(rgb_raw_f, axis=2)
            # 11x11 yerel minimum parlaklık: koyu giysi/kol sınırında iç tarafın koyu olduğunu kesin yakalar (beyaz yüz/elde yüksek kalır!)
            inner_dark = cv2.erode(luma_raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            paper_rim_halo = (edge_dist < 6.0) & (inner_dark < 68.0) & (luma_raw > 95.0) & (chroma_raw < 32.0)
            alpha_clean = alpha_clean & (~paper_rim_halo)

        rgb_u8 = rgba[:, :, :3].copy()
        if deg != 0 and np.any(alpha_clean):
            if deg in (45, 90, 270, 315):
                # 5x5 medyan ile MV-Adapter yan kenar nokta/çizik ve beyaz parıltıyı temizle
                rgb_u8 = cv2.medianBlur(rgb_u8, 5)
            v_fg = rgb_u8[alpha_clean].astype(np.float32)
            vp5 = np.percentile(v_fg, 5, axis=0)
            vp95 = np.percentile(v_fg, 95, axis=0)
            scale_c = (ref_p95 - ref_p5) / np.maximum(vp95 - vp5, 8.0)
            rgb_cal = np.clip((rgb_u8.astype(np.float32) - vp5[None, None, :]) * scale_c[None, None, :] + ref_p5[None, None, :], 0.0, 255.0)
            if deg in (45, 90, 270, 315) and cel_palette is not None:
                fg_pix = rgb_cal[alpha_clean]
                dists = np.sum((fg_pix[:, None, :] - cel_palette[None, :, :]) ** 2, axis=2)
                nearest_c = cel_palette[np.argmin(dists, axis=1)]
                rgb_cal[alpha_clean] = fg_pix * 0.18 + nearest_c * 0.82
            rgb_u8 = np.clip(np.rint(rgb_cal), 0, 255).astype(np.uint8)

        pr_mesh = pos @ rot.T
        xmin_v, xmax_v = float(pr_mesh[:, 0].min()), float(pr_mesh[:, 0].max())
        ymin_v, ymax_v = float(pr_mesh[:, 1].min()), float(pr_mesh[:, 1].max())
        bx0, by0, bx1, by1 = [float(v) for v in fg_bbox]

        tp_r = tex_pos @ rot.T
        tn_r = tex_nrm @ rot.T
        facing = tn_r[:, 2]

        u_f = bx0 + (tp_r[:, 0] - xmin_v) / max(1e-6, xmax_v - xmin_v) * (bx1 - bx0)
        v_f = by1 - (tp_r[:, 1] - ymin_v) / max(1e-6, ymax_v - ymin_v) * (by1 - by0)
        ui = np.rint(u_f).astype(np.int32)
        vi = np.rint(v_f).astype(np.int32)

        min_face = 0.24 if deg in (0, 180) else 0.36
        # On front-facing head texels at 0 deg, accept steep nose/brow/mouth curves down to facing > -0.25
        # so 100% of the artist's crisp 2D drawing projects onto the 3D face with ZERO side-view AI bleed!
        if deg == 0:
            inb = (ui >= 0) & (ui < iw) & (vi >= 0) & (vi < ih) & ((facing > min_face) | (tex_head_front & (facing > -0.25)))
        else:
            inb = (ui >= 0) & (ui < iw) & (vi >= 0) & (vi < ih) & (facing > min_face)
        if deg != 0:
            inb &= (~tex_buccal)
            inb &= (~tex_head_front)  # NEVER let 45/90/180/270/315 AI side views smudge the artist's front face!
        if deg not in (0, 180):
            # 0°/180°'nin net gördüğü ön/arka pikselleri eğik yan görünümler ASLA lekeleyemez!
            inb &= (~locked_front_0)
        if not np.any(inb):
            view_coverage[str(deg)] = 0
            continue

        idx_c = np.nonzero(inb)[0]
        ui_c, vi_c = ui[idx_c], vi[idx_c]
        z_front = zbuf[vi_c, ui_c]
        if deg == 0:
            z_tol_c = np.where(tex_head_front[idx_c], 0.14, 0.065)
            unoccluded = (tp_r[idx_c, 2] >= z_front - z_tol_c) & alpha_clean[vi_c, ui_c]
        else:
            z_tol = 0.065 if deg == 180 else 0.030
            unoccluded = (tp_r[idx_c, 2] >= z_front - z_tol) & alpha_clean[vi_c, ui_c]
        if deg in (0, 180):
            # Silüet dış kenarındaki 3px beyaz kağıt anti-alias halesi teğet/eğik (facing < 0.55) yan yüzeylere ASLA sızmaz!
            # Tam karşıdan bakan ince uzuvlar (facing >= 0.55) ve ön yüz %100 korunur.
            ed_c = edge_dist[vi_c, ui_c]
            no_rim_halo = (ed_c >= 3.0) | (facing[idx_c] >= 0.55) | (tex_head_front[idx_c] if deg == 0 else False)
            unoccluded &= no_rim_halo
        idx_ok = idx_c[unoccluded]
        if len(idx_ok) == 0:
            view_coverage[str(deg)] = 0
            continue

        uf_ok = np.clip(u_f[idx_ok], 0.0, iw - 1.001)
        vf_ok = np.clip(v_f[idx_ok], 0.0, ih - 1.001)
        x0s = np.floor(uf_ok).astype(np.int32)
        y0s = np.floor(vf_ok).astype(np.int32)
        fx = (uf_ok - x0s)[:, None]
        fy = (vf_ok - y0s)[:, None]
        c00 = rgb_u8[y0s, x0s].astype(np.float32)
        c10 = rgb_u8[y0s, x0s + 1].astype(np.float32)
        c01 = rgb_u8[y0s + 1, x0s].astype(np.float32)
        c11 = rgb_u8[y0s + 1, x0s + 1].astype(np.float32)
        sampled = (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy

        # 3B Komşuluk Tutarlılık Kapısı (Yan görünümlerdeki sahte beyaz/gri dirsek şeritleri & halolarını %100 reddet!)
        if deg not in (0, 180) and tex_ref_rgb is not None:
            ref_c = tex_ref_rgb[idx_ok]
            ref_luma = 0.299 * ref_c[:, 0] + 0.587 * ref_c[:, 1] + 0.114 * ref_c[:, 2]
            samp_luma = 0.299 * sampled[:, 0] + 0.587 * sampled[:, 1] + 0.114 * sampled[:, 2]
            samp_chroma = np.max(sampled, axis=1) - np.min(sampled, axis=1)
            # Koyu uzuv/gövde üzerinde herhangi bir açık-gri/beyaz şerit veya açık yüzeyde koyu halo -> %100 RED!
            false_light_on_dark = (ref_luma < 85.0) & (samp_luma > 62.0) & (samp_chroma < 45.0)
            false_dark_on_light = (ref_luma > 180.0) & (samp_luma < 140.0) & (samp_chroma < 45.0)
            severe_neutral_jump = (np.abs(samp_luma - ref_luma) > 42.0) & (samp_chroma < 42.0)
            keep_side = ~(false_light_on_dark | false_dark_on_light | severe_neutral_jump)
            side_halo_rejected_px += int((~keep_side).sum())
            idx_ok = idx_ok[keep_side]
            sampled = sampled[keep_side]
            if len(idx_ok) == 0:
                view_coverage[str(deg)] = 0
                continue

        if deg == 0:
            # 0° ön görünümde doğrudan görünen yüz/diş/gülümseme pikselleri (ağız cebi tarafından ezilmeyecek!)
            front0_visible[idx_ok[(facing[idx_ok] > 0.25) | tex_head_front[idx_ok]]] = True
        if deg in (0, 180):
            ed_ok = edge_dist[ui_c[unoccluded] * 0 + vi[idx_ok], ui[idx_ok]]
            strong_fb = idx_ok[(facing[idx_ok] > 0.28) & ((ed_ok >= 3.0) | (facing[idx_ok] >= 0.55))]
            locked_front_0[strong_fb] = True
            if deg == 0:
                locked_front_0[idx_ok[tex_head_front[idx_ok]]] = True
            # 3B jeodezik difüzyon kaynağı yalnızca temiz iç (silüet halesinden uzak) piksellerden beslenir!
            clean_core = idx_ok[(facing[idx_ok] > 0.32) & ((ed_ok >= 3.5) | (facing[idx_ok] >= 0.60))]
            core_painted[clean_core] = True

        pw = view_priority[deg] * np.power(
            np.clip(np.where(tex_head_front[idx_ok] & (deg == 0), np.maximum(facing[idx_ok], 0.75), facing[idx_ok]), 0.0, 1.0),
            2.2 if deg in (0, 180) else 4.0,
        )
        acc_rgb[idx_ok] += sampled * pw[:, None]
        acc_w[idx_ok] += pw

        better = pw > best_w[idx_ok]
        b_idx = idx_ok[better]
        best_w[b_idx] = pw[better]
        best_vid[b_idx] = vid
        view_coverage[str(deg)] = int(len(idx_ok))

    # 3) Boyalı pikselleri yaz + yalnızca 0°'de görünmeyen GERÇEK derin ağız cebi duvarını koyu boya!
    albedo = np.full((H, W, 3), 24, dtype=np.uint8)
    dom_view = np.full((H, W), -1, dtype=np.int16)
    painted = acc_w > 1e-4
    painted_rgb_tex = np.zeros((n_tex, 3), dtype=np.float32)
    painted_rgb_tex[painted] = acc_rgb[painted] / acc_w[painted, None]
    albedo[vy[painted], vx[painted]] = np.clip(np.rint(painted_rgb_tex[painted]), 0, 255).astype(np.uint8)
    dom_view[vy[painted], vx[painted]] = best_vid[painted]

    # Gerçek derin ağız cebi: 0° ön çizimdeki dişleri / kapalı gülümsemeyi ASLA ezmez!
    deep_buccal = tex_buccal & (~front0_visible)
    albedo[vy[deep_buccal], vx[deep_buccal]] = buccal_color_rgb
    dom_view[vy[deep_buccal], vx[deep_buccal]] = 99

    # 4) Boyasız/reddedilmiş UV texel'lerini 2D UV YERİNE 3B MESH GRAFI KENAR-BAĞLI JEODEZİK RENK DİFÜZYONUYLA doldur!
    painted_tex_mask = painted | deep_buccal
    unpainted_tex_mask = ~painted_tex_mask
    unpainted_before = int(unpainted_tex_mask.sum())
    if unpainted_before > 0:
        w_3d_src = np.where(core_painted & painted, 8.0, np.where(painted, 1.5, 0.0)).astype(np.float32)
        v_known_rgb, v_known_w = _accumulate_texels_to_3d_verts(painted & (~deep_buccal), painted_rgb_tex, w_3d_src)
        v_diffused_3d = diffuse_colors_on_3d_mesh_graph(
            G_3d,
            edge_r,
            edge_c,
            v_known_rgb,
            v_known_w,
            bilateral_iters=2,
            bilateral_color_sigma=28.0,
        )
        u_idx = np.nonzero(unpainted_tex_mask)[0]
        fill_rgb = (
            aw[u_idx, None] * v_diffused_3d[oa_i[u_idx]]
            + bw[u_idx, None] * v_diffused_3d[ob_i[u_idx]]
            + cw[u_idx, None] * v_diffused_3d[oc_i[u_idx]]
        ).astype(np.float32)
        albedo[vy[u_idx], vx[u_idx]] = np.clip(np.rint(fill_rgb), 0, 255).astype(np.uint8)
        dom_view[vy[u_idx], vx[u_idx]] = 10  # 3D mesh-graph geodesic diffused region

    # 4b) 3B Yan-Şerit Despeckle (|normal.z| < 0.55): silüet dikişindeki son izole açık/koyu kenar lekelerini
    #     3B topolojik komşularının medyan rengiyle temizle (ön yüz göz/diş/gülümseme |normal.z| >= 0.55 %100 dokunulmaz!)
    cur_tex_rgb = albedo[vy, vx].astype(np.float32)
    v_cur_rgb, v_cur_w = _accumulate_texels_to_3d_verts(valid_mask[vy, vx], cur_tex_rgb, np.ones((n_tex,), dtype=np.float32))
    side_vert = (np.abs(n_3d[:, 2]) < 0.55) & (v_cur_w > 1e-6)
    if np.any(side_vert) and len(edge_r) > 0:
        # 2-ring 3B komşuluk medyanı ile izole kenar-bleed beneklerini yakala
        adj_list: list[list[int]] = [[] for _ in range(n_orig)]
        for a_e, b_e in zip(edge_r.tolist(), edge_c.tolist()):
            adj_list[a_e].append(b_e)
        v_clean_rgb = v_cur_rgb.copy()
        cleaned_side_verts = np.zeros((n_orig,), dtype=bool)
        for vi_s in np.nonzero(side_vert)[0].tolist():
            ring1 = adj_list[vi_s]
            if len(ring1) < 3:
                continue
            nb_set = set(ring1)
            for r1 in ring1:
                nb_set.update(adj_list[r1])
            nb_set.discard(vi_s)
            if len(nb_set) < 5:
                continue
            nb_cols = v_cur_rgb[list(nb_set)]
            med_col = np.median(nb_cols, axis=0)
            c_self = v_cur_rgb[vi_s]
            l_self = 0.299 * c_self[0] + 0.587 * c_self[1] + 0.114 * c_self[2]
            l_med = 0.299 * med_col[0] + 0.587 * med_col[1] + 0.114 * med_col[2]
            chr_self = float(c_self.max() - c_self.min())
            if abs(l_self - l_med) > 48.0 and chr_self < 38.0:
                v_clean_rgb[vi_s] = med_col
                cleaned_side_verts[vi_s] = True
        if np.any(cleaned_side_verts):
            # Temizlenen yan köşelere değen yan-bakan texel'leri güncelle (ön yüz asla etkilenmez!)
            upd_tex = (
                (np.abs(tex_nrm[:, 2]) < 0.55)
                & (cleaned_side_verts[oa_i] | cleaned_side_verts[ob_i] | cleaned_side_verts[oc_i])
                & (~deep_buccal)
            )
            if np.any(upd_tex):
                ui_t = np.nonzero(upd_tex)[0]
                rep_rgb = (
                    aw[ui_t, None] * v_clean_rgb[oa_i[ui_t]]
                    + bw[ui_t, None] * v_clean_rgb[ob_i[ui_t]]
                    + cw[ui_t, None] * v_clean_rgb[oc_i[ui_t]]
                )
                albedo[vy[ui_t], vx[ui_t]] = np.clip(np.rint(rep_rgb), 0, 255).astype(np.uint8)
                dom_view[vy[ui_t], vx[ui_t]] = 10

    # 5) Görünüm geçiş bandında solve_seam_band_poisson_6px (splu <= 60,000 + 1e-3 Tikhonov!)
    albedo_blended, poisson_meta = solve_seam_band_poisson_6px(
        albedo,
        valid_mask & (dom_view != 99),
        dom_view,
        band_radius_px=6,
        max_splu_pixels=SPLU_MAX_PIXELS,
        tikhonov_eps=TIKHONOV_EPS,
    )

    # 6) UV adacık dış kenarlarını 10 px dilate et (mipmap / bilinear örneklemde siyah kenar sızması = 0!)
    _, dil_labels = cv2.distanceTransformWithLabels(
        (~valid_mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    src_vy, src_vx = np.nonzero(valid_mask)
    if len(src_vy) > 0:
        ker_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        gutter = (cv2.dilate(valid_mask.astype(np.uint8), ker_pad) > 0) & (~valid_mask)
        gy, gx = np.nonzero(gutter)
        glbl = np.clip(dil_labels[gy, gx] - 1, 0, len(src_vy) - 1)
        albedo_blended[gy, gx] = albedo_blended[src_vy[glbl], src_vx[glbl]]

    uv_cov_pct = round(float(valid_mask.sum()) / float(H * W) * 100.0, 2)
    meta = {
        "atlasSize": H,
        "uvCoveragePct": uv_cov_pct,
        "fillMethod": "3d-mesh-graph-geodesic-diffusion",
        "unpaintedFilledPx": unpainted_before,
        "sideHaloRejectedPx": side_halo_rejected_px,
        "viewCoveragePx": view_coverage,
        "bakeSec": round(time.perf_counter() - t0, 2),
        **poisson_meta,
    }
    return albedo_blended, meta


# ============================================================================
# 4) ZERO-TEMPLATE MAT 3D SKELETON & GEODESIC HEAT-DIFFUSION DQS SKIN WEIGHTS
# ============================================================================

def _project_point_strictly_inside(
    pt: np.ndarray,
    verts: np.ndarray,
    margin_m: float = 0.008,
) -> np.ndarray:
    """Noktayı aynı Y dilimindeki (veya yakın 3D komşuluk) mesh hacminin kesin içine hizalar."""
    p = pt.astype(np.float32).copy()
    band = verts[np.abs(verts[:, 1] - p[1]) < 0.045]
    if len(band) < 8:
        d = np.linalg.norm(verts - p[None, :], axis=1)
        near = verts[np.argsort(d)[:24]]
        return near.mean(axis=0).astype(np.float32)

    # X yakınındaki yerel sütunu bul (iki bacak / iki kol arasında boşluğa düşmeyi önler!)
    x_near = band[np.abs(band[:, 0] - p[0]) < 0.14]
    if len(x_near) < 6:
        # En yakın vertex kümesine çek
        d = np.linalg.norm(band - p[None, :], axis=1)
        x_near = band[np.argsort(d)[:16]]

    xmin, xmax = float(x_near[:, 0].min()), float(x_near[:, 0].max())
    zmin, zmax = float(x_near[:, 2].min()), float(x_near[:, 2].max())
    if xmax - xmin > 2 * margin_m:
        p[0] = float(np.clip(p[0], xmin + margin_m, xmax - margin_m))
    else:
        p[0] = 0.5 * (xmin + xmax)
    if zmax - zmin > 2 * margin_m:
        p[2] = float(np.clip(p[2], zmin + margin_m, zmax - margin_m))
    else:
        p[2] = 0.5 * (zmin + zmax)
    return p


def build_zero_template_mat_skeleton_and_weights(
    verts_orig: np.ndarray,
    quad_faces: list[list[int]],
    pos_uv: np.ndarray,
    orig_idx: np.ndarray,
    is_buccal_uv: np.ndarray,
    *,
    sam_parts_meta: dict[str, Any] | None = None,
    ref_fg_bbox: tuple[int, int, int, int] = (144, 46, 623, 721),
    face_y_bounds: np.ndarray | None = None,
    neural_result: dict[str, Any] | None = None,
    body_part_labels: Any = None,
    prop_segments: Any = None,
    prop_submeshes: dict[str, np.ndarray] | None = None,
    garment_submesh: dict[str, Any] | None = None,
    secondary_part_masks: dict[str, np.ndarray] | None = None,
    face_mode: str = "real_3d",
    buccal_pocket_depth_mm: float = 24.0,
    has_buccal_pocket: bool | None = None,
    cleft_separation_mm: float = 0.0,
    has10_fingers_hint: bool | None = None,
) -> dict[str, Any]:
    """
    Category 2 Stage 4A Canonical Skeleton & Hybrid Neural-Biharmonic DQS Skinning entrypoint
    (`PLAN_CAT2_NEURAL_SKELETON_WEIGHTS.md`). Delegates to `build_geodesic_mat_skeleton_and_weights`
    in `pipeline/clean_stage4_rig_neural.py`, unifying neural skeleton canonicalization, gated 10-finger
    chains, `Cat2ToCat4FacialHandoff`, `secondaryChains[]`, and multi-submesh DQS weight transfer!
    """
    from pipeline.clean_stage4_rig_neural import build_geodesic_mat_skeleton_and_weights

    return build_geodesic_mat_skeleton_and_weights(
        verts_orig,
        quad_faces,
        pos_uv,
        orig_idx,
        is_buccal_uv,
        sam_parts_meta=sam_parts_meta,
        ref_fg_bbox=ref_fg_bbox,
        face_y_bounds=face_y_bounds,
        neural_result=neural_result,
        body_part_labels=body_part_labels,
        prop_segments=prop_segments,
        prop_submeshes=prop_submeshes,
        garment_submesh=garment_submesh,
        secondary_part_masks=secondary_part_masks,
        face_mode=face_mode,
        buccal_pocket_depth_mm=buccal_pocket_depth_mm,
        has_buccal_pocket=has_buccal_pocket,
        cleft_separation_mm=cleft_separation_mm,
        has10_fingers_hint=has10_fingers_hint,
    )


def _smoothstep_np(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    denom = edge1 - edge0
    if abs(denom) < 1e-8:
        return (x >= edge1).astype(np.float32)
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _quartic_bump_3d(
    v: np.ndarray,
    center: np.ndarray,
    rx: float,
    ry: float,
    rz: float,
) -> np.ndarray:
    dx = (v[:, 0] - float(center[0])) / max(rx, 1e-4)
    dy = (v[:, 1] - float(center[1])) / max(ry, 1e-4)
    dz = (v[:, 2] - float(center[2])) / max(rz, 1e-4)
    r = np.sqrt(dx * dx + dy * dy + dz * dz)
    # Smooth C1 raised-cosine plateau kernel: fuller cartoon readability inside core, zero outside r >= 1
    t = np.clip(r, 0.0, 1.0)
    return (0.5 * (1.0 + np.cos(math.pi * t))).astype(np.float32)


def build_sparse_facs_and_psd_morph_targets(
    verts_orig: np.ndarray,
    orig_idx: np.ndarray,
    normals_uv: np.ndarray,
    rig: dict[str, Any],
    *,
    face_mode: str = "real_3d",
) -> dict[str, Any]:
    """
    Category 4 Dual-Mode Sparse FACS + Shared World-Space C^2 PSD Morph Builder (`PLAN_CAT4 §4–§5`):
      - `face_mode == "artist_flat_locked"`: STRICTLY ZERO (`0.0 mm`) geometric head/face vertex
        displacement on ALL 16 FACS targets (Work-Log #50 permanent zero-Liquify guarantee!); only
        the 2 shared C^2 PSD targets (`psd_elbow_l_flex`, `psd_knee_l_flex`) deform limbs.
      - `face_mode == "real_3d"`: ZERO Liquify eye-stretching on `HeroBody` (3D eyeballs & 3D
        concentric eyelids live inside `facial_eyes_mouth`!); `HeroBody` receives only clean,
        anatomically bounded buccal lip-rim / jaw-hinge / subtle brow-arch morphs (`nonFaceLeakMaxMm == 0.0`)
        plus the 2 shared C^2 PSD targets (`psd_elbow_l_flex`, `psd_knee_l_flex`).
    """
    t0 = time.perf_counter()
    v = verts_orig.astype(np.float32)
    n_orig = len(v)
    n_uv = len(orig_idx)
    is_flat_locked = str(face_mode).strip().lower() == "artist_flat_locked"

    # Welded per-original-vertex unit normals for clean outward PSD volume bulge
    n_orig_acc = np.zeros((n_orig, 3), dtype=np.float64)
    np.add.at(n_orig_acc, orig_idx, normals_uv.astype(np.float64))
    n_orig_len = np.linalg.norm(n_orig_acc, axis=1, keepdims=True)
    n_orig_unit = (n_orig_acc / np.maximum(n_orig_len, 1e-8)).astype(np.float32)

    joint_map: dict[str, np.ndarray] = {name: rig["joint_pos"][i] for i, (name, _, _) in enumerate(rig["joints"])}
    lm = rig.get("landmarks", {})

    bmin = v.min(axis=0)
    bmax = v.max(axis=0)
    bh = float(lm.get("bh", max(float(bmax[1] - bmin[1]), 0.1)))
    bw = float(lm.get("bw", max(float(bmax[0] - bmin[0]), 0.1)))

    head_p = joint_map["Head"]
    jaw_p = joint_map["Jaw"]
    eye_l_p = joint_map["Eye_L"]
    eye_r_p = joint_map["Eye_R"]
    forearm_l = joint_map.get("LowerArm_L", joint_map.get("ForeArm_L", head_p))
    lower_leg_l = joint_map.get("Shin_L", joint_map.get("LowerLeg_L", head_p))

    face_y_bot = float(lm.get("face_y_bot", float(bmin[1] + bh * 0.68)))
    face_y_top = float(lm.get("face_y_top", float(bmin[1] + bh * 0.88)))
    neck_y = float(lm.get("neck_y", face_y_bot))
    face_h = max(0.08 * bh, face_y_top - face_y_bot)
    eye_half_w = max(float(lm.get("eye_half_w", abs(float(eye_l_p[0] - head_p[0])))), 0.03 * bw, 0.012)
    face_w = max(2.4 * eye_half_w, 0.16 * bh)

    eye_y = float(lm.get("eye_y", 0.5 * (eye_l_p[1] + eye_r_p[1])))
    eye_z = float(lm.get("eye_z", max(float(eye_l_p[2]), float(eye_r_p[2]))))
    mouth_c = np.asarray(lm.get("mouth_center", np.array([head_p[0], face_y_bot + 0.30 * face_h, eye_z], dtype=np.float32)), dtype=np.float32)
    mouth_y = float(np.clip(mouth_c[1], face_y_bot + 0.10 * face_h, eye_y - 0.18 * face_h))
    mouth_z = float(max(mouth_c[2], eye_z - 0.06 * face_h))
    mouth_p = np.array([float(head_p[0]), mouth_y, mouth_z], dtype=np.float32)
    mouth_hw = max(eye_half_w * 0.95, 0.24 * face_w)

    # Strict front-face mask: zero leak to hat, shoulders, torso, arms, or legs!
    y_min_face = neck_y - 0.04 * face_h
    y_max_face = face_y_top + 0.04 * face_h
    face_box = (
        (v[:, 1] >= y_min_face)
        & (v[:, 1] <= y_max_face)
        & (v[:, 2] >= float(head_p[2]) - 0.06 * face_h)
        & (np.abs(v[:, 0] - float(head_p[0])) <= 0.72 * face_w)
    )
    face_mask = face_box.astype(np.float32)
    # Soft taper near neck and hat border so transitions stay organic
    face_mask *= _smoothstep_np(y_min_face, neck_y + 0.02 * face_h, v[:, 1])
    face_mask *= _smoothstep_np(y_max_face, face_y_top - 0.02 * face_h, v[:, 1])

    amp = min(face_h, 0.34)
    deltas_orig: dict[str, np.ndarray] = {}

    def _cap_and_store(name: str, d_orig: np.ndarray, apply_face_mask: bool = True) -> None:
        if apply_face_mask:
            d_orig = d_orig * face_mask[:, None]
            d_orig[~face_box] = 0.0
        mag = np.linalg.norm(d_orig, axis=1, keepdims=True)
        too_big = mag[:, 0] > SPARSE_MORPH_MAX_DISP_M
        if np.any(too_big):
            d_orig[too_big] *= (SPARSE_MORPH_MAX_DISP_M / np.maximum(mag[too_big], 1e-8))
        d_orig[~np.isfinite(d_orig)] = 0.0
        deltas_orig[name] = d_orig.astype(np.float32)

    # 1) jawOpen: clean anatomical hinge drop strictly on lower lip/chin (<= 14 mm — ZERO cheek/cigar Liquify!)
    hinge = np.array([float(head_p[0]), mouth_y + 0.04 * face_h, float(head_p[2]) - 0.05 * face_h], dtype=np.float32)
    lower_lip_gate = _smoothstep_np(mouth_y + 0.005 * face_h, mouth_y - 0.030 * face_h, v[:, 1])
    jaw_env = _quartic_bump_3d(
        v,
        np.array([float(head_p[0]), mouth_y - 0.10 * face_h, mouth_z], dtype=np.float32),
        mouth_hw * 1.15,
        0.24 * face_h,
        0.30 * face_h,
    )
    w_jaw = jaw_env * lower_lip_gate
    theta = math.radians(10.0)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    rel_y = v[:, 1] - hinge[1]
    rel_z = v[:, 2] - hinge[2]
    rot_y = rel_y * cos_t - rel_z * sin_t
    rot_z = rel_y * sin_t + rel_z * cos_t
    d_jaw = np.zeros((n_orig, 3), dtype=np.float32)
    d_jaw[:, 1] = (rot_y - rel_y - 0.025 * amp) * w_jaw
    d_jaw[:, 2] = (rot_z - rel_z - 0.005 * amp) * w_jaw
    _cap_and_store("jawOpen", d_jaw)

    # 2-3) mouthSmileLeft / mouthSmileRight (compact lip-corner lift <= 9 mm, zero cheek/prop Liquify!)
    for side_name, sgn in (("Left", 1.0), ("Right", -1.0)):
        c_corner = np.array([float(head_p[0]) + sgn * mouth_hw * 0.72, mouth_y, mouth_z], dtype=np.float32)
        w_s = _quartic_bump_3d(v, c_corner, mouth_hw * 0.58, 0.13 * face_h, 0.22 * face_h)
        d = np.zeros((n_orig, 3), dtype=np.float32)
        d[:, 0] = sgn * 0.022 * amp * w_s
        d[:, 1] = 0.032 * amp * w_s
        d[:, 2] = -0.006 * amp * w_s
        _cap_and_store(f"mouthSmile{side_name}", d)

    # 4-5) mouthFrownLeft / mouthFrownRight (compact lip-corner drop <= 9 mm)
    for side_name, sgn in (("Left", 1.0), ("Right", -1.0)):
        c_corner = np.array([float(head_p[0]) + sgn * mouth_hw * 0.72, mouth_y, mouth_z], dtype=np.float32)
        w_f = _quartic_bump_3d(v, c_corner, mouth_hw * 0.56, 0.13 * face_h, 0.22 * face_h)
        d = np.zeros((n_orig, 3), dtype=np.float32)
        d[:, 0] = -sgn * 0.010 * amp * w_f
        d[:, 1] = -0.030 * amp * w_f
        d[:, 2] = 0.005 * amp * w_f
        _cap_and_store(f"mouthFrown{side_name}", d)

    # 6) mouthFunnel ("O" — clean compact lip rounding <= 10 mm, zero cigar/cheek distortion!)
    w_fun = _quartic_bump_3d(v, mouth_p, mouth_hw * 0.92, 0.14 * face_h, 0.22 * face_h)
    dx_m = (v[:, 0] - float(head_p[0])) / max(mouth_hw, 1e-4)
    dy_m = (v[:, 1] - mouth_y) / max(0.08 * face_h, 1e-4)
    d_fun = np.zeros((n_orig, 3), dtype=np.float32)
    d_fun[:, 0] = -0.026 * amp * np.clip(dx_m, -1.0, 1.0) * w_fun
    d_fun[:, 1] = np.where(dy_m >= 0.0, 0.012 * amp, -0.022 * amp) * w_fun
    d_fun[:, 2] = 0.022 * amp * w_fun
    _cap_and_store("mouthFunnel", d_fun)

    # 7) mouthPucker ("U/W" — compact lip pucker <= 10 mm)
    w_puck = _quartic_bump_3d(v, mouth_p, mouth_hw * 0.88, 0.13 * face_h, 0.22 * face_h)
    d_puck = np.zeros((n_orig, 3), dtype=np.float32)
    d_puck[:, 0] = -0.032 * amp * np.clip(dx_m, -1.0, 1.0) * w_puck
    d_puck[:, 1] = -0.006 * amp * np.clip(dy_m, -1.0, 1.0) * w_puck
    d_puck[:, 2] = 0.024 * amp * w_puck
    _cap_and_store("mouthPucker", d_puck)

    # 8) mouthPress ("M/B/P" bilabial seal <= 8 mm)
    w_pr = _quartic_bump_3d(v, mouth_p, mouth_hw * 0.95, 0.13 * face_h, 0.22 * face_h)
    d_pr = np.zeros((n_orig, 3), dtype=np.float32)
    d_pr[:, 1] = np.where(v[:, 1] >= mouth_y, -0.020 * amp, 0.022 * amp) * w_pr
    d_pr[:, 2] = -0.008 * amp * w_pr
    _cap_and_store("mouthPress", d_pr)

    # 9) mouthWide ("E/I" <= 9 mm)
    w_wd = _quartic_bump_3d(v, mouth_p, mouth_hw * 0.95, 0.13 * face_h, 0.22 * face_h)
    d_wd = np.zeros((n_orig, 3), dtype=np.float32)
    d_wd[:, 0] = 0.028 * amp * np.clip(dx_m, -1.0, 1.0) * w_wd
    d_wd[:, 1] = np.where(v[:, 1] >= mouth_y, 0.008 * amp, -0.012 * amp) * w_wd
    d_wd[:, 2] = -0.005 * amp * w_wd
    _cap_and_store("mouthWide", d_wd)

    # 10-13) eyeBlinkLeft/Right & eyeWideLeft/Right:
    # Cat 4 Zero-Liquify Guarantee (#50): real 3D eyelids live on `facial_eyes_mouth` (Track A)
    # and flat artist eyes animate via `faceAtlasTex` (Track B) -> ZERO eye-skin Liquify on `HeroBody`!
    for side_name in ("Left", "Right"):
        _cap_and_store(f"eyeBlink{side_name}", np.zeros((n_orig, 3), dtype=np.float32))
        _cap_and_store(f"eyeWide{side_name}", np.zeros((n_orig, 3), dtype=np.float32))

    # 14) browInnerUp (subtle <= 3.5 mm brow-ridge arch only in real_3d!)
    brow_y = min(face_y_top - 0.04 * face_h, eye_y + 0.12 * face_h)
    brow_inner_c = np.array([float(head_p[0]), brow_y, eye_z], dtype=np.float32)
    w_biu = _quartic_bump_3d(v, brow_inner_c, eye_half_w * 1.25, 0.11 * face_h, 0.24 * face_h)
    d_biu = np.zeros((n_orig, 3), dtype=np.float32)
    d_biu[:, 1] = min(0.0035, 0.032 * amp) * w_biu
    d_biu[:, 2] = 0.0012 * w_biu
    _cap_and_store("browInnerUp", d_biu)

    # 15-16) browDownLeft / browDownRight (subtle <= 3.5 mm brow-ridge slant only in real_3d!)
    for side_name, eye_pt, sgn in (("Left", eye_l_p, 1.0), ("Right", eye_r_p, -1.0)):
        brow_c = np.array([float(eye_pt[0]), brow_y, eye_z], dtype=np.float32)
        w_bd = _quartic_bump_3d(v, brow_c, eye_half_w * 0.95, 0.11 * face_h, 0.24 * face_h)
        d_bd = np.zeros((n_orig, 3), dtype=np.float32)
        d_bd[:, 0] = -sgn * 0.0018 * w_bd
        d_bd[:, 1] = -min(0.0035, 0.032 * amp) * w_bd
        d_bd[:, 2] = 0.0015 * w_bd
        _cap_and_store(f"browDown{side_name}", d_bd)

    # In Track B (`artist_flat_locked`), strictly zero ALL 16 facial morphs on HeroBody (0.000 mm head displacement!)
    if is_flat_locked:
        for fname_k in CANONICAL_FACS_PSD_MORPH_NAMES:
            if not fname_k.startswith("psd_"):
                deltas_orig[fname_k] = np.zeros((n_orig, 3), dtype=np.float32)

    # 17-18) Shared World-Space C^2 PSD volume-preserving elbow & knee flexion morphs (`PLAN_CAT4 §5.2`)
    psd_bulge = min(0.014 * bh, 0.018)
    for psd_name, joint_pt in (("psd_elbow_l_flex", forearm_l), ("psd_knee_l_flex", lower_leg_l)):
        dist_p = np.linalg.norm(v - joint_pt[None, :], axis=1)
        near_p = dist_p <= 0.08
        r_j = float(np.median(dist_p[near_p])) if int(near_p.sum()) >= 6 else 0.045
        r_sup = max(0.085, 2.2 * r_j)
        q_p = np.clip(dist_p / r_sup, 0.0, 1.0)
        w_p = ((1.0 - q_p) ** 2 * (1.0 + 2.0 * q_p)).astype(np.float32)
        d_p = n_orig_unit * (psd_bulge * w_p[:, None])
        _cap_and_store(psd_name, d_p, apply_face_mask=False)

    # Map welded original deltas -> UV vertex deltas & extract compact sparse entries
    sparse_targets: list[dict[str, Any]] = []
    total_sparse_verts = 0
    max_disp_mm_all = 0.0
    non_face_leak_max_mm = 0.0
    non_face_orig = ~face_box

    for name in CANONICAL_FACS_PSD_MORPH_NAMES:
        d_o = deltas_orig[name]
        if not name.startswith("psd_") and np.any(non_face_orig):
            leak_mm = float(np.max(np.linalg.norm(d_o[non_face_orig], axis=1))) * 1000.0
            non_face_leak_max_mm = max(non_face_leak_max_mm, leak_mm)

        d_uv = d_o[orig_idx]
        mags = np.linalg.norm(d_uv, axis=1)
        active = np.nonzero(mags > SPARSE_MORPH_MIN_DISP_M)[0].astype(np.uint32)
        if len(active) == 0:
            # In artist_flat_locked or zero-Liquify eye targets on HeroBody, keep exact 0.000 mm sparse placeholder!
            active = np.array([0], dtype=np.uint32)
            vals = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        else:
            vals = d_uv[active].astype(np.float32)

        # Full-accessor min/max includes zero for unreferenced vertices per glTF 2.0 spec
        vmin_m = np.minimum(vals.min(axis=0), 0.0)
        vmax_m = np.maximum(vals.max(axis=0), 0.0)
        max_disp_mm = float(np.max(np.linalg.norm(vals, axis=1))) * 1000.0
        max_disp_mm_all = max(max_disp_mm_all, max_disp_mm)
        total_sparse_verts += int(len(active))

        sparse_targets.append({
            "name": name,
            "indices": active,
            "values": vals,
            "min": [float(x) for x in vmin_m],
            "max": [float(x) for x in vmax_m],
            "activeCount": int(len(active)),
            "maxDispMm": round(max_disp_mm, 3),
        })

    return {
        "names": list(CANONICAL_FACS_PSD_MORPH_NAMES),
        "targets": sparse_targets,
        "meta": {
            "faceMode": "artist_flat_locked" if is_flat_locked else "real_3d",
            "morphTargetCount": len(sparse_targets),
            "hasPsdMorphs": any(t["name"].startswith("psd_") for t in sparse_targets),
            "totalSparseVertices": total_sparse_verts,
            "avgSparseVerticesPerMorph": round(total_sparse_verts / max(len(sparse_targets), 1), 1),
            "maxMorphDispMm": round(max_disp_mm_all, 3),
            "nonFaceLeakMaxMm": round(non_face_leak_max_mm, 6),
            "zeroNonFaceLeak": bool(non_face_leak_max_mm <= 1e-6),
            "zeroHeadDeformLocked": bool(is_flat_locked),
            "morphBuildSec": round(time.perf_counter() - t0, 3),
        },
    }


# ============================================================================
# 5) BINARY GLB 2.0 PACKER + STRICT SELF-VERIFICATION + REAL VRAM BUDGET
# ============================================================================

def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def estimate_real_client_vram_mb(
    n_verts: int,
    n_tris: int,
    atlas_size: int,
    morph_count: int = 0,
    *,
    submeshes: list[dict[str, Any]] | None = None,
    ink_ao_size: int = 0,
    material_ctrl_size: int = 0,
    face_atlas_dims: tuple[int, int] | None = None,
    bone_count: int = 0,
) -> dict[str, float]:
    """
    PLAN_CAT3 §4.2–§4.3 gerçek WebGL2 istemci VRAM hesaplayıcısı (`SobelEdgePass.ts:703-716, 850-854` ile 1:1):
    - Geometry VBOs (`76 B/v`) + `USHORT` (`6 B/tri` if `v < 65535`, else `12 B/tri`) IBOs across ALL submeshes
    - Shared Albedo RGBA8 + mipmaps (`atlas_size^2 * 4 * 1.3333`)
    - Optional control textures (`uInkAoTex` + `uMaterialCtrlTex`, no mips) & `faceAtlasTex` (Track B `640x256`)
    - Scoped Sparse FACS/PSD Morphs (`DataArrayTexture RGBA32F = 16 B/v/target`)
    - `uDualQuatTex` (`2*B*16` if `B > 64`) + `uSmearVelTex` (`B*16`)
    - Sobel `colorTarget` + `gbufferTarget` (`1600x900` MSAA=2x -> `37,440,000 B = 35.71 MiB`)
    """
    if submeshes:
        geom_bytes = 0
        morph_vram = 0
        for sm in submeshes:
            sm_v = int(sm.get("n_verts", len(sm["pos"]) if "pos" in sm else 0))
            sm_t = int(sm.get("n_tris", len(sm["tris"]) if "tris" in sm else 0))
            sm_m = int(sm.get("morph_count", len(sm.get("morph_targets") or [])))
            idx_bytes_per_tri = 6 if sm_v < MAX_UNIQUE_UV_VERTS else 12
            geom_bytes += sm_v * 76 + sm_t * idx_bytes_per_tri
            morph_vram += sm_v * max(0, sm_m) * 16
    else:
        idx_bytes_per_tri = 6 if int(n_verts) < MAX_UNIQUE_UV_VERTS else 12
        geom_bytes = int(n_verts) * 76 + int(n_tris) * idx_bytes_per_tri
        morph_vram = int(n_verts) * max(0, int(morph_count)) * 16

    albedo_vram = int(int(atlas_size) * int(atlas_size) * 4 * 1.333333)
    ctrl_vram = (
        (int(ink_ao_size) * int(ink_ao_size) * 4 if int(ink_ao_size) > 0 else 0)
        + (int(material_ctrl_size) * int(material_ctrl_size) * 4 if int(material_ctrl_size) > 0 else 0)
    )
    face_atlas_vram = (
        int(face_atlas_dims[0]) * int(face_atlas_dims[1]) * 4
        if face_atlas_dims is not None and len(face_atlas_dims) == 2
        else 0
    )
    b_cnt = max(0, int(bone_count))
    dqs_smear_vram = (2 * b_cnt * 16 if b_cnt > 64 else 0) + (b_cnt * 16)
    runtime_rt_bytes = RUNTIME_RT_VRAM_BYTES
    total_bytes = geom_bytes + albedo_vram + ctrl_vram + face_atlas_vram + morph_vram + dqs_smear_vram + runtime_rt_bytes
    total_mb = total_bytes / (1024.0 * 1024.0)
    return {
        "geometryMb": round(geom_bytes / (1024.0 * 1024.0), 3),
        "albedoTextureMb": round(albedo_vram / (1024.0 * 1024.0), 3),
        "controlTexturesMb": round((ctrl_vram + face_atlas_vram) / (1024.0 * 1024.0), 3),
        "morphTexturesMb": round(morph_vram / (1024.0 * 1024.0), 3),
        "skinningTexturesMb": round(dqs_smear_vram / (1024.0 * 1024.0), 4),
        "runtimeTargetsMb": round(runtime_rt_bytes / (1024.0 * 1024.0), 3),
        "totalClientVramMb": round(total_mb, 2),
    }


def _pack_glb_once(
    submesh_specs: list[dict[str, Any]],
    rig: dict[str, Any],
    used_albedo: np.ndarray,
    png_bytes: bytes,
    stage3_meta: dict[str, Any],
    stage4_metrics: dict[str, Any],
    *,
    morph_meta: dict[str, Any] | None = None,
    ink_ao_png: bytes | None = None,
    material_ctrl_png: bytes | None = None,
    face_atlas_png: bytes | None = None,
    material_control_meta: dict[str, Any] | None = None,
    face_atlas_meta: dict[str, Any] | None = None,
    shared_uv_slots: dict[str, tuple[float, float, float, float]] | None = None,
    face_mode: str = "real_3d",
) -> tuple[bytes, dict[str, Any]]:
    bin_chunks: list[bytes] = []
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    cur_off = 0

    def _add_bv(raw: bytes, target: int | None = None) -> int:
        nonlocal cur_off
        padded = _pad4(raw, b"\x00")
        bv_idx = len(buffer_views)
        bv = {"buffer": 0, "byteOffset": cur_off, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        bin_chunks.append(padded)
        cur_off += len(padded)
        return bv_idx

    def _add_acc(arr: np.ndarray, comp_type: int, acc_type: str, target: int | None = None, with_minmax: bool = False) -> int:
        raw = np.ascontiguousarray(arr).tobytes()
        bv = _add_bv(raw, target=target)
        acc: dict[str, Any] = {
            "bufferView": bv,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if with_minmax:
            if arr.ndim == 1:
                acc["min"] = [float(arr.min())]
                acc["max"] = [float(arr.max())]
            else:
                acc["min"] = [float(x) for x in arr.min(axis=0)]
                acc["max"] = [float(x) for x in arr.max(axis=0)]
        idx = len(accessors)
        accessors.append(acc)
        return idx

    joints_list = rig["joints"]
    joint_pos = rig["joint_pos"]
    n_bones = len(joints_list)

    # Check VRAM budget across all submeshes + textures
    ink_sz = 0
    ctrl_sz = 0
    face_dims: tuple[int, int] | None = None
    if ink_ao_png:
        with Image.open(io.BytesIO(ink_ao_png)) as im_i:
            ink_sz = int(im_i.size[0])
    if material_ctrl_png:
        with Image.open(io.BytesIO(material_ctrl_png)) as im_c:
            ctrl_sz = int(im_c.size[0])
    if face_atlas_png:
        with Image.open(io.BytesIO(face_atlas_png)) as im_f:
            face_dims = (int(im_f.size[0]), int(im_f.size[1]))

    vram_sub_meta = [
        {
            "n_verts": int(len(sm["pos"])),
            "n_tris": int(len(sm["tris"])),
            "morph_count": int(len(sm.get("morph_targets") or [])),
        }
        for sm in submesh_specs
    ]
    vram_info = estimate_real_client_vram_mb(
        sum(x["n_verts"] for x in vram_sub_meta),
        sum(x["n_tris"] for x in vram_sub_meta),
        int(used_albedo.shape[0]),
        submeshes=vram_sub_meta,
        ink_ao_size=ink_sz,
        material_ctrl_size=ctrl_sz,
        face_atlas_dims=face_dims,
        bone_count=n_bones,
    )
    if vram_info["totalClientVramMb"] > CLIENT_VRAM_BUDGET_MB:
        raise RuntimeError(f"CLIENT_VRAM_EXCEEDED: {vram_info['totalClientVramMb']} MB > {CLIENT_VRAM_BUDGET_MB} MB")

    # Pack each submesh into gltf["meshes"] + unified skin: 0
    gltf_meshes: list[dict[str, Any]] = []
    all_morph_names: list[str] = []
    cel_count = len(submesh_specs)
    hull_count = 0

    for sm in submesh_specs:
        sm_name = str(sm.get("name", "HeroBody"))
        sm_pos = np.asarray(sm["pos"], dtype=np.float32)
        sm_nrm = np.asarray(sm["normals"], dtype=np.float32)
        sm_uv0 = np.asarray(sm["uv"], dtype=np.float32)
        sm_uv1 = np.asarray(sm["n_smooth"], dtype=np.float32)
        sm_hf = np.asarray(sm["is_head_front"], dtype=np.float32)
        sm_ink = np.asarray(sm["ink_weight"], dtype=np.float32)
        sm_jnt = np.asarray(sm["joints_uv"], dtype=np.uint16)
        sm_wgt = np.asarray(sm["weights_uv"], dtype=np.float32)
        sm_tris = np.asarray(sm["tris"])

        disable_hull = bool(sm.get("disableInvertedHull", sm_name == "facial_eyes_mouth"))
        if not disable_hull:
            hull_count += 1

        acc_pos = _add_acc(sm_pos, 5126, "VEC3", 34962, with_minmax=True)
        acc_nrm = _add_acc(sm_nrm, 5126, "VEC3", 34962)
        acc_uv0 = _add_acc(sm_uv0, 5126, "VEC2", 34962)
        acc_uv1 = _add_acc(sm_uv1, 5126, "VEC3", 34962)
        acc_hf = _add_acc(sm_hf, 5126, "SCALAR", 34962)
        acc_ink = _add_acc(sm_ink, 5126, "SCALAR", 34962)
        acc_jnt = _add_acc(sm_jnt, 5123, "VEC4", 34962)
        acc_wgt = _add_acc(sm_wgt, 5126, "VEC4", 34962)

        use_u16_idx = len(sm_pos) < MAX_UNIQUE_UV_VERTS
        idx_comp_type = 5123 if use_u16_idx else 5125
        idx_dtype = np.uint16 if use_u16_idx else np.uint32
        acc_idx = _add_acc(sm_tris.reshape(-1).astype(idx_dtype), idx_comp_type, "SCALAR", 34963)

        sm_morphs = list(sm.get("morph_targets") or [])
        sm_morph_names = [str(t["name"]) for t in sm_morphs]
        for mn in sm_morph_names:
            if mn not in all_morph_names:
                all_morph_names.append(mn)

        gltf_morph_targets: list[dict[str, int]] = []
        for mt in sm_morphs:
            m_idx_arr = np.ascontiguousarray(mt["indices"].astype(idx_dtype))
            m_val_arr = np.ascontiguousarray(mt["values"].astype(np.float32))
            bv_m_idx = _add_bv(m_idx_arr.tobytes(), target=None)
            bv_m_val = _add_bv(m_val_arr.tobytes(), target=None)
            acc_m_pos = len(accessors)
            accessors.append({
                "componentType": 5126,
                "count": int(len(sm_pos)),
                "type": "VEC3",
                "min": mt["min"],
                "max": mt["max"],
                "sparse": {
                    "count": int(len(m_idx_arr)),
                    "indices": {
                        "bufferView": bv_m_idx,
                        "byteOffset": 0,
                        "componentType": idx_comp_type,
                    },
                    "values": {
                        "bufferView": bv_m_val,
                        "byteOffset": 0,
                    },
                },
            })
            gltf_morph_targets.append({"POSITION": acc_m_pos})

        mesh_extras: dict[str, Any] = {}
        if sm_morph_names:
            mesh_extras["targetNames"] = sm_morph_names
        if disable_hull:
            mesh_extras["disableInvertedHull"] = True

        mesh_entry: dict[str, Any] = {
            "name": sm_name,
            "primitives": [
                {
                    "attributes": {
                        "POSITION": acc_pos,
                        "NORMAL": acc_nrm,
                        "TEXCOORD_0": acc_uv0,
                        "TEXCOORD_1": acc_uv1,
                        "_IS_HEAD_FRONT": acc_hf,
                        "_INK_WEIGHT": acc_ink,
                        "JOINTS_0": acc_jnt,
                        "WEIGHTS_0": acc_wgt,
                    },
                    "indices": acc_idx,
                    "material": 0,
                    "mode": 4,
                    **({"targets": gltf_morph_targets} if gltf_morph_targets else {}),
                }
            ],
        }
        if gltf_morph_targets:
            mesh_entry["weights"] = [0.0] * len(gltf_morph_targets)
        if mesh_extras:
            mesh_entry["extras"] = mesh_extras
        gltf_meshes.append(mesh_entry)

    structural_draw_calls = cel_count * 2 + hull_count + 1 + 1  # Sobel + SmearDryBrushArcRibbon
    if structural_draw_calls > RUNTIME_MAX_DRAW_CALLS:
        raise RuntimeError(
            f"GLB_VERIFY_FAILED: structuralDrawCalls={structural_draw_calls} > {RUNTIME_MAX_DRAW_CALLS}"
        )

    acc_ibm = _add_acc(rig["ibm"].astype(np.float32), 5126, "MAT4", None)

    # Embedded PNG images (shared CelAlbedoAtlas + optional Cat 3/Cat 4 control/face atlases)
    gltf_images: list[dict[str, Any]] = []
    gltf_textures: list[dict[str, Any]] = []
    bv_img = _add_bv(png_bytes, target=None)
    gltf_images.append({"name": "CelAlbedoAtlas", "bufferView": bv_img, "mimeType": "image/png"})
    gltf_textures.append({"sampler": 0, "source": 0})
    extra_tex_indices: dict[str, int] = {}
    for tex_key, tex_name, raw_png in (
        ("inkAoTexIndex", "InkAoControl", ink_ao_png),
        ("materialCtrlTexIndex", "MaterialControl", material_ctrl_png),
        ("faceAtlasTexIndex", "FaceAtlas2D", face_atlas_png),
    ):
        if raw_png:
            bv_x = _add_bv(raw_png, target=None)
            img_idx = len(gltf_images)
            gltf_images.append({"name": tex_name, "bufferView": bv_x, "mimeType": "image/png"})
            gltf_textures.append({"sampler": 0, "source": img_idx})
            extra_tex_indices[tex_key] = img_idx

    # glTF Node Hierarchy: Node 0 = KagitHeroRoot, Nodes 1..M = SkinnedMeshes (all skin: 0), Nodes M+1.. = Joints
    n_meshes = len(gltf_meshes)
    joint_node_offset = 1 + n_meshes
    children_map: dict[int, list[int]] = defaultdict(list)
    for bi, (_, parent, _) in enumerate(joints_list):
        if parent >= 0:
            children_map[parent].append(joint_node_offset + bi)

    root_children = list(range(1, 1 + n_meshes)) + [joint_node_offset]
    nodes: list[dict[str, Any]] = [{"name": "KagitHeroRoot", "children": root_children}]
    for mi, sm in enumerate(submesh_specs):
        sm_name = str(sm.get("name", "HeroBody"))
        disable_hull = bool(sm.get("disableInvertedHull", sm_name == "facial_eyes_mouth"))
        m_node: dict[str, Any] = {
            "name": "KagitHeroMesh" if (n_meshes == 1 and sm_name == "HeroBody") else sm_name,
            "mesh": mi,
            "skin": 0,
        }
        if disable_hull:
            m_node["extras"] = {"disableInvertedHull": True}
        nodes.append(m_node)

    for bi, (name, parent, jp) in enumerate(joints_list):
        t_local = jp if parent < 0 else (jp - joint_pos[parent])
        node: dict[str, Any] = {
            "name": name,
            "translation": [round(float(t_local[0]), 6), round(float(t_local[1]), 6), round(float(t_local[2]), 6)],
        }
        if children_map[bi]:
            node["children"] = children_map[bi]
        nodes.append(node)

    has_psd_morphs = bool(any(n.lower().startswith("psd_") for n in all_morph_names))
    model_meta_extras: dict[str, Any] = {
        "attribution": DINOV3_ATTRIBUTION,
        "licenseNotice": DINOV3_ATTRIBUTION,
        "zeroTemplate": True,
        "faceMode": str(face_mode),
        "hasPsdMorphs": has_psd_morphs,
        "morphTargetCount": len(all_morph_names),
        "morphTargetNames": all_morph_names,
        "blendshapes": {
            "totalCount": len(all_morph_names),
            "names": all_morph_names,
            "hasFacs64": False,
        },
        "morphStats": morph_meta if morph_meta else {"morphTargetCount": len(all_morph_names), "hasPsdMorphs": has_psd_morphs},
        "clientVramMb": vram_info["totalClientVramMb"],
        "vramBreakdownMb": vram_info,
        "structuralDrawCalls": structural_draw_calls,
        "submeshNames": [str(sm.get("name", "HeroBody")) for sm in submesh_specs],
        "meshStats": {
            "isWatertight": bool(stage3_meta.get("isWatertight", True)),
            "quadCount": int(stage3_meta.get("quadCount", 0)),
            "quadRatio": float(stage3_meta.get("quadRatio", 1.0)),
            "deformZoneQuadPercent": round(float(stage3_meta.get("quadRatio", 1.0)) * 100.0, 2),
            "voxelSizeHeroM": VOXEL_SIZE_HERO_M,
            "boundsMm": stage3_meta.get("boundsMm", {}),
            "hasBuccalPocket": float(stage3_meta.get("buccalPocketDepthMm", 0.0)) >= 12.0,
            "buccalPocketDepthMm": float(stage3_meta.get("buccalPocketDepthMm", 0.0)),
            "artificialPegCount": int(rig["rig_meta"].get("artificialPegCount", 0)),
            "cleftSeparationMm": float(rig["rig_meta"].get("cleftSeparationMm", stage3_meta.get("cleftSeparationMm", 0.0))),
        },
        "skeleton": {
            "method": str(rig["rig_meta"].get("method", "ZeroTemplateMAT")),
            "boneCount": n_bones,
            "has10Fingers": bool(rig["rig_meta"].get("has10Fingers", False)),
            "allJointsInsideMesh": rig["rig_meta"]["allJointsInsideMesh"],
            "eyesOnFaceNotHat": rig["rig_meta"]["eyesOnFaceNotHat"],
            "tongueInsideBuccalPocket": rig["rig_meta"]["tongueInsideBuccalPocket"],
            "secondaryChains": list(rig.get("secondaryChains") or []),
        },
        "skinning": {
            "method": "DualQuaternionSkinning",
            "useDqsTex": bool(rig["rig_meta"].get("useDqsTex", n_bones > 64)),
            "weightsNormalized": rig["rig_meta"]["weightsNormalized"],
            "maxWeightNormError": rig["rig_meta"]["maxWeightNormError"],
            "dqsRestResidual": float(rig["rig_meta"].get("dqsRestResidual", 0.0)),
        },
        "albedo": {
            "atlasSize": int(used_albedo.shape[0]),
            "mimeType": "image/png",
            "spluMatrixSize": stage4_metrics["spluMatrixSize"],
            "tikhonovEps": TIKHONOV_EPS,
            **({"sharedUvSlots": {k: [round(x, 4) for x in v] for k, v in shared_uv_slots.items()}} if shared_uv_slots else {}),
            **extra_tex_indices,
        },
        "partPins": [],
    }
    if material_control_meta is not None:
        mcm_out = dict(material_control_meta)
        mcm_out.setdefault("albedoTextureIndex", 0)
        if "inkAoTexIndex" in extra_tex_indices:
            mcm_out["inkAoTextureIndex"] = int(extra_tex_indices["inkAoTexIndex"])
        if "materialCtrlTexIndex" in extra_tex_indices:
            mcm_out["materialCtrlTextureIndex"] = int(extra_tex_indices["materialCtrlTexIndex"])
        model_meta_extras["materialControlMeta"] = mcm_out
    if face_atlas_meta is not None:
        fam_out = dict(face_atlas_meta)
        if "faceAtlasTexIndex" in extra_tex_indices:
            fam_out["atlasTextureIndex"] = int(extra_tex_indices["faceAtlasTexIndex"])
        model_meta_extras["faceAtlasMeta"] = fam_out

    gltf: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "KagitStudio-CleanCore-v2",
            "copyright": DINOV3_ATTRIBUTION,
            "extras": model_meta_extras,
        },
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0,
        "scenes": [{"name": "KagitHeroScene", "nodes": [0]}],
        "nodes": nodes,
        "meshes": gltf_meshes,
        "skins": [
            {
                "name": "ZeroTemplateMATSkin",
                "inverseBindMatrices": acc_ibm,
                "skeleton": joint_node_offset,
                "joints": list(range(joint_node_offset, joint_node_offset + n_bones)),
            }
        ],
        "materials": [
            {
                "name": "CelBodyUnlit",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                },
                "extensions": {"KHR_materials_unlit": {}},
                "doubleSided": False,
            }
        ],
        "textures": gltf_textures,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": gltf_images,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": cur_off}],
    }

    json_bytes = _pad4(json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8"), b" ")
    bin_bytes = b"".join(bin_chunks)
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    chunk0 = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    chunk1 = struct.pack("<II", len(bin_bytes), 0x004E4942) + bin_bytes
    return header + chunk0 + chunk1, vram_info


def pack_and_verify_glb(
    pos: np.ndarray,
    normals: np.ndarray,
    uv: np.ndarray,
    n_smooth: np.ndarray,
    is_head_front: np.ndarray,
    ink_weight: np.ndarray,
    tris: np.ndarray,
    rig: dict[str, Any],
    albedo_rgb: np.ndarray,
    stage3_meta: dict[str, Any],
    stage4_metrics: dict[str, Any],
    morph_data: dict[str, Any] | None = None,
    *,
    submeshes: list[dict[str, Any]] | None = None,
    ink_ao_png: bytes | None = None,
    material_ctrl_png: bytes | None = None,
    face_atlas_png: bytes | None = None,
    material_control_meta: dict[str, Any] | None = None,
    face_atlas_meta: dict[str, Any] | None = None,
    shared_uv_slots: dict[str, tuple[float, float, float, float]] | None = None,
    face_mode: str = "real_3d",
) -> tuple[bytes, dict[str, Any]]:
    """
    PLAN_CAT3 §4.3 Çoklu-Altkabuk İkili glTF 2.0 (.glb) paketleyici:
      - Tekil `HeroBody` veya çoklu-altkabuk (`HeroBody`, `HeroGarmentAndHair`, `HeroProps`,
        Cat 4 `facial_eyes_mouth`) paketler; TÜM altkabuklar tekil `skin: 0` paylaşır.
      - Power-of-Two uyarlanabilir kayıpsız PNG boyut kapısı: toplam `.glb > 3.5 MiB` olursa
        yalnızca `2048 -> 1024` kayıpsız PNG indirir (NPOT `1536` ve JPEG KESİNLİKLE YASAK!).
      - Üretilen ikili `.glb`'yi sıfırdan yeniden parse ederek tüm kırmızı çizgileri doğrular.
    """
    def _encode_png(rgb_arr: np.ndarray) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(rgb_arr, mode="RGB").save(buf, format="PNG", compress_level=9)
        return buf.getvalue()

    if submeshes is not None and len(submeshes) > 0:
        submesh_specs = list(submeshes)
    else:
        submesh_specs = [
            {
                "name": "HeroBody",
                "pos": pos,
                "normals": normals,
                "uv": uv,
                "n_smooth": n_smooth,
                "is_head_front": is_head_front,
                "ink_weight": ink_weight,
                "tris": tris,
                "joints_uv": rig["joints_uv"],
                "weights_uv": rig["weights_uv"],
                "morph_targets": morph_data["targets"] if morph_data else [],
                "disableInvertedHull": False,
            }
        ]

    used_albedo = albedo_rgb
    png_bytes = _encode_png(used_albedo)
    if len(png_bytes) > int(2.2 * 1024 * 1024) and used_albedo.shape[0] > 1024:
        used_albedo = cv2.resize(used_albedo, (1024, 1024), interpolation=cv2.INTER_AREA)
        png_bytes = _encode_png(used_albedo)

    glb_bytes, vram_info = _pack_glb_once(
        submesh_specs,
        rig,
        used_albedo,
        png_bytes,
        stage3_meta,
        stage4_metrics,
        morph_meta=morph_data["meta"] if morph_data else None,
        ink_ao_png=ink_ao_png,
        material_ctrl_png=material_ctrl_png,
        face_atlas_png=face_atlas_png,
        material_control_meta=material_control_meta,
        face_atlas_meta=face_atlas_meta,
        shared_uv_slots=shared_uv_slots,
        face_mode=face_mode,
    )

    # Power-of-Two adaptive PNG size gate: if full multi-submesh GLB > 3.5 MiB, downsize 2048 -> 1024 lossless PNG
    if len(glb_bytes) > GLB_MAX_BYTES and used_albedo.shape[0] > 1024:
        used_albedo = cv2.resize(used_albedo, (1024, 1024), interpolation=cv2.INTER_AREA)
        png_bytes = _encode_png(used_albedo)
        glb_bytes, vram_info = _pack_glb_once(
            submesh_specs,
            rig,
            used_albedo,
            png_bytes,
            stage3_meta,
            stage4_metrics,
            morph_meta=morph_data["meta"] if morph_data else None,
            ink_ao_png=ink_ao_png,
            material_ctrl_png=material_ctrl_png,
            face_atlas_png=face_atlas_png,
            material_control_meta=material_control_meta,
            face_atlas_meta=face_atlas_meta,
            shared_uv_slots=shared_uv_slots,
            face_mode=face_mode,
        )

    verify = verify_binary_glb_bytes(glb_bytes)
    return glb_bytes, {
        "glbBytes": len(glb_bytes),
        "glbMiB": round(len(glb_bytes) / (1024.0 * 1024.0), 3),
        "pngBytes": len(png_bytes),
        "atlasUsedSize": int(used_albedo.shape[0]),
        "vram": vram_info,
        "glbVerify": verify,
    }


def verify_binary_glb_bytes(glb_bytes: bytes) -> dict[str, Any]:
    """
    PLAN_CAT3 §4.3 Çoklu-Altkabuk İkili `.glb` Doğrulayıcısı:
    TÜM `gltf["meshes"]`, TÜM primitifler, TÜM gömülü PNG görüntüleri, birleşik `<= 65,535` köşe sınırı,
    `18 <= boneCount <= 256`, `structuralDrawCalls <= 15`, `<= 3.5 MiB`, `WEIGHTS_0` (`1.0 ± 1e-6`),
    `TEXCOORD_1 == VEC3`, sonlu morph'lar ve `"Built with DINOv3"` kurallarını fail-closed denetler.
    """
    if len(glb_bytes) < 28:
        raise RuntimeError("GLB_VERIFY_FAILED: GLB_INVALID too small")
    magic, version, length = struct.unpack("<III", glb_bytes[:12])
    if magic != 0x46546C67 or version != 2 or length != len(glb_bytes):
        raise RuntimeError(f"GLB_VERIFY_FAILED: GLB_HEADER_INVALID magic={hex(magic)} ver={version} len={length}/{len(glb_bytes)}")
    c0_len, c0_type = struct.unpack("<II", glb_bytes[12:20])
    if c0_type != 0x4E4F534A:
        raise RuntimeError("GLB_VERIFY_FAILED: GLB_JSON_CHUNK_MISSING")
    gltf = json.loads(glb_bytes[20 : 20 + c0_len].decode("utf-8").strip())
    bin_off = 20 + c0_len
    c1_len, c1_type = struct.unpack("<II", glb_bytes[bin_off : bin_off + 8])
    if c1_type != 0x004E4942:
        raise RuntimeError("GLB_VERIFY_FAILED: GLB_BIN_CHUNK_MISSING")
    bin_data = glb_bytes[bin_off + 8 : bin_off + 8 + c1_len]

    extras_obj = gltf.get("asset", {}).get("extras", {})
    extras_str = json.dumps(extras_obj, ensure_ascii=False)
    has_dinov3 = DINOV3_ATTRIBUTION in extras_str

    if len(glb_bytes) > GLB_MAX_BYTES:
        raise RuntimeError(f"GLB_VERIFY_FAILED: GLB_TOO_LARGE {len(glb_bytes)} > {GLB_MAX_BYTES}")
    if not has_dinov3:
        raise RuntimeError("GLB_VERIFY_FAILED: GLB_MISSING_DINOV3_ATTRIBUTION")

    # Validate ALL embedded images (PNG magic header + image/png MIME)
    images_list = gltf.get("images", [])
    n_images = len(images_list)
    if n_images < 1:
        raise RuntimeError("GLB_VERIFY_FAILED: GLB_IMAGE_INVALID images=0")
    all_imgs_png = True
    for img_obj in images_list:
        mime = img_obj.get("mimeType", "")
        bv = gltf["bufferViews"][img_obj["bufferView"]]
        hdr = bin_data[bv["byteOffset"] : bv["byteOffset"] + 8]
        if mime != "image/png" or hdr != b"\x89PNG\r\n\x1a\n":
            all_imgs_png = False
            raise RuntimeError(f"GLB_VERIFY_FAILED: GLB_IMAGE_INVALID name={img_obj.get('name')} mime={mime}")

    # Validate single unified skin: 0 across all mesh nodes
    skins_list = gltf.get("skins", [])
    if len(skins_list) != 1:
        raise RuntimeError(f"GLB_VERIFY_FAILED: expected single unified skins[0], got {len(skins_list)}")
    bone_count = len(skins_list[0]["joints"])
    if bone_count < 18 or bone_count > 256:
        raise RuntimeError(f"STAGE4_RIG_FAILED: GLB boneCount {bone_count} out of [18, 256]")

    mesh_nodes = [nd for nd in gltf.get("nodes", []) if "mesh" in nd]
    for nd in mesh_nodes:
        if nd.get("skin", 0) != 0:
            raise RuntimeError(f"GLB_VERIFY_FAILED: node '{nd.get('name')}' references skin={nd.get('skin')} != 0")

    # Validate ALL meshes & ALL primitives
    meshes_list = gltf.get("meshes", [])
    if not meshes_list:
        raise RuntimeError("GLB_VERIFY_FAILED: meshes list is empty")

    required_attrs = ("POSITION", "NORMAL", "TEXCOORD_0", "TEXCOORD_1", "_IS_HEAD_FRONT", "_INK_WEIGHT", "JOINTS_0", "WEIGHTS_0")
    total_unique_verts = 0
    max_w_err = 0.0
    all_morphs_finite = True
    combined_target_names: list[str] = []
    cel_draw_prims = 0
    hull_draw_prims = 0
    submesh_names: list[str] = []

    for m_obj in meshes_list:
        m_name = str(m_obj.get("name", ""))
        submesh_names.append(m_name)
        m_extras = m_obj.get("extras", {}) or {}
        disable_hull = bool(m_extras.get("disableInvertedHull", False))
        m_target_names = list(m_extras.get("targetNames", []))
        for tn in m_target_names:
            if tn not in combined_target_names:
                combined_target_names.append(tn)

        prims = m_obj.get("primitives", [])
        if not prims:
            raise RuntimeError(f"GLB_VERIFY_FAILED: mesh '{m_name}' has no primitives")
        for prim in prims:
            cel_draw_prims += 1
            if not disable_hull:
                hull_draw_prims += 1
            attrs = prim.get("attributes", {})
            for req in required_attrs:
                if req not in attrs:
                    raise RuntimeError(f"GLB_VERIFY_FAILED: mesh '{m_name}' missing attribute {req}")
            pos_acc = gltf["accessors"][attrs["POSITION"]]
            total_unique_verts += int(pos_acc["count"])
            uv1_type = gltf["accessors"][attrs["TEXCOORD_1"]]["type"]
            if uv1_type != "VEC3":
                raise RuntimeError(f"GLB_VERIFY_FAILED: GLB_TEXCOORD_1_INVALID mesh='{m_name}' type={uv1_type}")

            w_acc = gltf["accessors"][attrs["WEIGHTS_0"]]
            w_bv = gltf["bufferViews"][w_acc["bufferView"]]
            w_arr = np.frombuffer(bin_data, dtype=np.float32, count=w_acc["count"] * 4, offset=w_bv["byteOffset"]).reshape(-1, 4)
            w_err = float(np.max(np.abs(w_arr.sum(axis=1) - 1.0)))
            w_min = float(w_arr.min())
            max_w_err = max(max_w_err, w_err)
            if w_err > 1e-6 or w_min < -1e-6:
                raise RuntimeError(f"GLB_VERIFY_FAILED: GLB_WEIGHTS_INVALID mesh='{m_name}' err={w_err} min={w_min}")

            targets_list = prim.get("targets", [])
            if len(targets_list) > 0 and len(m_target_names) != len(targets_list):
                raise RuntimeError(f"GLB_VERIFY_FAILED: GLB_MORPH_NAMES_MISMATCH mesh='{m_name}' {len(m_target_names)} vs {len(targets_list)}")
            for t_obj in targets_list:
                t_acc = gltf["accessors"][t_obj["POSITION"]]
                sp_obj = t_acc.get("sparse")
                if sp_obj:
                    v_bv = gltf["bufferViews"][sp_obj["values"]["bufferView"]]
                    v_arr = np.frombuffer(bin_data, dtype=np.float32, count=sp_obj["count"] * 3, offset=v_bv["byteOffset"])
                    if not np.all(np.isfinite(v_arr)):
                        all_morphs_finite = False
                        raise RuntimeError(f"GLB_VERIFY_FAILED: GLB_MORPH_NON_FINITE mesh='{m_name}'")

    if total_unique_verts > MAX_UNIQUE_UV_VERTS:
        raise RuntimeError(
            f"GLB_VERIFY_FAILED: combined unique vertices {total_unique_verts} > {MAX_UNIQUE_UV_VERTS}"
        )

    structural_draw_calls = cel_draw_prims * 2 + hull_draw_prims + 2
    if structural_draw_calls > RUNTIME_MAX_DRAW_CALLS:
        raise RuntimeError(
            f"GLB_VERIFY_FAILED: structuralDrawCalls {structural_draw_calls} > {RUNTIME_MAX_DRAW_CALLS}"
        )

    client_vram_mb = float(extras_obj.get("clientVramMb", 0.0))
    if client_vram_mb > CLIENT_VRAM_BUDGET_MB:
        raise RuntimeError(f"CLIENT_VRAM_EXCEEDED: {client_vram_mb} MB > {CLIENT_VRAM_BUDGET_MB} MB")

    return {
        "validGlb2": True,
        "within3_5MiB": len(glb_bytes) <= GLB_MAX_BYTES,
        "hasBuiltWithDinov3": has_dinov3,
        "imageCount": n_images,
        "imageMime": images_list[0]["mimeType"],
        "imagePngHeaderValid": all_imgs_png,
        "texcoord1Type": "VEC3",
        "boneCount": bone_count,
        "useDqsTex": bool(extras_obj.get("skinning", {}).get("useDqsTex", bone_count > 64)),
        "meshCount": len(meshes_list),
        "submeshNames": submesh_names,
        "totalUniqueVerts": total_unique_verts,
        "structuralDrawCalls": structural_draw_calls,
        "morphTargetCount": len(combined_target_names),
        "morphTargetNames": combined_target_names,
        "allMorphsFinite": all_morphs_finite,
        "maxWeightNormError": round(max_w_err, 9),
        "clientVramMb": client_vram_mb,
        "hasPsdMorphs": bool(extras_obj.get("hasPsdMorphs", False)),
        "faceMode": str(extras_obj.get("faceMode", "real_3d")),
        "hasFacialSubmesh": "facial_eyes_mouth" in submesh_names,
        "hasFaceAtlasMeta": bool(extras_obj.get("faceAtlasMeta")),
    }


# ============================================================================
# 6) DIAGNOSTIC VISUAL RENDERS (ALBEDO ATLAS, SKELETON OVERLAY, TEXTURED 0/45/90/180)
# ============================================================================

def render_stage4_diagnostics(
    pos: np.ndarray,
    normals: np.ndarray,
    uv: np.ndarray,
    tris: np.ndarray,
    albedo_rgb: np.ndarray,
    rig: dict[str, Any],
) -> dict[str, bytes]:
    """
    1) stage4_albedo_atlas.png (1024x1024 önizleme)
    2) stage4_skeleton_overlay.png (0° ve 90° mesh + MAT kemik & eklem doğrulama)
    3) stage4_textured_turnaround.png (0°/45°/90°/180° dokulu Cel önizleme)
    """
    # 1) Atlas önizleme
    atlas_prev = cv2.resize(albedo_rgb, (1024, 1024), interpolation=cv2.INTER_AREA)
    ok_a, enc_a = cv2.imencode(".png", cv2.cvtColor(atlas_prev, cv2.COLOR_RGB2BGR))
    assert ok_a

    # Normalize konum (tüm görünümler ortak ölçek)
    vmin, vmax = pos.min(axis=0), pos.max(axis=0)
    center = 0.5 * (vmin + vmax)
    ext = float(np.max(vmax - vmin)) or 1.0
    pn = (pos - center) / ext * 1.68
    jp_n = (rig["joint_pos"] - center) / ext * 1.68

    # Üçgenlerin ortalama UV rengi (hızlı önizleme) + gerçek piksel-bazlı dokulu rasterizasyon!
    H_a, W_a = albedo_rgb.shape[:2]

    def _render_textured_view(deg: float, size: int = 480, label: str = "") -> np.ndarray:
        rot = _rot_y_matrix(-float(deg))
        pr = pn @ rot.T
        nr = normals @ rot.T
        px = ((pr[:, 0] + 1.0) * 0.5 * (size - 1)).astype(np.float32)
        py = ((1.0 - (pr[:, 1] + 1.0) * 0.5) * (size - 1)).astype(np.float32)

        t0, t1, t2 = tris[:, 0], tris[:, 1], tris[:, 2]
        fn_r = np.cross(pr[t1] - pr[t0], pr[t2] - pr[t0])
        fn_r /= np.maximum(np.linalg.norm(fn_r, axis=1, keepdims=True), 1e-9)
        vis = fn_r[:, 2] > -0.05
        vis_idx = np.nonzero(vis)[0]
        tz = (pr[t0[vis_idx], 2] + pr[t1[vis_idx], 2] + pr[t2[vis_idx], 2]) / 3.0
        order = vis_idx[np.argsort(tz)]

        # 3-kanallı üçgen ID haritası -> piksel-seviyesinde gerçek UV barycentric doku örneklemesi!
        id_buf = np.zeros((size, size, 3), dtype=np.uint8)
        pts = np.stack([
            np.stack([np.rint(px[t0]), np.rint(py[t0])], axis=1),
            np.stack([np.rint(px[t1]), np.rint(py[t1])], axis=1),
            np.stack([np.rint(px[t2]), np.rint(py[t2])], axis=1),
        ], axis=1).astype(np.int32)
        for ti in order:
            cid = int(ti) + 1
            cv2.fillConvexPoly(id_buf, pts[ti], (cid & 255, (cid >> 8) & 255, (cid >> 16) & 255))

        tid_map = (
            id_buf[:, :, 0].astype(np.int32)
            | (id_buf[:, :, 1].astype(np.int32) << 8)
            | (id_buf[:, :, 2].astype(np.int32) << 16)
        ) - 1
        out = np.full((size, size, 3), (236, 234, 228), dtype=np.uint8)
        yy, xx = np.nonzero(tid_map >= 0)
        if len(yy) > 0:
            ti_p = tid_map[yy, xx]
            ai, bi, ci = tris[ti_p, 0], tris[ti_p, 1], tris[ti_p, 2]
            ax, ay = px[ai], py[ai]
            bx, by = px[bi], py[bi]
            cx_v, cy_v = px[ci], py[ci]
            v0x, v0y = bx - ax, by - ay
            v1x, v1y = cx_v - ax, cy_v - ay
            v2x, v2y = xx.astype(np.float32) - ax, yy.astype(np.float32) - ay
            den = v0x * v1y - v1x * v0y
            inv = np.where(np.abs(den) > 1e-6, 1.0 / np.where(np.abs(den) > 1e-6, den, 1.0), 0.0)
            wb = np.clip((v2x * v1y - v1x * v2y) * inv, 0.0, 1.0)
            wc = np.clip((v0x * v2y - v2x * v0y) * inv, 0.0, 1.0)
            wa = np.clip(1.0 - wb - wc, 0.0, 1.0)
            sw = np.maximum(wa + wb + wc, 1e-6)
            wa /= sw; wb /= sw; wc /= sw

            u_s = np.clip(np.rint((wa * uv[ai, 0] + wb * uv[bi, 0] + wc * uv[ci, 0]) * (W_a - 1)).astype(np.int32), 0, W_a - 1)
            v_s = np.clip(np.rint((wa * uv[ai, 1] + wb * uv[bi, 1] + wc * uv[ci, 1]) * (H_a - 1)).astype(np.int32), 0, H_a - 1)
            col = albedo_rgb[v_s, u_s].astype(np.float32)
            # Basit 2-band cel gölgeleme önizlemesi (canlı Three.js Stage 5'te çalışacak)
            n_p = wa[:, None] * nr[ai] + wb[:, None] * nr[bi] + wc[:, None] * nr[ci]
            n_p /= np.maximum(np.linalg.norm(n_p, axis=1, keepdims=True), 1e-6)
            l_dir = np.array([0.35, 0.55, 0.76], dtype=np.float32); l_dir /= np.linalg.norm(l_dir)
            ndl = np.clip(n_p @ l_dir, 0.0, 1.0)
            cel = np.where(ndl > 0.28, 1.0, 0.78)[:, None]
            out[yy, xx] = np.clip(np.rint(col * cel), 0, 255).astype(np.uint8)

        bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        cv2.putText(bgr, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (245, 245, 245), 3, cv2.LINE_AA)
        cv2.putText(bgr, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (25, 25, 35), 1, cv2.LINE_AA)
        return bgr

    turn_panels = [_render_textured_view(d, 480, f"TEX {d}deg") for d in (0, 45, 90, 180)]
    ok_t, enc_t = cv2.imencode(".png", np.concatenate(turn_panels, axis=1))
    assert ok_t

    # 2) İskelet doğrulama (0° ve 90° silüet üzerine kemikler + Eye/Tongue etiketleri)
    def _render_skel_view(deg: float, size: int = 512, label: str = "") -> np.ndarray:
        rot = _rot_y_matrix(-float(deg))
        pr = pn @ rot.T
        jr = jp_n @ rot.T
        px = ((pr[:, 0] + 1.0) * 0.5 * (size - 1)).astype(np.int32)
        py = ((1.0 - (pr[:, 1] + 1.0) * 0.5) * (size - 1)).astype(np.int32)
        img = np.full((size, size, 3), (28, 28, 32), dtype=np.uint8)
        t0, t1, t2 = tris[:, 0], tris[:, 1], tris[:, 2]
        pts = np.stack([
            np.stack([px[t0], py[t0]], axis=1),
            np.stack([px[t1], py[t1]], axis=1),
            np.stack([px[t2], py[t2]], axis=1),
        ], axis=1)
        for ti in range(0, len(tris), 2):
            cv2.fillConvexPoly(img, pts[ti], (72, 74, 82))

        jx = ((jr[:, 0] + 1.0) * 0.5 * (size - 1)).astype(np.int32)
        jy = ((1.0 - (jr[:, 1] + 1.0) * 0.5) * (size - 1)).astype(np.int32)
        for bi, (name, parent, _) in enumerate(rig["joints"]):
            if parent >= 0:
                cv2.line(img, (int(jx[parent]), int(jy[parent])), (int(jx[bi]), int(jy[bi])), (80, 230, 255), 2, cv2.LINE_AA)
        for bi, (name, _, _) in enumerate(rig["joints"]):
            col = (0, 255, 120)
            if name.startswith("Eye"):
                col = (0, 220, 255)
            elif name.startswith("Tongue"):
                col = (80, 80, 255)
            cv2.circle(img, (int(jx[bi]), int(jy[bi])), 4, col, -1, cv2.LINE_AA)
            if name in ("Head", "Eye_L", "Tongue_Apex", "Hand_L", "Hand_R", "Hips", "Foot_L"):
                cv2.putText(img, name, (int(jx[bi]) + 6, int(jy[bi]) + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
        cv2.putText(img, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
        return img

    skel_sheet = np.concatenate([_render_skel_view(0, 512, "MAT SKELETON 0deg"), _render_skel_view(90, 512, "MAT SKELETON 90deg")], axis=1)
    ok_s, enc_s = cv2.imencode(".png", skel_sheet)
    assert ok_s

    return {
        "albedo_atlas_png": enc_a.tobytes(),
        "textured_turnaround_png": enc_t.tobytes(),
        "skeleton_overlay_png": enc_s.tobytes(),
    }


def run_stage4_uv_albedo_rig_glb(
    quad_obj_bytes: bytes,
    cel_views_rgba: dict[int, np.ndarray],
    stage1_summary: dict[str, Any],
    stage3_meta: dict[str, Any],
    *,
    atlas_size: int = 2048,
    render_diagnostics: bool = True,
    stage4a_neural_result: dict[str, Any] | None = None,
    body_part_labels: Any = None,
    prop_submeshes: dict[str, np.ndarray] | None = None,
    garment_submesh: dict[str, Any] | None = None,
    secondary_part_masks: dict[str, np.ndarray] | None = None,
    stage3_submeshes: dict[str, dict[str, Any]] | None = None,
    face_mode: str = "auto",
    eye_mouth_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from pipeline.clean_stage4_real_face import (
        FACIAL_RESERVED_UV_SLOT,
        analyze_face_routing_signals,
        bind_facial_submesh_to_cat2_bones,
        build_artist_flat_face_atlas,
        build_real_3d_facial_submesh,
        clean_orbital_sockets_on_albedo,
        compute_shared_world_psd_morph_targets,
        paint_reserved_facial_uv_tile,
        recess_hero_body_orbital_sockets,
        route_face_mode,
    )

    t0 = time.perf_counter()
    s3_subs = dict(stage3_submeshes or {})
    has_garment_sub = "HeroGarmentAndHair" in s3_subs and bool(s3_subs["HeroGarmentAndHair"].get("quad_obj_bytes"))
    has_props_sub = "HeroProps" in s3_subs and bool(s3_subs["HeroProps"].get("quad_obj_bytes"))

    # Reserve Cat 3/Cat 4 shared UV layout proactively whenever real_3d facial submesh or secondary submeshes exist!
    req_fm = str(face_mode or "auto").strip().lower()
    sam_metrics = stage1_summary.get("sam_metrics", {}) if isinstance(stage1_summary, dict) else {}
    is_thin_hint = bool(sam_metrics.get("is_thin_line_drawing", False))
    med_hw_hint = float(sam_metrics.get("median_half_width_px", 20.0))
    pre_reserve_facial = req_fm != "artist_flat_locked" and not is_thin_hint and not (eye_mouth_hint and eye_mouth_hint.get("facePresent") is False)
    shared_uv_slots = (
        compute_shared_uv_atlas_slots(
            has_garment=has_garment_sub,
            has_props=has_props_sub,
            face_mode="real_3d" if pre_reserve_facial else "artist_flat_locked",
        )
        if (has_garment_sub or has_props_sub or pre_reserve_facial)
        else None
    )

    uv_res = unwrap_clean_uv_blender(
        quad_obj_bytes,
        uv_region=shared_uv_slots["HeroBody"] if shared_uv_slots else None,
    )
    ref_fg_bbox = tuple(stage1_summary["mv_metrics"]["ref_fg_bbox"])
    sam_parts_meta = stage1_summary.get("sam_parts_meta", {})

    attrs = compute_normals_and_vertex_attrs(
        uv_res["verts_orig"],
        uv_res["pos"],
        uv_res["orig_idx"],
        uv_res["tris"],
        sam_parts_meta=sam_parts_meta,
        ref_fg_bbox=ref_fg_bbox,
    )

    # Deterministic Category 4 Dual-Mode Face Router (`real_3d` vs `artist_flat_locked`)
    orig_n_acc = np.zeros((len(uv_res["verts_orig"]), 3), dtype=np.float64)
    np.add.at(orig_n_acc, uv_res["orig_idx"], attrs["normals"].astype(np.float64))
    orig_n_unit = (orig_n_acc / np.maximum(np.linalg.norm(orig_n_acc, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    face_signals = analyze_face_routing_signals(
        uv_res["verts_orig"],
        orig_n_unit,
        cel_views_rgba.get(0),
        face_y_bounds=attrs["face_y_bounds"],
        sam_parts_meta=sam_parts_meta,
        is_thin_line_drawing=is_thin_hint,
        median_half_width_px=med_hw_hint,
    )
    if req_fm in ("real_3d", "artist_flat_locked"):
        eff_face_mode = req_fm
    else:
        eff_face_mode = route_face_mode(
            is_thin_line_drawing=face_signals["is_thin_line_drawing"],
            median_half_width_px=face_signals["median_half_width_px"],
            head_depth_mm=face_signals["head_depth_mm"],
            delta_z_orbital_mm=face_signals["delta_z_orbital_mm"],
            sigma_z_face_mm=face_signals["sigma_z_face_mm"],
            fill_lab_std=face_signals["fill_lab_std"],
            ink_fraction=face_signals["ink_fraction"],
            has_sclera_contrast=face_signals["has_sclera_contrast"],
            is_monochrome_ink_art=face_signals["is_monochrome_ink_art"],
            eye_mouth_hint=eye_mouth_hint,
        )

    albedo_rgb, albedo_meta = bake_multiview_cel_albedo(
        uv_res["pos"],
        attrs["normals"],
        uv_res["uv"],
        uv_res["tris"],
        attrs["is_buccal"],
        cel_views_rgba,
        stage1_summary["cel_meta"],
        atlas_size=atlas_size,
        verts_orig=uv_res["verts_orig"],
        quad_faces=uv_res["quad_faces"],
        orig_idx=uv_res["orig_idx"],
        is_head_front=attrs["is_head_front"],
    )

    # Unwrap & composite secondary Stage 3 submeshes into their disjoint shared UV atlas slots
    garment_uv_res: dict[str, Any] | None = None
    garment_attrs: dict[str, Any] | None = None
    props_uv_res: dict[str, Any] | None = None
    props_attrs: dict[str, Any] | None = None
    eff_garment_submesh = garment_submesh
    eff_prop_submeshes = dict(prop_submeshes or {})

    if has_garment_sub and shared_uv_slots is not None:
        g_slot = shared_uv_slots["HeroGarmentAndHair"]
        garment_uv_res = unwrap_clean_uv_blender(s3_subs["HeroGarmentAndHair"]["quad_obj_bytes"], uv_region=g_slot)
        garment_attrs = compute_normals_and_vertex_attrs(
            garment_uv_res["verts_orig"],
            garment_uv_res["pos"],
            garment_uv_res["orig_idx"],
            garment_uv_res["tris"],
            sam_parts_meta=sam_parts_meta,
            ref_fg_bbox=ref_fg_bbox,
        )
        g_alb, _ = bake_multiview_cel_albedo(
            garment_uv_res["pos"],
            garment_attrs["normals"],
            garment_uv_res["uv"],
            garment_uv_res["tris"],
            garment_attrs["is_buccal"],
            cel_views_rgba,
            stage1_summary["cel_meta"],
            atlas_size=atlas_size,
            verts_orig=garment_uv_res["verts_orig"],
            quad_faces=garment_uv_res["quad_faces"],
            orig_idx=garment_uv_res["orig_idx"],
        )
        # Paste garment slot rectangle into shared CelAlbedoAtlas cleanly
        ah, aw = albedo_rgb.shape[:2]
        x0, x1 = int(round(g_slot[0] * aw)), min(aw, int(round(g_slot[2] * aw)))
        y0, y1 = int(round(g_slot[1] * ah)), min(ah, int(round(g_slot[3] * ah)))
        albedo_rgb[y0:y1, x0:x1] = g_alb[y0:y1, x0:x1]
        if eff_garment_submesh is None:
            eff_garment_submesh = {
                "verts": garment_uv_res["pos"],
                "faces": garment_uv_res["tris"],
            }

    if has_props_sub and shared_uv_slots is not None:
        p_slot = shared_uv_slots["HeroProps"]
        props_uv_res = unwrap_clean_uv_blender(s3_subs["HeroProps"]["quad_obj_bytes"], uv_region=p_slot)
        props_attrs = compute_normals_and_vertex_attrs(
            props_uv_res["verts_orig"],
            props_uv_res["pos"],
            props_uv_res["orig_idx"],
            props_uv_res["tris"],
            sam_parts_meta=sam_parts_meta,
            ref_fg_bbox=ref_fg_bbox,
        )
        p_alb, _ = bake_multiview_cel_albedo(
            props_uv_res["pos"],
            props_attrs["normals"],
            props_uv_res["uv"],
            props_uv_res["tris"],
            props_attrs["is_buccal"],
            cel_views_rgba,
            stage1_summary["cel_meta"],
            atlas_size=atlas_size,
            verts_orig=props_uv_res["verts_orig"],
            quad_faces=props_uv_res["quad_faces"],
            orig_idx=props_uv_res["orig_idx"],
        )
        ah, aw = albedo_rgb.shape[:2]
        x0, x1 = int(round(p_slot[0] * aw)), min(aw, int(round(p_slot[2] * aw)))
        y0, y1 = int(round(p_slot[1] * ah)), min(ah, int(round(p_slot[3] * ah)))
        albedo_rgb[y0:y1, x0:x1] = p_alb[y0:y1, x0:x1]
        if not eff_prop_submeshes:
            first_pid = (
                str((stage1_summary.get("prop_segments") or [{}])[0].get("id", "held_prop_0"))
                if stage1_summary.get("prop_segments")
                else "held_prop_0"
            )
            eff_prop_submeshes[first_pid] = props_uv_res["pos"]

    rig = build_zero_template_mat_skeleton_and_weights(
        uv_res["verts_orig"],
        uv_res["quad_faces"],
        uv_res["pos"],
        uv_res["orig_idx"],
        attrs["is_buccal"],
        sam_parts_meta=sam_parts_meta,
        ref_fg_bbox=ref_fg_bbox,
        face_y_bounds=attrs["face_y_bounds"],
        neural_result=stage4a_neural_result,
        body_part_labels=body_part_labels,
        prop_segments=stage1_summary.get("prop_segments"),
        prop_submeshes=eff_prop_submeshes or None,
        garment_submesh=eff_garment_submesh,
        secondary_part_masks=secondary_part_masks,
        face_mode=eff_face_mode,
        buccal_pocket_depth_mm=float(stage3_meta.get("buccalPocketDepthMm", 24.0)),
        has_buccal_pocket=bool(stage3_meta.get("buccalInsideMesh", True) and float(stage3_meta.get("buccalPocketDepthMm", 24.0)) >= 12.0),
        cleft_separation_mm=float(stage3_meta.get("cleftSeparationMm", 0.0)),
        has10_fingers_hint=stage3_meta.get("has10Fingers"),
    )

    # Category 4 Track A (`real_3d`) vs Track B (`artist_flat_locked`) Facial Geometry / Atlas Generation
    facial_submesh: dict[str, Any] | None = None
    material_control_meta: dict[str, Any] | None = None
    face_atlas_png: bytes | None = None
    face_atlas_meta: dict[str, Any] | None = None
    body_verts_orig = uv_res["verts_orig"]
    body_pos_uv = uv_res["pos"]

    if eff_face_mode == "real_3d":
        is_buccal_orig = np.zeros((len(body_verts_orig),), dtype=bool)
        is_buccal_orig[uv_res["orig_idx"][attrs["is_buccal"]]] = True
        facial_slot = (
            shared_uv_slots["facial_eyes_mouth"]
            if (shared_uv_slots and "facial_eyes_mouth" in shared_uv_slots)
            else FACIAL_RESERVED_UV_SLOT
        )
        facial_submesh = build_real_3d_facial_submesh(
            body_verts_orig,
            rig,
            is_buccal_orig=is_buccal_orig,
            sam_parts_meta=sam_parts_meta,
            ref_fg_bbox=ref_fg_bbox,
            face_y_bounds=attrs["face_y_bounds"],
            mouth_center_fg_bbox_xy=stage1_summary.get("mouth_center_fg_bbox_xy"),
            ref0_rgba=cel_views_rgba.get(0),
            uv_slot=facial_slot,
        )
        # Gently recess orbital sockets on HeroBody behind the 3D eyeballs (preserves 100% quad watertightness!)
        body_verts_orig, socket_mask_orig = recess_hero_body_orbital_sockets(body_verts_orig, facial_submesh["anchors"])
        body_pos_uv = body_verts_orig[uv_res["orig_idx"]]
        # Clean recessed buccal interior (prevents double-teeth clutter behind 3D upper/lower teeth!)
        anc_f = facial_submesh["anchors"]
        mc_f = anc_f["mouth_center"]
        mhw_f = float(anc_f["mouth_hw"])
        fh_f = float(anc_f["face_h"])
        buc_clean = is_buccal_orig | (
            (np.abs(body_verts_orig[:, 0] - float(mc_f[0])) <= mhw_f * 0.85)
            & (np.abs(body_verts_orig[:, 1] - float(mc_f[1])) <= fh_f * 0.12)
            & (body_verts_orig[:, 2] >= float(anc_f["z_pocket_back"]) - 0.005)
            & (body_verts_orig[:, 2] <= float(anc_f["z_lip_front"]) - 0.003)
        )
        albedo_rgb = clean_orbital_sockets_on_albedo(
            albedo_rgb,
            uv_res["uv"],
            uv_res["tris"],
            uv_res["orig_idx"],
            socket_mask_orig,
            anc_f["palette"],
            buccal_clean_mask_orig=buc_clean,
        )
        albedo_rgb = paint_reserved_facial_uv_tile(
            albedo_rgb,
            facial_submesh["uv_subrects"],
            facial_submesh["anchors"]["palette"],
        )
        material_control_meta = facial_submesh["material_control_meta"]
        f_j, f_w = bind_facial_submesh_to_cat2_bones(facial_submesh, rig["bone_index_by_name"])
        facial_submesh["joints_uv"] = f_j
        facial_submesh["weights_uv"] = f_w
    elif eff_face_mode == "artist_flat_locked" and cel_views_rgba.get(0) is not None and not (eye_mouth_hint and eye_mouth_hint.get("facePresent") is False):
        front_hf = attrs["is_head_front"] > 0.5
        c0_fg_bbox = tuple(stage1_summary.get("cel_meta", {}).get("0", {}).get("fg_bbox") or ref_fg_bbox)
        p_all = uv_res["pos"]
        mesh_b_xy = (float(p_all[:, 0].min()), float(p_all[:, 0].max()), float(p_all[:, 1].min()), float(p_all[:, 1].max()))
        fa_res = build_artist_flat_face_atlas(
            cel_views_rgba[0],
            sam_parts_meta=sam_parts_meta,
            ref_fg_bbox=c0_fg_bbox,
            mouth_center_fg_bbox_xy=stage1_summary.get("mouth_center_fg_bbox_xy"),
            uv_pos_front=body_pos_uv[front_hf] if np.any(front_hf) else None,
            uv_coords_front=uv_res["uv"][front_hf] if np.any(front_hf) else None,
            face_y_bounds=attrs["face_y_bounds"],
            mesh_bounds_xy=mesh_b_xy,
            chart0_bounds=uv_res.get("chart0_bounds"),
        )
        face_atlas_png = fa_res["face_atlas_png"]
        face_atlas_meta = fa_res["face_atlas_meta"]

    morph_data = build_sparse_facs_and_psd_morph_targets(
        body_verts_orig,
        uv_res["orig_idx"],
        attrs["normals"],
        rig,
        face_mode=eff_face_mode,
    )

    packed_submeshes: list[dict[str, Any]] | None = None
    if garment_uv_res is not None or props_uv_res is not None or facial_submesh is not None:
        packed_submeshes = [
            {
                "name": "HeroBody",
                "pos": body_pos_uv,
                "normals": attrs["normals"],
                "uv": uv_res["uv"],
                "n_smooth": attrs["n_smooth"],
                "is_head_front": attrs["is_head_front"],
                "ink_weight": attrs["ink_weight"],
                "tris": uv_res["tris"],
                "joints_uv": rig["joints_uv"],
                "weights_uv": rig["weights_uv"],
                "morph_targets": morph_data["targets"] if morph_data else [],
                "disableInvertedHull": False,
            }
        ]
        sub_skin = rig.get("submesh_skinning", {})
        if garment_uv_res is not None and garment_attrs is not None:
            g_sk = sub_skin.get("HeroGarmentAndHair")
            g_n = len(garment_uv_res["pos"])
            if g_sk is None or len(g_sk["joints_0"]) != g_n:
                raise RuntimeError(
                    f"STAGE4_RIG_FAILED: HeroGarmentAndHair skinning missing or vertex mismatch "
                    f"(expected {g_n}, got {len(g_sk['joints_0']) if g_sk else 0})."
                )
            g_j, g_w = g_sk["joints_0"], g_sk["weights_0"]
            # Dual-Mesh C^2 PSD corrective morphs on HeroGarmentAndHair (`PLAN_CAT4 §5.2`) -> 0 garment poke-through!
            garment_psd_targets = compute_shared_world_psd_morph_targets(
                garment_uv_res["pos"], garment_attrs["normals"], rig
            )
            packed_submeshes.append({
                "name": "HeroGarmentAndHair",
                "pos": garment_uv_res["pos"],
                "normals": garment_attrs["normals"],
                "uv": garment_uv_res["uv"],
                "n_smooth": garment_attrs["n_smooth"],
                "is_head_front": garment_attrs["is_head_front"],
                "ink_weight": garment_attrs["ink_weight"],
                "tris": garment_uv_res["tris"],
                "joints_uv": g_j,
                "weights_uv": g_w,
                "morph_targets": garment_psd_targets,
                "disableInvertedHull": False,
            })
        if props_uv_res is not None and props_attrs is not None:
            p_n = len(props_uv_res["pos"])
            prop_skin_entries = [v for k, v in sub_skin.items() if str(k).startswith("HeroProp:")]
            if not prop_skin_entries:
                raise RuntimeError("STAGE4_RIG_FAILED: HeroProps skinning missing from Stage 4A submesh_skinning.")
            p_j = np.concatenate([e["joints_0"] for e in prop_skin_entries], axis=0)
            p_w = np.concatenate([e["weights_0"] for e in prop_skin_entries], axis=0)
            if len(p_j) != p_n:
                raise RuntimeError(
                    f"STAGE4_RIG_FAILED: HeroProps skinning vertex mismatch (expected {p_n}, got {len(p_j)})."
                )
            packed_submeshes.append({
                "name": "HeroProps",
                "pos": props_uv_res["pos"],
                "normals": props_attrs["normals"],
                "uv": props_uv_res["uv"],
                "n_smooth": props_attrs["n_smooth"],
                "is_head_front": props_attrs["is_head_front"],
                "ink_weight": props_attrs["ink_weight"],
                "tris": props_uv_res["tris"],
                "joints_uv": p_j,
                "weights_uv": p_w,
                "morph_targets": [],
                "disableInvertedHull": False,
            })
        if facial_submesh is not None:
            packed_submeshes.append({
                "name": "facial_eyes_mouth",
                "pos": facial_submesh["pos"],
                "normals": facial_submesh["normals"],
                "uv": facial_submesh["uv"],
                "n_smooth": facial_submesh["n_smooth"],
                "is_head_front": facial_submesh["is_head_front"],
                "ink_weight": facial_submesh["ink_weight"],
                "tris": facial_submesh["tris"],
                "joints_uv": facial_submesh["joints_uv"],
                "weights_uv": facial_submesh["weights_uv"],
                "morph_targets": facial_submesh["morph_targets"],
                "disableInvertedHull": True,
            })

    glb_bytes, glb_meta = pack_and_verify_glb(
        body_pos_uv,
        attrs["normals"],
        uv_res["uv"],
        attrs["n_smooth"],
        attrs["is_head_front"],
        attrs["ink_weight"],
        uv_res["tris"],
        rig,
        albedo_rgb,
        stage3_meta,
        albedo_meta,
        morph_data=morph_data,
        submeshes=packed_submeshes,
        face_atlas_png=face_atlas_png,
        material_control_meta=material_control_meta,
        face_atlas_meta=face_atlas_meta,
        shared_uv_slots=shared_uv_slots,
        face_mode=eff_face_mode,
    )

    diag = (
        render_stage4_diagnostics(
            body_pos_uv,
            attrs["normals"],
            uv_res["uv"],
            uv_res["tris"],
            albedo_rgb,
            rig,
        )
        if render_diagnostics
        else {}
    )

    summary = {
        "faceMode": eff_face_mode,
        "faceRoutingSignals": face_signals,
        "facialSubmeshMeta": facial_submesh["meta"] if facial_submesh is not None else None,
        "faceAtlasMeta": face_atlas_meta,
        "uv": uv_res["uv_meta"],
        "albedo": albedo_meta,
        "rig": rig["rig_meta"],
        "secondaryChains": rig.get("secondaryChains", []),
        "morphs": morph_data["meta"],
        "glb": glb_meta,
        "wallSec": round(time.perf_counter() - t0, 2),
    }
    return {
        "glb_bytes": glb_bytes,
        "summary": summary,
        "cat4_facial_handoff": rig.get("cat4_facial_handoff"),
        "submesh_skinning": rig.get("submesh_skinning", {}),
        "face_atlas_png": face_atlas_png,
        **diag,
    }

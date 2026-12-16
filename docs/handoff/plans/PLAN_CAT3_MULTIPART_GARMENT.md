# Category 3 Architectural Plan: Çok Katmanlı Parça & Kıyafet Ayrımı (`SAMPart3D` + `TRELLIS.2` Body-Only Amodal + `HeroProps` + Multi-Submesh Clean Core v2)

**Plan ID:** `PLAN_CAT3_MULTIPART_GARMENT`  
**Owner Scope:** Stage 2 (`clean_stage2_trellis2_geometry.py`) & Stage 3 (`clean_stage3_blender_quad.py`) Multi-Part 3D Segmentation, Commercial-Clean Amodal Hidden-Body Completion, 3D `HeroProps` Synthesis, Multi-Submesh Quad Remesh, 10-Finger Cleft Invariant, Shared UV Atlas Layout (incl. Cat 4 UV Reservation), and Stage 4 Multi-Primitive GLB Packer/VRAM Estimator Contract (`clean_stage4_uv_albedo_rig_glb.py`)  
**Target Codebase (Read-Only During Planning):** `C:\Users\salat\Downloads\kagit-studio`  
**Non-Interference Guarantees:**  
- Zero edits to `C:\Users\salat\Downloads\Makas_enSon-main` or `C:\Users\salat\Downloads\kagit-studio` during planning.  
- Strictly excludes Cat 1 (2D A-pose normalization & 2D prop mask extraction), Cat 2 (neural skeleton & DQS weights), and Cat 4 (3D eyeballs/eyelids/mouth cavity sculpt & FACS/PSD morph deltas).  
**Quality Target:** `>= 95%` production fidelity on `hero_3d` bipedal humanoid rigs (`route_b_cartoon`, `route_b_hollow`, `route_b_prop`), `0` silent fallbacks, `0` quality-constant degradations, `100%` `R4` commercial license compliance.

---

## 0. Current Baseline Integrity & Non-Regression Anchor

1. **Verified Production Reference `[VERIFIED IN CODE/LOGS]`:**
   - Live Clean Core v2 flagship job `job_rig_K2GTq1lpmcwj32XK` ("Baron") produced `2.967 MiB` GLB, `18,975` pure quads (`quadRatio = 1.0`, `isWatertight = True`, `VOXEL_SIZE_HERO_M = 0.0040`), `~55.21s` warm critical path, `~1.28–1.56 TL/job`, `4/15` Draw Calls, `66.2/84 MB` VRAM (`WORK_LOG_ENTRIES.md` #46).
   - Active Clean Core v2 execution path (`modal_app.py:3413-3427, 3858-4251`): `process_clean_hero_route_b_cpu` (`timeout=320s`) -> `clean_hero_parallel_orchestrator_cpu` -> parallel `clean_stage1_multiview_sam2_l4` (`L4`, `timeout=120s`, no `enable_memory_snapshot`) || `clean_stage2_trellis2_l40s` (`L40S`, `timeout=150s`, no `enable_memory_snapshot`) -> `clean_hero_cpu_stage3_remesh` (`16c CPU`, `timeout=180s`) -> in-process `run_stage4_uv_albedo_rig_glb`.
2. **Baseline Defect Blocking Current Python Tests `[VERIFIED IN CODE/LOGS]`:**
   - After the #51 rollback, `clean_stage4_uv_albedo_rig_glb.py:1196` calls undefined `build_geodesic_mat_skeleton_and_weights(...)` and `:1805` calls undefined `build_sparse_facs_and_psd_morph_targets(...)`, causing `test_clean_core_v2.py` to fail with `ImportError` (`SPEC.md` Section 1.3). Cat 2 owns `:1196` (moving neural skeleton/weights to `clean_stage4a_neural_rig_l4`) and Cat 4 owns `:1805`; Cat 3's Stage 4 multi-submesh packer & VRAM estimator extensions in `clean_stage4_uv_albedo_rig_glb.py` are designed cleanly around those exact interfaces so all categories integrate without collision.
3. **Route & Archetype Guard (`R7`) `[VERIFIED IN CODE/LOGS]`:**
   - Cat 3 multi-layer garment/part decomposition activates **ONLY** when `tier == "hero_3d"` and `route in {"route_b_cartoon", "route_b_hollow", "route_b_prop"}`.
   - `route_a_stick_line` (Route A SDF), `route_c_creature` (quadruped/creature), and `fast_draft` (TripoSG) MUST bypass Cat 3 multi-part splitting to avoid corrupting stick figures or non-humanoid anatomy.
   - Thin-line humanoid drawings (`stage1_summary.sam_metrics.is_thin_line_drawing == True` with `median_half_width_px < 12.0` at `clean_stage1_multiview_sam2.py:442-443`) bypass inner-torso garment splitting when no garment layer exists, routing cleanly as a single `HeroBody` (+ optional `HeroProps` if Cat 1 emits `prop_segments[]`).

---

## 1. Empirical License Quarantine & Model Audit (`SAMPart3D`, `HoloPart`, `OmniPart`)

Every repository, root `NOTICE`/`Acknowledgements`, checkpoint, license, VRAM footprint, and transitive dependency below was empirically verified against upstream GitHub/HuggingFace/arXiv records and checked against `BANNED_COMMERCIAL_MODULES` (`modal_app.py:313-330`) and Modal's CUDA `12.4.1` / PyTorch `2.5.1+cu124` image (`modal_app.py:662, 693-694`).

### 1.1 Empirical Quarantine & Architecture Matrix

| Candidate | Upstream Repo & Paper | HuggingFace Weights | Transitive Dependency & License Audit (`R4` Check) | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **`Pointcept/SAMPart3D`** | `https://github.com/Pointcept/SAMPart3D` (arXiv `2411.07184`) `[VERIFIED VIA EXTERNAL SOURCE]` | `yhyang-myron/SAMPart3D` (`ptv3-object.pth`, ~452 MB, DINOv2-distilled PTv3-object) `[VERIFIED VIA EXTERNAL SOURCE]` | **Core License: MIT.**<br>- **Stock `bpy` Violation:** `blender_render_16views.py` invokes `bpy` (BANNED at `modal_app.py:327`) + `~6 min/shape` per-object MLP loop.<br>- **Clean Deps:** `spconv` (`Apache-2.0`), `libs/pointops` (`MIT` CUDA op compiled for CUDA 12.4.1 / PyTorch 2.5.1) OR `torch-cluster` (`MIT` PyG `cu124` wheel). *Zero* `nvdiffrast`, `FlashVDM`, `HunyuanDiT`, `pymeshlab`, `smplx`. `[VERIFIED VIA EXTERNAL SOURCE]` | **ACCEPTED (with `bpy` & per-shape MLP loop stripped; single feed-forward `PTv3-object` + MV Z-buf SAM-2.1 voting)** |
| **`VAST-AI-Research/HoloPart`** | `https://github.com/VAST-AI-Research/HoloPart` (*HoloPart: Generative 3D Part Amodal Segmentation*, Apr 2025) `[VERIFIED VIA EXTERNAL SOURCE]` | `VAST-AI/HoloPart` (~2B params) | **BLOCKED BY `R4` (TWO FATAL LICENSE VIOLATIONS):**<br>1. Root **`NOTICE` & `Acknowledgements`** rely on **`HunyuanDiT`** and **`FlashVDM`** (*Tencent Hunyuan FlashVDM Community License* — commercial & geographic exclusions; `"hy3dgen"`, `"hunyuan3d"`, and `"flashvdm"` are explicitly BANNED at `modal_app.py:316-317, 326`) `[VERIFIED VIA EXTERNAL SOURCE]` & `[VERIFIED IN CODE/LOGS]`.<br>2. `requirements.txt` depends on **`diso`** (`SarahWeiii/diso`, **CC BY-NC 4.0 non-commercial**). `[VERIFIED VIA EXTERNAL SOURCE]` | **QUARANTINED / BLOCKED BY `R4`** *(NEVER install or import!)* |
| **`HKU-MMLab/OmniPart`** | `https://github.com/HKU-MMLab/OmniPart` (SIGGRAPH Asia 2025, arXiv `2507.06165`) `[VERIFIED VIA EXTERNAL SOURCE]` | `omnipart/OmniPart`, `omnipart/OmniPart_modules` | **REJECTED BY `R4` & ARCHITECTURE:**<br>1. Relies on **`nvdiffrast`** (BANNED at `modal_app.py:314`) and **`rembg`** (bundles `briarmbg`/RMBG risk, BANNED at `modal_app.py:318`), `spconv-cu120`, and **`PartField`** ecosystem (NVIDIA non-commercial license).<br>2. Built on **TRELLIS v1** (replaces `TRELLIS.2-4B`). `[VERIFIED VIA EXTERNAL SOURCE]` | **REJECTED** |
| **`nv-tlabs/PartField` / `P3-SAM`** | `nv-tlabs/PartField` / Hunyuan `P3-SAM` `[VERIFIED VIA EXTERNAL SOURCE]` | — | NVIDIA Non-Commercial Source Code License (`PartField`) / Hunyuan commercial restrictions (`P3-SAM`). | **REJECTED BY `R4`** |
| **Cat 3 Primary Amodal Engine: `TRELLIS.2-4B` Body-Only Pass + Blender 4.2 Closure** | `microsoft/TRELLIS.2` (`MIT` + Meta DINOv3 `"Built with DINOv3"`) + Blender 4.2 CLI subprocess (`modal_app.py:685-690, 736-743`) `[VERIFIED IN CODE/LOGS]` | Already cached on `/weights/TRELLIS.2-4B` + `/weights/dinov3-vitl16-pretrain-lvd1689m` (`0` new banned weights!) `[VERIFIED IN CODE/LOGS]` | **100% `R4`-Clean:** `nvdiffrast` already stripped/quarantined (`modal_app.py:742-743`); `o-voxel` & `FlexGEMM` (`MIT`); Blender 4.2 (`bpy`) runs **strictly isolated inside Stage 3 CLI subprocess** (`modal_app.py:350`, `clean_stage3_blender_quad.py:798`). | **SELECTED (100% `R4`-Clean, Zero New GPU Checkpoints)** |

### 1.2 How Commercial-Clean `SAMPart3D` + `TRELLIS.2-4B` Body-Only Amodal + Blender 4.2 Replaces `HoloPart` Without Quality Loss

1. **Zero-`bpy`, Zero-MLP-Training `SAMPart3D` (`PTv3-object`, MIT) `[VERIFIED VIA EXTERNAL SOURCE]` + `[REQUIRES BENCHMARK]`:**
   - **No `bpy` Renderer:** Reuse Cat 1's already-rendered 6-view turnaround (`[0, 45, 90, 180, 270, 315]` `cel_views_rgba`) + Cat 1's SAM-2.1 semantic masks (`head_top_hat`, `face_head`, `torso`, `right_limb_hand`, `left_limb_hand`, `lower_legs`, plus `outerwear_upper`/`skirt_lower` semantic cues) projected onto the Stage 2 `TRELLIS.2-4B` full-character mesh via Z-buffered orthographic visibility voting (`_rasterize_view_zbuffer` pattern from `clean_stage4_uv_albedo_rig_glb.py:434-493`, `~0.15s`).
   - **Frozen `PTv3-object` (`ptv3-object.pth`, MIT) Feed-Forward Pass:** Sample `30,000` points via `torch_cluster.fps` (MIT, `cu124` wheel) or `libs/pointops` (MIT CUDA op compiled for CUDA `12.4.1` / PyTorch `2.5.1`), run **1 single forward pass** (`torch.bfloat16` + `spconv` Apache-2.0, `~0.8–1.5s` `[REQUIRES BENCHMARK]`) to obtain DINOv2-distilled 3D part feature embeddings, and cluster within torso/pelvis/head zones using multi-view SAM-2.1 seed cosine similarity + 3D dihedral boundary refinement (`~0.5s` `[REQUIRES BENCHMARK]`). **Zero `bpy`, zero `tiny-cuda-nn`, zero 5-minute MLP training!** *(Note: `torch_cluster` KNN/FPS substitution for `pointops` must have its inference latency and segmentation boundary IoU verified in live benchmark `[REQUIRES BENCHMARK]`.)*
2. **100% MIT `TRELLIS.2-4B` Body-Only Amodal Pass (Replacing `HoloPart`) `[REQUIRES BENCHMARK]`:**
   - **When Triggered:** Only when `SAMPart3D` detects separable outerwear (`jacket/coat/cape` over torso or `skirt/dress` over pelvis/thighs). Characters without separable outerwear skip this second pass (`0s` overhead).
   - **How It Completes Hidden Torso & Thighs Cleanly:**
     1. Construct `outerwear_stripped_body_rgba` from Cat 1's `canonical_apose_rgba` + `SAMPart3D`/`SAM-2.1` silhouette: mask out loose outer coat flaps/skirt flares outside the anatomical core contour (`torso` + `lower_legs` skeletal medial bounds) and apply fast `SDXL LCM-LoRA` 3D clay relight (`strength=0.60`, `10` steps -> `~1.0–1.8s` on L40S, reusing already-warm `_STAGE2_RELIGHT_CACHE`!) conditioned on an anatomical inner-body silhouette (fitted t-shirt/undershirt + trousers/legs).
     2. Run a **second pass on the already-loaded `TRELLIS.2-4B-512` pipeline** (`_STAGE2_T2_CACHE`, `torch.compile` + `BF16` + `flash_attn`, `~4–7s` `[REQUIRES BENCHMARK]`, `z_boost=1.0`, `bounds_mm.z >= 220`) to generate a complete, watertight **inner `HeroBody` manifold** — with zero extra checkpoint VRAM and zero `FlashVDM`/`HunyuanDiT`/`diso`!
     3. **Scale & Landmark Alignment Lock:** Rigidly align the body-only `HeroBody` mesh to the primary full-character `TRELLIS.2-4B` mesh (`0°` silhouette IoU lock on head/neck/hands/lower-legs + ICP/median-landmark snapping) so head, hands, and feet stay identical while hidden torso/thighs underneath the jacket/skirt are solid anatomical 3D geometry.
3. **Blender 4.2 Hidden-Surface Manifold & Garment Closure (`Stage 3`):**
   - For the `SAMPart3D`-extracted outer garment/hair segments (`jacket/coat/cape`, `skirt/dress`, `hair_lock`, `hat`), Stage 3 runs **Blender 4.2 BMesh hidden-surface manifold closure** (`_solidify_thin_shell` `>= 6.0 mm` hem thickness + inner-wall bridging/Laplacian smooth closure on occluded back faces + `5–10 mm` collar/scalp socket embed into `HeroBody` + `>= 3.2 mm` outer-over-inner radial clearance vs `HeroBody` via `cKDTree` outward push).

---

## 2. End-to-End Cat 3 Pipeline Architecture & Anti-#51 Safeguards

```
[Stage 1A (L4, ~2-4s in Case B; <=0.4s bypass in Case A)]
  Outputs: canonical_apose_rgba, prop_segments[], mouth_center_norm_xy
         │
         ├──► IN PARALLEL:
         │      ├── Stage 1B (L4, ~14-18s): MV-Adapter 6-view turnaround + SAM-2.1 masks
         │      └── Stage 2  (L40S, ~14-24s):
         │            [2A] SDXL LCM-LoRA Relight + TRELLIS.2-4B-512 Full Character Mesh
         │            [2B] Zero-bpy SAMPart3D (PTv3-object 1-pass + SAM-2.1 Z-buf vote)
         │                 -> isolates outerwear/hair/headgear from core body
         │            [2C] TRELLIS.2-4B-512 Body-Only Amodal Pass (if outerwear detected)
         │                 -> complete watertight inner HeroBody (under jacket & skirt)
         │            [2D] TRELLIS.2-4B-512 HeroProps (if Cat 1 prop_segments[] non-empty)
         │                 -> register_held_prop_k24 (K=24 roll/polarity + grip_xy + >=8mm boot gap)
         │                       │
         │                       ▼
         │                 Stage 3 (16c CPU, 2x 8-thread parallel Blender 4.2 QuadriFlow, ~18-26s):
         │                   * Worker 1 (8t): HeroBody (13.5k quads, solid_1||solid_2 @ 0.0040m,
         │                                    10-finger cleft >=3.0mm, 0 pegs, + Cat 4 face sculpt)
         │                   * Worker 2 (8t): HeroGarmentAndHair (5.5k quads, per-part solidify,
         │                                    >=6mm hem, >=3.2mm clearance, 5-10mm collar embed)
         │                                    + HeroProps (2.0k quads, 0.0040m, >=8mm boot gap)
         │                   -> Total structural quads >= 18,000 (21,000 target), quadRatio=1.0, watertight
         │
         ▼
[Stage 4A (Dedicated L4 4c/16G, ~2-5s warm)]: Cat 2 Neural Skeleton + Skinning across ALL submeshes
         │
         ▼
[Stage 4B (Orchestrator 2c/4G CPU, ~4-6s)]:
  - Cat 3 Shared 2048x2048 UV Atlas (incl. Cat 4 reserved slot) + Vectorized 3D-Graph Cel Albedo
  - Cat 4 FACS/PSD Morphs + Track A/B Face Routing
  - Cat 3 Multi-Submesh pack_and_verify_glb + verify_binary_glb_bytes + estimate_real_client_vram_mb
```

### 2.1 How Cat 3 Solves Every Work-Log #41, #43, #45, and #51 Failure Mode

1. **Eliminates #51 Chest-Box Tearing & Detached Garment Shards `[VERIFIED IN CODE/LOGS]`:**
   - Why #51 failed (`WORK_LOG_ENTRIES.md` #51): Planar/geodesic cuts + radial triangle fans (`clean_stage4_geodesic_rig.py`) carved hollow boxes inside the chest and detached hand/jacket/shoe shards.
   - Cat 3's structural fix:
     - **Amodal Inner Body Completion:** `TRELLIS.2-4B` Body-Only Amodal Pass generates the **entire underlying `HeroBody` torso, shoulders, pelvis, and thighs** as a single closed watertight manifold *before* Blender remeshing. When arms raise `+120°` or legs step `45°`/`90°`, solid, textured `HeroBody` geometry exists beneath every jacket lapel and skirt hem — zero hollow holes, zero chest-box tearing.
     - **Collar/Scalp Socket Embed + Lower Radial Clearance (Verified Math from `mesh_synth_3d.py:2134-2164`):**
       - Outer garment collars (top `8%` vertical band of jacket/cape/skirt waist) embed `5.0–10.0 mm` into `HeroBody` so garments never float detached in mid-air.
       - Lower skirts, coat tails, and hair locks enforce `MIN_GARMENT_CLEARANCE_M >= 3.2 mm` radial outward clearance from `HeroBody` AND `MIN_GARMENT_HEM_THICKNESS_M >= 6.0 mm` closed manifold thickness so hems never collapse into paper-thin Z-fighting sheets.
     - **Zero Post-Remesh Knife Cuts:** Every submesh is watertight *before* and *after* QuadriFlow (`boundaryEdges == 0`, `nonManifoldEdges == 0`).
2. **Eliminates #45 `solid_1` Swiss-Cheese Genus Explosion `[VERIFIED IN CODE/LOGS]`:**
   - `solidify_trellis_shell_0040m` (`clean_stage3_blender_quad.py:64-180`) runs `solid_1` vs `solid_2` concurrently via `ThreadPoolExecutor(2)` (`solid = solid_1 if solid_1.sum() >= 0.94 * solid_2.sum() else solid_2`) on `HeroBody`, `HeroProps`, and **per individual garment/hair component** inside `HeroGarmentAndHair` *before* batching them into the single `HeroGarmentAndHair` glTF primitive — preventing single-CC filtering (`:150-161`) from deleting hats or skirts!
3. **Eliminates #41 / #43 Quality-Constant Overrides `[VERIFIED IN CODE/LOGS]`:**
   - `VOXEL_SIZE_HERO_M = 0.0040` is immutable (`clean_stage3_blender_quad.py:29, 201-202`). No `max(_base_vx, _max_dim/96.0)` runtime override.
   - `HERO_MIN_QUADS = 18000` and `quadRatio == 1.0` are enforced strictly on structural quad-remeshed hero shells (`HeroBody + HeroGarmentAndHair + HeroProps`), with `HERO_TARGET_QUADRIFLOW_FACES = 21000`.
   - `SPLU_MAX_PIXELS = 60_000`, `z_boost = 1.0`, `TARGET_VIEW_SIZE = 768` remain untouched.

---

## 3. Detailed Subsystem Contracts

### 3.1 `SAMPart3D` Surface Labeling & `TRELLIS.2` Body-Only Amodal Pass (`Stage 2`)

1. **Inbound from Cat 1 (`Stage 1A` / `Stage 1B`):**
   - `canonical_apose_rgba` (`768x768`), `cel_views_rgba` (`[0, 45, 90, 180, 270, 315]`), `stage1_summary` (`sam_parts_meta`, `sam_metrics.is_thin_line_drawing`, `mv_metrics.ref_fg_bbox`, `cel_meta[deg].fg_bbox`, `mouth_center_norm_xy`), `prop_segments[]` (`id`, `label`, `rgba_png`, `mask_png`, `attach_bone_hint`, `bbox_norm`, `depth_order`, `grip_xy_norm`).
2. **Garment & Layer Detection Policy (`SAMPart3D` Zero-`bpy`):**
   - Project `0°` and `180°` SAM-2.1 semantic masks onto the primary `TRELLIS.2-4B` mesh faces via Z-buffered orthographic visibility voting.
   - Run 1 forward pass of frozen `PTv3-object` (`yhyang-myron/SAMPart3D`, MIT, `torch.bfloat16`) on `30,000` surface points (`torch_cluster.fps` or `libs/pointops`).
   - Within `torso`, `lower_legs`, and `head_top_hat` zones, cluster PTv3 embeddings + dihedral angles to isolate `outer_garment_upper` (jacket/coat/cape), `outer_garment_lower` (skirt/dress), `hair_shell`, and `headgear_shell`.
   - **Conservative Safety Rule (`CORE_ATTACHED_PARTS`):** Arms, hands, legs, and neck remain locked inside `HeroBody` unless a loose sleeve/skirt flare exceeds `>= 25 mm` radial overhang from the limb axis. Never detach forearms, calves, or shoes into floating shards (#51 rule).
3. **Body-Only Amodal Completion (`TRELLIS.2-4B` MIT) & Validation:**
   - When `outer_garment_upper` or `outer_garment_lower` is detected, synthesize the **body-only core mesh** via cached `TRELLIS.2-4B-512` from `outerwear_stripped_body_rgba` + `SDXL LCM-LoRA` clay relight, and lock-align its head/neck/hands/feet to the primary mesh.
   - **Fail-Closed Gate (`STAGE2_PART_FAILED`):** `HeroBody` MUST satisfy `bounds_mm.y >= 0.85 * base_bounds_mm.y`, `bounds_mm.z >= 220.0`, and `front_silhouette_iou >= 0.80` on exposed body regions; each extracted garment/hair shell MUST have `len(verts) >= 64` and non-degenerate bounding volume (`> 1e-6 m^3`). Zero silent fallback to corrupt/unsplit mesh.

### 3.2 3D `HeroProps` Synthesis from Cat 1 `prop_segments[]`

1. **Isolated 3D Synthesis (`TRELLIS.2-4B-512` on Warm L40S):**
   - For each entry in `prop_segments[]` (`<= 3` props): reuse already-cached `SDXL LCM-LoRA` relight (`_STAGE2_RELIGHT_CACHE`) + `TRELLIS.2-4B-512` (`_STAGE2_T2_CACHE`, batched when `len > 1`) to synthesize raw 3D prop geometry.
2. **Metric Registration Against `HeroBody` (`register_held_prop_k24`):**
   - Reuse and extend `mesh_synth_3d.py:1836-2013`:
     - `K = 24` roll angles × `2` polarities (`±u_3D`) 2D-IoU alignment against `prop_segments[k].mask_png` (`< 20 ms` CPU).
     - Unoccluded `20%..95%` shaft scaling (`sigma_prop`) relative to `CANONICAL_HEIGHT_MM = 1700.0` and `ref_fg_bbox`.
     - Raycast `grip_xy_norm` onto `HeroBody` hand/wrist surface (`z_palm_front`) and set `z_attach = z_palm_front + 0.5 * r_prop_m` (or behind-hand offset per `depth_order`).
     - Enforce **`>= 8.0 mm` boot/lower-leg clearance** (`PROP_MIN_BOOT_CLEARANCE_M = 0.008`, `+Z` push capped at `25 mm`) so props never fuse into shoes (#51).
     - Emit `prop_anchor_metadata[]` (`prop_id`, `attach_bone_hint`, `grip_world_xyz`) for Cat 2's rigid `prop_<id>` bone pinning (`WEIGHTS_0 = [1,0,0,0]`).

### 3.3 Stage 3 Blender 4.2 Quad Remeshing (`2 x 8`-Thread Parallel) & 10-Finger Cleft Invariant

1. **Multi-Submesh Quad Budget (`HERO_MIN_QUADS >= 18000`, `quadRatio == 1.0`):**
   - Preserve `VOXEL_SIZE_HERO_M = 0.0040` and `fast_simplification` (`MIT`, pre-QuadriFlow `95k` tris for `HeroBody`, `45k` tris per garment/prop component).
   - **Structural Quad Split (`Cat 3 = 21,000 >= 18,000`, leaving room for Cat 4's `~2,200–3,500` `facial_eyes_mouth` quads):**
     - Case A (`HeroBody` + `HeroGarmentAndHair` + `HeroProps`): `13,500` + `5,500` + `2,000` = **`21,000` Cat 3 quads** *(+ Cat 4 `~2,200–3,500` `facial_eyes_mouth` = `~23,200–24,500` total quads, `<= 30,000` unique UV-split vertices `<< 65,535`!)*.
     - Case B (`HeroBody` + `HeroGarmentAndHair`, no props): `14,500` + `6,500` = **`21,000` Cat 3 quads**.
     - Case C (`HeroBody` + `HeroProps`, no separable garments): `18,500` + `2,500` = **`21,000` Cat 3 quads**.
     - Case D (single `HeroBody` only): **`21,000` Cat 3 quads**.
   - **Synced `2 x 8`-Thread Parallel Execution in `clean_hero_cpu_stage3_remesh` (`16c/16GB` CPU):**
     - Matches `PROOF_SPEED_HARDWARE_COST.md` §3.2: spawn **`2` parallel Blender 4.2 workers (`8` threads each = `16` cores total)** via `ThreadPoolExecutor(max_workers=2)`:
       - **Worker 1 (`--threads 8`):** `HeroBody` (`13.5k` QuadriFlow + `buccal_pocket >= 12 mm` + 10-finger cleft pass + Cat 4 orbital socket/facial sculpt).
       - **Worker 2 (`--threads 8`):** `HeroGarmentAndHair` (`5.5k` QuadriFlow + hidden-surface manifold closure + `>= 3.2 mm` clearance + `5–10 mm` collar embed) sequentially inside the same Blender session with `HeroProps` (`2.0k` QuadriFlow, avoiding extra Blender startup overhead!).
2. **10-Finger Cleft Invariant (`rig3dContracts.ts:73-80`) — Zero Fake Box Pegs (#43):**
   - When `has10Fingers === true` (detected via Cat 1 hand-style classification after `holds_prop` grip reconstruction):
     - `artificialPegCount` MUST ALWAYS equal `0` (zero 5x1x1 box pegs!).
     - Preserve `solid_1` at `VOXEL_SIZE_HERO_M = 0.0040` inside hand AABBs with narrow-band inter-digital web opening (`< 3.2 mm` web check) without altering global `VOXEL_SIZE_HERO_M`.
     - Run `apply_post_remesh_cleft_clearance` (`headless_blender_remesh.py:1710-1817`) strictly on `HeroBody` digit vertex clusters (`min_cleft_mm = 3.2`).
     - Measure **`achieved_cleft_mm` empirically** (replacing hardcoded `4.0` at `clean_stage4_uv_albedo_rig_glb.py:1417` and `modal_app.py:4094`), and fail closed with `STAGE3_QUALITY_GATE_FAILED` if `achieved_cleft_mm < 3.0`.

---

## 4. WebGL2 Runtime Budgets, Shared UV Atlas (w/ Cat 4 Slot) & Stage 4 GLB Packer

### 4.1 Exact Draw-Call Slot Allocation (`SPEC.md` Section 3.1 Option A)

`three3dRigRuntime.ts:1897-1909` computes `structuralDrawCalls = celCount * 2 + hullCount + 1 + ribbonCall` (`RUNTIME_MAX_DRAW_CALLS = 15`):

| Slot | Primitive Name | Owner | Cel Pass | G-Buffer Pass | InvertedHull Pass | `disableInvertedHull` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **1** | `HeroBody` | **Cat 3** | 1 | 1 | 1 | `false` |
| **2** | `HeroGarmentAndHair` | **Cat 3** | 1 | 1 | 1 | `false` |
| **3** | `HeroProps` *(omitted if 0 props)* | **Cat 3** | 1 | 1 | 1 | `false` |
| **4** | `facial_eyes_mouth` *(Cat 4 `real_3d` only)* | **Cat 4** | 1 | 1 | **0** | **`true`** |
| **Post** | `SobelEdgePass` + `SmearDryBrushArcRibbon` | Runtime | — | — | — | `1 + 1 = 2` |
| **TOTAL** | **Max 4 Primitives** | **Cat 3 + Cat 4** | **4** | **4** | **3** | **`13 <= 15` PASS** |

- Cat 4 `artist_flat_locked` (slot 4 omitted): `3*2 + 3 + 1 + 1 = 11 <= 15`. No props (slot 3 omitted): `3*2 + 2 + 1 + 1 = 10 <= 15`.

### 4.2 Shared `2048x2048` UV Atlas (Explicit Cat 4 UV Slot Reservation), VRAM (`<= 84.0 MiB`) & GLB (`<= 3.5 MiB`)

1. **Shared Single `CelAlbedoAtlas` (`2048x2048` or `1024x1024` Power-of-Two PNG ONLY):**
   - **Never** allocate separate `2048x2048` albedo textures per submesh, and **never** use NPOT sizes like `1536`.
   - Partition the single `[0, 1]^2` `albedoAtlas` deterministically across **all 4 Option A primitives** (extending `unwrap_clean_uv_blender` at `clean_stage4_uv_albedo_rig_glb.py:213-228` with `10 px` gutter dilation):
     - **`HeroBody` (`[0.01, 0.01, 0.58, 0.99]` -> `~56.8%` area):** Preserves crisp front/back head & body charts.
     - **`HeroGarmentAndHair` (`[0.60, 0.01, 0.99, 0.52]` -> `~19.9%` area):** 6-chart Z-layered ortho per garment/hair shell.
     - **`facial_eyes_mouth` — Reserved for Cat 4 `real_3d` (`[0.60, 0.54, 0.99, 0.85]` -> `~12.1%` area = `798 x 635 px` at `2048^2`, well above `>= 256x256` equiv. texels!):** Houses `eyeUvRectL`, `eyeUvRectR`, `TEETH_UPPER_UV_RECT`, `TEETH_LOWER_UV_RECT`, and tongue (`CelBodyMaterial.ts:413-487`).
     - **`HeroProps` (`[0.60, 0.87, 0.99, 0.99]` -> `~4.7%` area = `798 x 245 px` at `2048^2`):** 6-chart ortho per handheld prop (`prop_segments[k].rgba_png` + MV side calibration).
   - *(When `artist_flat_locked` omits `facial_eyes_mouth` or `0` props omits `HeroProps`, `HeroGarmentAndHair` / `HeroProps` may expand cleanly into `[0.60, 0.54..0.99]` while keeping `HeroBody` bounds stable.)*
2. **Exact Client VRAM Budget (`<= 84.0 MiB`) Synced With `SobelEdgePass.ts:703-716, 850-854` (`[VERIFIED IN CODE/LOGS]`):**
   - At canonical viewport `1600x900`, `DPR=1`, `MSAA=2x` (`s=4` exceeds `56 MiB` `rtBudgetBytes` at `SobelEdgePass.ts:712`, so `SobelEdgePass` selects `s=2`):
     $$\text{runtime\_rt\_bytes} = 1600 \times 900 \times 8 \times (2 + 1) + 800 \times 450 \times 8 = 37,440,000\text{ B} = \mathbf{35.71\text{ MiB}}$$

| GPU Memory Component | Exact Formula / Size | Case A (`2048` Atlas + `512` Ctrl) | Case B (`2048` Atlas + `1024` Ctrl) |
| :--- | :--- | :---: | :---: |
| **Sobel `colorTarget` + `gbufferTarget`** | `1600*900*24 + 800*450*8 = 37,440,000 B` | **`35.71 MiB`** | **`35.71 MiB`** |
| **Shared `albedoAtlas` (RGBA8 + mips)** | `2048*2048*4 * 1.3333 = 22,369,621 B` | **`21.33 MiB`** | **`21.33 MiB`** |
| **`uInkAoTex` + `uMaterialCtrlTex` (no mips)** | `2 * 512^2 * 4 = 2.00 MiB` / `2 * 1024^2 * 4 = 8.00 MiB` | **`2.00 MiB`** | **`8.00 MiB`** |
| **`faceAtlasTex` (Cat 4 Track B only, `640x256`)** | `640*256*4 = 655,360 B` (`0` in `real_3d`) | `0.63 MiB` (max) | `0.63 MiB` (max) |
| **Geometry VBOs + `USHORT` IBOs (`~30k` v, `~49k` tris)** | `30,000*76 + 49,000*6 = 2,574,000 B` | **`2.45 MiB`** | **`2.45 MiB`** |
| **Scoped Sparse FACS/PSD Morphs (`DataArrayTexture`)** | Worst-case `~28k` verts * `16`–`18` targets (`16 B/v/t` scoped: `HeroBody` + `facial` + `Garment`) | **`6.23–7.69 MiB`** | **`6.23–7.69 MiB`** |
| **`uDualQuatTex` + `uSmearVelTex` (`<= 128` bones)** | `2*128*16 + 128*16 = 6,144 B` | **`0.01 MiB`** | **`0.01 MiB`** |
| **TOTAL PEAK CLIENT VRAM** | Sum (`<= 84.0 MiB` Gate `G9`) | **`~68.36–69.82 MiB`** (`~68.4 MiB`) | **`~74.36–75.82 MiB`** (`~74.4 MiB`) |

3. **Binary GLB Size Proof (`<= 3.5 MiB = 3,670,016 B`):**
   - Geometry (`<= 30,000` UV-split verts × `76 B` + `49,000` tris × `6 B` `USHORT`): `~2.45 MiB`.
   - Sparse morphs (`accessor.sparse`): `~0.14–0.18 MiB`.
   - Shared `albedoAtlas` (`2048x2048` lossless PNG `compress_level=9` / lossless 256-color cel quantization when needed, matching `clean_stage4_uv_albedo_rig_glb.py:1274-1275` & `albedo_projector.py:179-192`) + optional `512` control PNGs: `~0.55–0.85 MiB`.
   - **Power-of-Two Adaptive PNG Size Gate:** If `len(glb_bytes) > GLB_MAX_BYTES`, deterministically downsize `albedoAtlas` **`2048 -> 1024` lossless PNG** (strictly power-of-two, zero NPOT `1536`, zero JPEG fallback!) -> saves `~0.4–0.6 MiB` so `len(glb_bytes) <= 3.5 MiB` is guaranteed.

### 4.3 Required Extensions to `clean_stage4_uv_albedo_rig_glb.py`

1. **`estimate_real_client_vram_mb(...)` (`:1218-1244`):**
   - Sum VBO/IBO/morphs across **all** `submeshes[]`, count **all** embedded textures (`albedoTex` w/ mips `1.334x`, optional `uInkAoTex`, `uMaterialCtrlTex`, `faceAtlasTex`), `uDualQuatTex` (`2*bone_count*16` if `> 64`), `uSmearVelTex`, and set `runtime_rt_bytes = 37_440_000` (`35.71 MiB` matching `SobelEdgePass.ts:703-716, 850-854` MSAA=2x at `1600x900`).
2. **`pack_and_verify_glb(...)` (`:1247-1528`):**
   - Accept optional `submeshes: list[dict[str, Any]] | None = None` (`HeroBody`, `HeroGarmentAndHair`, `HeroProps`, and Cat 4 `facial_eyes_mouth`), all referencing unified `skin: 0` (`three3dRigRuntime.ts:3243`).
   - Pack per-submesh `USHORT` (when `< 65,535` verts) indices, sparse `targets[]` where present, `extras: {"disableInvertedHull": True}` on both `mesh` and `node` for `facial_eyes_mouth` (`three3dRigRuntime.ts:2159-2161`), and optional `ink_ao_png`/`material_ctrl_png`/`face_atlas_png` + `materialControlMeta`/`faceAtlasMeta`.
   - Emit measured `cleftSeparationMm` and `artificialPegCount = 0`.
3. **`verify_binary_glb_bytes(glb_bytes)` (`:1531-1607`):**
   - Validate **ALL** `gltf["meshes"]` and **ALL** primitives (`POSITION`, `NORMAL`, `TEXCOORD_0`, `TEXCOORD_1` `VEC3`, `_IS_HEAD_FRONT`, `_INK_WEIGHT`, `JOINTS_0`, `WEIGHTS_0` sum `1.0 ± 1e-6`, non-negative weights, combined unique verts `<= 65,535`, finite morphs, all PNG magic headers `\x89PNG\r\n\x1a\n`, `len(glb) <= 3.5 MiB`, `"Built with DINOv3"` in `asset.extras`).

---

## 5. Synced DAG, Speed, Timeout Stack & Mode A Cost Budget

### 5.1 Stage-by-Stage Latency, Hardware & Honest Modal Rates

Synced 1:1 with `PROOF_SPEED_HARDWARE_COST.md` (honest Modal container rates: `L4 4c/16G = $0.00029392/s`, `L40S 4c/32G = $0.00067644/s`, `16c/16G CPU = $0.00024512/s`, `2c/4G Orch CPU = $0.00003508/s`):

| Stage / Operation | Container & Honest Rate | Precision / Acceleration | Warm Latency | Cold Latency | Status Tag |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Stage 1A (Cat 1 Pre-3D Gate)** *(gates `1B \|\| 2` in Case B; `<0.4s` skip in Case A)* | `L4 4c/16G` (`$0.00029392/s`) | DWPose + SAM-2.1 + LaMa ONNX (`CUDA`) | `~2–4s` (Case B) / `<0.4s` (Case A) | `+6–10s` | `[REQUIRES BENCHMARK]` |
| **Stage 1B (Cat 1 MV-Adapter + SAM2)** *(parallel w/ Stage 2)* | `L4 4c/16G` (`$0.00029392/s`) | `BF16`, `flash_attn`, `torch.compile` (`/weights/inductor_cache`) | `~14–18s` | `+8–12s` | `[REQUIRES BENCHMARK]` *(baseline `~22–28s`)* |
| **Stage 2A**: SDXL LCM-LoRA Relight + `TRELLIS.2-4B-512` Base | `L40S 4c/32G` (`$0.00067644/s`) | `LCM-LoRA` (10 steps) + `BF16` + `flash_attn` + `torch.compile` | `~5–8.8s` (`~6.6s` T2 baseline `[VERIFIED IN CODE/LOGS]`) | `+15–18s` | `[VERIFIED IN CODE/LOGS]` / `[REQUIRES BENCHMARK]` |
| **Stage 2B**: Zero-`bpy` `SAMPart3D` (`PTv3-object` 1-pass + SAM-2.1 Z-buf) | Same `L40S` (in-container) | `torch.bfloat16`, `spconv`, `torch_cluster` / `pointops` | `~1.5–2.5s` | `+2–3s` | `[REQUIRES BENCHMARK]` |
| **Stage 2C**: `TRELLIS.2-4B-512` Body-Only Amodal Pass *(if outerwear)* | Same `L40S` (cached `_STAGE2_T2_CACHE`) | `BF16` + `flash_attn` + `torch.compile` (`0s` if no outerwear) | `~4–7s` | `+0s` (cached!) | `[REQUIRES BENCHMARK]` |
| **Stage 2D**: `TRELLIS.2-4B-512` `HeroProps` *(if `prop_segments[]`)* + `K=24` reg | Same `L40S` (cached) | `BF16` + `flash_attn` (`0s` if 0 props) | `~2.5–4.5s` | `+0s` (cached!) | `[REQUIRES BENCHMARK]` |
| **Stage 3**: Parallel `solid_1 \|\| solid_2` + `fast_simplification` + **`2 x 8`-thread Blender 4.2** + Garment Closure + Cleft + Cat 4 Face | `16c/16G` CPU (`$0.00024512/s`) | `ThreadPoolExecutor(2)`: Worker 1 (`HeroBody` 8t) \|\| Worker 2 (`Garment+Props` 8t) | `~18–26s` | `~22–28s` | `[REQUIRES BENCHMARK]` |
| **Stage 4A (Cat 2 Neural Rig)** | Dedicated `L4 4c/16G` (`$0.00029392/s`) | `BF16` + `flash_attn` + `torch.compile` | `~2–5s` | `+6–8s` | `[REQUIRES BENCHMARK]` |
| **Stage 4B (Cat 3 UV/Albedo/Multi-GLB + Cat 4 FACS/PSD)** | `2c/4G` Orch CPU (`$0.00003508/s`) | Vectorized NumPy UV + `splu <= 60k` + `dijkstra` | `~4–6s` | `0s` (in-process) | `[REQUIRES BENCHMARK]` |
| **CRITICAL PATH WALL TIME** | `S1A + max(S1B, S2) + S3 + S4A + S4B` | Parallel `L4 \|\| L40S` | **`~46–58s` warm** | **`~80–98s` cold** | `[REQUIRES BENCHMARK]` |

### 5.2 Synced Timeout Hierarchy & Mode A Cost Verification (`R5`, `R6`)

1. **Strict Monotonic Timeout Stack (Fixes `680s > 320s` & `360s` Reaper Collision):**
   - `Stage 1A (L4)`: **`timeout = 60s`** (no `enable_memory_snapshot`)
   - `Stage 1B (L4)`: **`timeout = 110s`** (no `enable_memory_snapshot`)
   - `Stage 2 + Cat 3 Part Synth/Body-Amodal/Props (L40S)`: **`timeout = 140s`** (no `enable_memory_snapshot`)
   - `Stage 3 Multi-Part + Face Remesh (16c CPU)`: **`timeout = 130s`**
   - `Stage 4A Neural Rig (Dedicated L4)`: **`timeout = 60s`** (no `enable_memory_snapshot`)
   - `Orchestrator (process_clean_hero_route_b_cpu, 2c/4G CPU)`: **`timeout = 320s`** with **`ORCHESTRATOR_SOFT_DEADLINE_SEC = 260s`** (early-abort polling loop reserving `60s` for `_cancel_modal_call_safe` + signed webhook + D1 settlement)
   - `Worker Reaper (worker/index.js:6631)`: **`processingCutoff = 420s`** (`420_000 ms`, strictly `> 320s` Orchestrator timeout!)
2. **Mode A Cost Check (`<= 2,600.96 TL/month` GPU cap, `RIG_RESERVE_USD_BY_TIER.hero_3d = 0.075`):**
   - Accelerated warm Cat 1–4 (`L4 S1A+S1B ~18s` = `$0.0055` + `L40S S2 ~18–22s` = `$0.0127–$0.0154` + `16c S3 ~22s` = `$0.0055` + `L4 S4A ~4s` = `$0.0014` + `2c Orch ~48s` = `$0.0017`) = **`~$0.0268–$0.0295` (`~1.37–1.51 TL/job`)**, supporting **`~1,720–1,900 hero jobs/month`** under `$50.80` (`2,601 TL`) and fitting well inside **`$0.075` (`3.84 TL`)** reservation (`[REQUIRES BENCHMARK]`).

---

## 6. Fail-Closed Error Gates & Verification Plan

### 6.1 Explicit Fail-Closed Error Codes (`R1` — Zero Silent Fallbacks)

| Gate / Error Code | Trigger Condition | Action |
| :--- | :--- | :--- |
| **`STAGE2_PART_FAILED`** | `PTv3-object` missing/unloaded; `TRELLIS.2` Body-Only Amodal `HeroBody` violates `bounds_mm.y >= 0.85 * base_h`, `bounds_mm.z >= 220.0`, or exposed `front_silhouette_iou >= 0.80`; any garment/hair shell empty/degenerate; `HeroProps` collapsed or boot clearance `< 8.0 mm`; or `assert_license_quarantine()` detects `diso`/`FlashVDM`/`Hunyuan`/`nvdiffrast`/`bpy`. | Abort immediately, cancel sibling Modal calls, dispatch failed webhook so D1 `cost_settled=1` refunds cleanly. |
| **`STAGE3_QUALITY_GATE_FAILED`** | Combined structural quads `< 18000`; ANY structural submesh (`HeroBody`, `HeroGarmentAndHair`, `HeroProps`) has `quadRatio < 1.0`, `not isWatertight`, `nonManifoldEdges > 0`, or `boundaryEdges > 0`; `VOXEL_SIZE_HERO_M != 0.0040`; `artificialPegCount > 0`; `has10Fingers and cleftSeparationMm < 3.0`; or garment radial clearance `< 3.2 mm`. | Abort immediately, cancel sibling Modal calls, settle/refund cleanly. |
| **`GLB_VERIFY_FAILED` / `CLIENT_VRAM_EXCEEDED`** | Multi-primitive `verify_binary_glb_bytes` fails on any submesh (`TEXCOORD_1 != VEC3`, `WEIGHTS_0` sum error `> 1e-6`, `len(glb) > 3.5 MiB`, missing `Built with DINOv3`, total unique vertices `> 65,535`, `structuralDrawCalls > 15`), or `estimate_real_client_vram_mb` `> 84.0 MiB`. | Fail closed before R2 upload/completion; never emit corrupt GLB. |

### 6.2 Concrete Implementation & Verification Checklist (Execution Phase)

1. **Modal Image & Quarantine (`modal_app.py`):**
   - Keep `"hy3dgen"`, `"hunyuan3d"`, `"flashvdm"`, `"nvdiffrast"`, `"bpy"`, `"bmesh"`, `"pymeshlab"`, `"smplx"` in `BANNED_COMMERCIAL_MODULES` and add `"diso"`. Explicitly ensure `HoloPart` and `OmniPart` are NOT installed.
   - Install `spconv` (`Apache-2.0`), `torch-cluster` (`MIT`, `cu124` PyG wheel), and `/opt/SAMPart3D` (`MIT`, `bpy`-stripped, `libs/pointops` MIT compiled for `CUDA 12.4.1 / PyTorch 2.5.1` or `torch_cluster` KNN/FPS fallback) + download `yhyang-myron/SAMPart3D` (`ptv3-object.pth`) into `/weights`.
   - Sync Modal billing rates (`$0.00029392/s` L4 `4c/16G`, `$0.00067644/s` L40S `4c/32G`), timeouts (`Stage 1A=60s, Stage 1B=110s, Stage 2=140s, Stage 3=130s, Stage 4A=60s, Orchestrator=320s w/ 260s soft deadline`), and `worker/index.js:6631` `420s` reaper.
2. **Stage 2 Multi-Part & `HeroProps` Module (`pipeline/clean_stage2_multipart_garment.py` + `clean_stage2_trellis2_geometry.py`):**
   - Implement zero-`bpy` `SAMPart3D` multi-view Z-buffer projection + frozen `PTv3-object` clustering.
   - Implement `TRELLIS.2-4B` Body-Only Amodal Pass (with `LCM-LoRA` relight) + silhouette/landmark lock + `STAGE2_PART_FAILED` checks.
   - Implement 3D `HeroProps` synthesis from Cat 1 `prop_segments[]` + `register_held_prop_k24` palm grip & `>= 8.0 mm` boot clearance.
3. **Stage 3 Multi-Submesh Quad Remesh (`pipeline/clean_stage3_blender_quad.py`):**
   - Implement `run_stage3_multipart_quad_remesh(...)` using **`2` parallel `8`-thread Blender 4.2 workers** (`HeroBody` `13.5k` || `HeroGarmentAndHair` `5.5k` + `HeroProps` `2.0k`) with per-component `solid_1 || solid_2` (`0.0040 m`), hidden-surface garment closure, `>= 6.0 mm` hems, `>= 3.2 mm` radial clearance, `5–10 mm` collar/scalp embed, and measured `cleftSeparationMm >= 3.0` (`artificialPegCount == 0`).
4. **Stage 4 Multi-Submesh Packer & VRAM Alignment (`pipeline/clean_stage4_uv_albedo_rig_glb.py`):**
   - Extend `unwrap_clean_uv_blender` & `bake_multiview_cel_albedo` for the shared `2048x2048` atlas including **Cat 4's `12.1%` (`798x635 px`) `facial_eyes_mouth` UV slot**.
   - Extend `pack_and_verify_glb`, `verify_binary_glb_bytes`, and `estimate_real_client_vram_mb` (`35.71 MiB` RT VRAM, POT `2048 -> 1024` lossless PNG, unified `skin: 0`, `disableInvertedHull` extras).
5. **Automated & Live Benchmark Gates (`[REQUIRES BENCHMARK]`):**
   - Unit tests (`tests/test_cat3_multipart_garment.py`): verify multi-submesh `pack_and_verify_glb` + `verify_binary_glb_bytes` (including Cat 4 `facial_eyes_mouth` UV slot & `disableInvertedHull`), `35.71 MiB` RT + `~68.4–74.4 MiB <= 84.0 MiB` VRAM, `<= 3.5 MiB` GLB, `13 <= 15` draw calls, `diso`/`FlashVDM`/`Hunyuan`/`bpy` quarantine tests, `cleftSeparationMm < 3.0` fail-closed test.
   - Live Modal Benchmark (`BM-04` & `BM-05`): measure `PTv3-object` (`pointops` vs `torch_cluster`), `TRELLIS.2` Body-Only Amodal latency/IoU, `2 x 8`-thread Blender remesh latency, and `read_file` visual verification on Baron (`+120°` arm, `90°` sit/step) + skirted character.

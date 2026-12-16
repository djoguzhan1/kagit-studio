# Kâğıt Studio — Category 2 Plan: Gerçek Sinir Ağı İskeleti & Ağırlık (`PLAN_CAT2_NEURAL_SKELETON_WEIGHTS.md`)

**Role:** Category 2 Planning Architect (`Stage 4A: Neural Skeleton Prediction + Semantic Bone Canonicalizer + Multi-Submesh DQS Skinning`)  
**Target Codebase:** `C:\Users\salat\Downloads\kagit-studio` (read-only during planning)  
**Strict Scope Boundary:** Owns **ONLY Stage 4A** (broken baseline Stage 4A repair, neural skeleton & weight engine, semantic bone canonicalization, multi-submesh DQS weight transfer, WebGL2 DQS `<=64`/`<=256` palette contract, and Cat 4 facial bone handoff). Excludes Cat 1 2D A-pose/prop segmentation, Cat 3 3D part/garment splitting/remeshing, and Cat 4 3D face sculpt/FACS/multi-mesh GLB packing.  
**Quality Target:** `>= 95%` anatomical/deformation quality, `0` silent fallbacks, `0` fake box-peg geometry, `0` commercial-license violations, `0` unverified guesses.

---

## 0. Evidence Tagging Legend (Zero-Guessing Protocol)

- `[VERIFIED IN CODE/LOGS]` — Directly observed in `kagit-studio` source files, `CURRENT_BASELINE_AUDIT.md`, `WORK_LOG_ENTRIES.md` (#32–#51), or live `unittest`/`vitest` runs.
- `[VERIFIED VIA EXTERNAL SOURCE]` — Directly verified from upstream GitHub repositories (`Seed3D/Puppeteer`, `VAST-AI-Research/UniRig`), NeurIPS/SIGGRAPH papers, or HuggingFace model cards/repos.
- `[REQUIRES BENCHMARK]` — Projected runtime/VRAM/latency on Modal L4 / L40S / 16c CPU after clean-room porting; MUST be measured in live Modal Phase 0 benchmark before production flip.

---

## 1. Phase 0 Mandatory Prerequisite: Repairing the Broken `#51` Stage 4A Baseline

### 1.1 Exact Verified Failure State `[VERIFIED IN CODE/LOGS]`
- During the Work-Log #51 rollback (`2026-12-16 14:27:05`), `server/kagit_ai_pipeline/pipeline/clean_stage4_uv_albedo_rig_glb.py` was left with **two dangling calls** to symbols that do not exist anywhere in `server/kagit_ai_pipeline/`:
  1. `clean_stage4_uv_albedo_rig_glb.py:1196`: `build_zero_template_mat_skeleton_and_weights(...)` calls undefined `build_geodesic_mat_skeleton_and_weights(...)` -> **`NameError` at runtime** (**Owned by Cat 2**).
  2. `clean_stage4_uv_albedo_rig_glb.py:1805`: `run_stage4_uv_albedo_rig_glb(...)` calls undefined `build_sparse_facs_and_psd_morph_targets(...)` -> **`ImportError` on `tests/test_clean_core_v2.py:28` and `NameError` at runtime** (**Owned by Cat 4**).
- Additionally, `modal_app.py:4109-4112, 4130` hardcodes `"blendshapes": {"totalCount": 0}` and `"morphTargetCount": 0` in `build_clean_core_v2_production_result`, contradicting `:4077-4079` (**Owned by Cat 4**).
- **Existing Verified Code Ready to Restore/Adapt:** `server/kagit_ai_pipeline/pipeline/mat_skeleton_dqs.py` (1,772 lines) already implements:
  - `analyze_128_slabs` (`:236-398`)
  - `extract_mat_skeleton` (`:786-1080`)
  - `compute_biharmonic_heat_weights` (`:1310-1529`) — spatial welding (`round(xyz, 5)`), lumped Voronoi mass, clamped cotangent Laplacian `scipy.sparse.linalg.splu(A_FF)` + matrix-free CG fallback, geodesic barrier across non-adjacent part boundaries (`GEODESIC_BARRIER_LAMBDA = 50.0`), rigid vertex pins `[1,0,0,0]`, top-4 prune, residual-absorbed `float32` normalization (`sum == 1.0 ± 1e-6`).
  - `deform_vertices_dqs` (`:1625-1652`).

### 1.2 Exact Phase 0 Repair Design for `:1196` (`build_geodesic_mat_skeleton_and_weights`)
Before enabling Neural Skeleton inference, implement `build_geodesic_mat_skeleton_and_weights(...)` inside `clean_stage4_uv_albedo_rig_glb.py` (or a dedicated `pipeline/clean_stage4_rig_neural.py` imported by `:1196`) with this exact return contract consumed by `pack_and_verify_glb` (`:1247-1528`), `render_stage4_diagnostics` (`:1614-1754`), and `test_clean_core_v2.py:137-144`:

```python
# Required return dict contract for build_geodesic_mat_skeleton_and_weights(...) [VERIFIED IN CODE/LOGS]
{
    "joints": list[tuple[str, int, np.ndarray]],   # (name, parent_idx [-1 for root], head_xyz float32[3])
    "joint_pos": np.ndarray,                       # (B, 3) float32 joint head positions
    "joints_uv": np.ndarray,                       # (V_uv, 4) uint16 bone indices (mapped via orig_idx)
    "weights_uv": np.ndarray,                      # (V_uv, 4) float32 L1-normalized weights (row-sum err <= 1e-6)
    "ibm": np.ndarray,                             # (B, 4, 4) float32 column-major inverse bind matrices (T^-1)
    "bones": list[dict[str, Any]],                 # Canonical BoneSpec[] (id, name, parentId, head, tail, partId)
    "secondaryChains": list[dict[str, Any]],       # XPBDChainBank specs (chainName, boneIds, radiiMm, stiffness, damping, gravityScale)
    "rig_meta": {
        "method": str,                             # "PuppeteerNeural+Biharmonic" | "UniRigNeural+Biharmonic" | "ZeroTemplateMAT"
        "boneCount": int,
        "has10Fingers": bool,
        "cleftSeparationMm": float,
        "allJointsInsideMesh": bool,
        "eyesOnFaceNotHat": bool,
        "tongueInsideBuccalPocket": bool,
        "weightsNormalized": bool,
        "maxWeightNormError": float,               # <= 1e-6
        "dqsRestResidual": float,                  # <= 1e-4
    },
}
```

**Phase 0 Verification Gate:**
- `build_geodesic_mat_skeleton_and_weights` immediately unblocks `build_zero_template_mat_skeleton_and_weights` (`clean_stage4_uv_albedo_rig_glb.py:1196`) using the existing verified `mat_skeleton_dqs.py` solver + interior joint containment (`allJointsInsideMesh == True`, `eyesOnFaceNotHat == True`, `tongueInsideBuccalPocket == True`) as the deterministic baseline repair.
- Full `tests/test_clean_core_v2.py` execution additionally requires Cat 4's Phase 0 repair of `build_sparse_facs_and_psd_morph_targets` at `:1805` (`SPEC.md §4.4`).

---

## 2. Empirical Model Evaluation: `Seed3D/Puppeteer` (Apache 2.0) vs `VAST-AI-Research/UniRig` (MIT)

### 2.1 Verified Upstream Facts & Benchmarks

| Dimension | `Seed3D/Puppeteer` (ByteDance Seed / NTU / A*STAR) | `VAST-AI-Research/UniRig` (Tsinghua / VAST / Tripo) |
| :--- | :--- | :--- |
| **Repo & Paper** | `github.com/Seed3D/Puppeteer` · NeurIPS 2025 Spotlight (`arXiv:2508.10898`) `[VERIFIED VIA EXTERNAL SOURCE]` | `github.com/VAST-AI-Research/UniRig` · SIGGRAPH 2025 `[VERIFIED VIA EXTERNAL SOURCE]` |
| **HuggingFace Hub** | `huggingface.co/Seed3D/Puppeteer` (trained on `Seed3D/Articulation-XL2.0`) `[VERIFIED VIA EXTERNAL SOURCE]` | `huggingface.co/VAST-AI/UniRig` (already referenced in `modal_app.py:1006-1009`) `[VERIFIED IN CODE/LOGS]` |
| **License** | **Apache License 2.0** (code + weights; commercial-safe) `[VERIFIED VIA EXTERNAL SOURCE]` | **MIT License** (code + weights; commercial-safe) `[VERIFIED VIA EXTERNAL SOURCE]` |
| **Skeleton Architecture** | Auto-regressive transformer with joint-based tokenization + hierarchical sequence ordering `[VERIFIED VIA EXTERNAL SOURCE]` | `OPT-350M` autoregressive transformer (*Skeleton Tree GPT*) + frozen **Michelangelo** shape encoder `[VERIFIED VIA EXTERNAL SOURCE]` |
| **Skinning Architecture** | Attention network with **topology-aware joint attention** encoding skeletal graph distances + bone-point cross-attention `[VERIFIED VIA EXTERNAL SOURCE]` | **Bone-Point Cross-Attention** network conditioned on skeleton & point cloud `[VERIFIED VIA EXTERNAL SOURCE]` |
| **Parameter Counts & Checkpoint Sizes** | Skinning: **44.3M** (`depth=1`), **87.7M** (`depth=2`), **130.9M** (`depth=3`). Skeleton ckpt: **~4.4 GB** `.pth`; `skinning_ckpts/` folder total **~18.8 GB** `[VERIFIED VIA EXTERNAL SOURCE]` | Skeleton (`OPT-350M` + Michelangelo): `skeleton/articulation-xl_quantization_256/model.ckpt` **~1.44 GB** (`skeleton/rignet` **622 MB**). Skinning: `skin/articulation-xl/model.ckpt` **~4.38 GB** `[VERIFIED VIA EXTERNAL SOURCE]` |
| **Benchmark Skeleton Speed** | **1.5s** average on Articulation-XL2.0-test (fastest; vs RigNet 4.5s, Pinocchio 3.9s) `[VERIFIED VIA EXTERNAL SOURCE]` | **2.9s** average on Articulation-XL2.0-test (1.9× slower than Puppeteer) `[VERIFIED VIA EXTERNAL SOURCE]` |
| **Minimum Inference VRAM** | **>= 8 GB** CUDA VRAM `[VERIFIED VIA EXTERNAL SOURCE]` | **>= 8–12 GB** CUDA VRAM `[VERIFIED VIA EXTERNAL SOURCE]` |
| **Target Stack Compatibility** | Upstream targets **Python 3.10.13 + PyTorch 2.1.1 + CUDA 11.8** (`flash-attn==2.6.3`, `torch-scatter`, `pytorch3d` wheel for `py310_cu118_pyt211`) `[VERIFIED VIA EXTERNAL SOURCE]` | Upstream targets **Python 3.11 + PyTorch >= 2.3.1** (`spconv-cu12x`, `torch_scatter`, `torch_cluster`, `flash_attn`) — matches Modal Python 3.11 + PyTorch 2.5.1! `[VERIFIED VIA EXTERNAL SOURCE]` |

### 2.2 Transitive Dependency Quarantine Audit (`BANNED_COMMERCIAL_MODULES` in `modal_app.py:313-330`)

`modal_app.py:313-329` strictly forbids importing, installing, or discovering at runtime:
`("nvdiffrast", "nvdiffrec", "hy3dgen", "hunyuan3d", "briarmbg", "era3d", "unique3d", "make_it_animatable", "pymaxflow", "pygco", "pymeshlab", "smplx", "flashvdm", "bpy", "bmesh")` (`[VERIFIED IN CODE/LOGS]`).

#### A. `Seed3D/Puppeteer` Dependency Audit `[VERIFIED VIA EXTERNAL SOURCE]`
1. **Banned Modules in Upstream Repo:**
   - `bpy==4.2.0` is used ONLY in `export.py` (FBX conversion).
   - `nvdiffrast` is used ONLY in the `animation/` differentiable video-guided optimization pipeline.
   - `pymeshlab` appears in upstream `requirements.txt` for mesh preprocessing/conversion helpers.
   - `pytorch3d` (MIT/BSD) requires prebuilt CUDA wheels (`py310_cu118_pyt211`) and does NOT have official wheels for Modal's **Python `3.11` + PyTorch `2.5.1+cu124`** (`modal_app.py:662, 693`), meaning building `pytorch3d` from source would bloat Docker builds and risk CUDA `12.4` C++ ABI breaks.
2. **Clean-Room Inference Feasibility (Proven Path, Compatibility `[REQUIRES BENCHMARK]`):**
   - Stage 4A **NEVER** runs `export.py` (we pack binary glTF 2.0 directly in `clean_stage4_uv_albedo_rig_glb.py`) and **NEVER** runs `animation/` (Three.js handles animation in `three3dRigRuntime.ts`).
   - Therefore, we **DO NOT** `pip install -r Puppeteer/requirements.txt`. Instead, we vendor ONLY the Apache-2.0 `skeleton/` and `skinning/` inference model definitions into `/opt/PuppeteerInfer`, installing **zero** `bpy`, **zero** `nvdiffrast`, and **zero** `pymeshlab`!
   - Any `pymeshlab` mesh loading / sampling calls are replaced 1:1 with `trimesh` + `numpy`/`scipy` (already in Modal `_image`, `modal_app.py:719-722`).
   - Any `pytorch3d` point-cloud utilities (e.g., `sample_farthest_points`, `knn_points`) are replaced 1:1 with `scipy.spatial.cKDTree` (for k-NN) and pure-PyTorch / NumPy Farthest Point Sampling (FPS over `8,192` points, projected `< 12 ms` on L4 GPU `[REQUIRES BENCHMARK]`).
   - `flash-attn==2.7.3` (`+cu12torch2.5`) is **already compiled and verified** in Modal's `_image` (`modal_app.py:741`).
   - **Mandatory Phase 0 Port Verification (`[REQUIRES BENCHMARK]`):** Running the clean-room `Seed3D/Puppeteer` (`skeleton/` + `skinning/`) port under **Python `3.11` + PyTorch `2.5.1+cu124` without `pytorch3d`/`bpy`/`nvdiffrast`/`pymeshlab`** (including checkpoint `.pth` deserialization and parity vs reference `Py 3.10 / torch 2.1.1`) **MUST** be validated in a live Modal container probe before production flip; if any unresolvable `pytorch3d` operator break occurs, build config switches explicitly to `KAGIT_NEURAL_RIG_BACKEND="unirig"` (MIT, native Python 3.11 + PyTorch >= 2.3.1).

#### B. `VAST-AI-Research/UniRig` Dependency Audit `[VERIFIED IN CODE/LOGS]` + `[VERIFIED VIA EXTERNAL SOURCE]`
1. **Current Repo Bug Discovered (`[VERIFIED IN CODE/LOGS]`):**
   - `modal_app.py:1006-1009` already downloads `VAST-AI/UniRig` into `/weights/UniRig`, and `mesh_synth_3d.py:1707-1810` (`run_unirig_route_c_skeleton`) tries `from unirig import UniRigSkeletonPredictor`.
   - **HOWEVER**, neither `_image` (`modal_app.py:688-691`) nor `_unirig_route_c_image` (`modal_app.py:919-939`) actually clones `VAST-AI-Research/UniRig` or installs `spconv` / `torch_scatter` / `torch_cluster`! Thus `run_unirig_route_c_skeleton` currently fails `ImportError` at `:1757` and falls back silently to `_extract_reeb_graph_skeleton` at `:1792`!
2. **Banned Modules in Upstream Repo:**
   - `bpy` is used ONLY in `src/inference/extract.py` / `merge.py` (FBX/VRM conversion) and Blender addon (`blender/add-on-vrm-v2.20.77_modified.zip`).
   - `pymeshlab` / `open3d` appear in upstream preprocessing utilities.
   - Core neural inference (`OPT-350M` + `Michelangelo` + `Bone-Point Cross Attention`) uses `torch`, `transformers`, `spconv-cu124`, `torch_scatter`, `torch_cluster`, `trimesh`, `flash_attn` — **100% free of `bpy`, `pymeshlab`, `nvdiffrast`, `smplx`** when `.npz`/point-cloud tensors are fed directly in-memory from Stage 3 quad mesh!

### 2.3 Final Engine Selection & Fail-Closed Rule
- **Primary Engine (`hero_3d` Route B): Clean-Room `Seed3D/Puppeteer` (Apache 2.0, `depth=2` 87.7M topology-aware skinning)** — selected because it is **1.9× faster** (`1.5s` vs `2.9s` skeleton) and uses explicit skeletal graph-distance attention for higher skinning accuracy on articulated characters `[VERIFIED VIA EXTERNAL SOURCE]`.
- **Validated Secondary / Fallback-Free Alternative (`route_c_creature` & Build-Time A/B Gate): Clean-Room `VAST-AI-Research/UniRig` (MIT, `OPT-350M` + `Michelangelo`)** — native Python `3.11` + PyTorch `2.5.1+cu124`, ideal if Phase 0 live container build encounters any unresolvable `Puppeteer` checkpoint/PyTorch3D operator mismatch (explicitly selected by build config `KAGIT_NEURAL_RIG_BACKEND="puppeteer" | "unirig"`, **NEVER silent runtime fallback to Reeb/MAT-only**!).
- **Fail-Closed Rule (`R1`):** If `KAGIT_ALLOW_CPU_FALLBACK == "0"` (mandatory in production `modal_app.py:648`) and neural inference fails or violates any geometric/weight invariant, Stage 4A **MUST raise `STAGE4_RIG_FAILED`** and cleanly settle/refund via webhook.

---

## 3. Full Articulated Bone Hierarchy & Semantic Canonicalizer

### 3.1 Why Neural Models Need a Semantic Bone Canonicalizer
Both `Seed3D/Puppeteer` and `VAST-AI-Research/UniRig` (general `Articulation-XL2.0` checkpoints) predict **3D joint positions $\mathbf{J} \in \mathbb{R}^{B_0 \times 3}$, parent edges $\mathbf{B}$, and raw vertex weights** without standardized engine bone names (`[VERIFIED VIA EXTERNAL SOURCE]`). Meanwhile, Kâğıt Studio's Three.js runtime (`three3dRigRuntime.ts:1529-1535, 2709, 3016-3023`) and `facialActing3dEngine.ts` require **exact canonical PascalCase bone IDs** (`[VERIFIED IN CODE/LOGS]`).

### 3.2 Complete Canonical Bone Hierarchy (Bipedal `hero_3d` Route B)

Every bone outputs `{ id, name, parentId, head: [x,y,z], tail: [x,y,z], partId, chainRole }`:

1. **Core Axial & Bendy Spine (6 bones — enables Disney S-curve squash/stretch & 100% runtime parity):**
   - **`Root`** (`pelvis`, `parentId: null`) -> **`Spine_01`** -> **`Spine_02`** -> **`Chest`** -> **`Neck`** -> **`Head`**.
   - **Exact Upper-Spine Naming Lock (`[VERIFIED IN CODE/LOGS]`):** `three3dRigRuntime.ts:1533` (`applyRelEuler('Chest', frame.chestPitchRad, 0, 0)`), `facialActing3dEngine.ts:6`, `mat_skeleton_dqs.py:894`, and `XPBDChainBank` (`Cape` parented to `Chest`) all require the exact canonical bone name **`Chest`**, and `buildBoneNameCandidates` (`three3dRigRuntime.ts:961-976`) does **NOT** currently alias `Spine_03` to `Chest`! Therefore, the upper spine bone MUST be named **`Chest`** (NEVER `Spine_03`), AND as belt-and-suspenders hardening we also extend `buildBoneNameCandidates` (`three3dRigRuntime.ts:970-975`, mirroring the `Jaw <-> tmj_jaw` alias) to alias `Chest <-> Spine_03`.
   - *Canonicalization Rule:* Trace the neural tree path from center-of-mass pelvic node (`yHip` from `analyze_128_slabs` + Cat 3 `torso` label) up to highest cranium-interior node (`yNeck`..`yCrown`, excluding Cat 3 `headgear` / hat vertices!). Arc-length resample `[Root -> Chest]` into 3 bendy segments (`Root -> Spine_01 -> Spine_02 -> Chest`).
2. **Clavicles, Arms & Hands (8 bones):**
   - Left (`+X`): `Shoulder_L` (`clavicle_L`, `parentId: Chest`) -> `UpperArm_L` -> `LowerArm_L` -> `Hand_L`.
   - Right (`-X`): `Shoulder_R` (`clavicle_R`, `parentId: Chest`) -> `UpperArm_R` -> `LowerArm_R` -> `Hand_R`.
   - *Canonicalization Rule:* Identify lateral neural chains branching near upper torso (`0.55..0.88 H`) using Cat 3 `arm_L/R` part labels + neural graph topology. Ensure `Shoulder_L/R` clavicle exists between `Chest` and glenohumeral shoulder joint (synthesized cleanly from neural chest-to-shoulder span if upstream predicted only 3 arm bones).
3. **Legs, Feet & Toes (10 bones):**
   - Left (`+X`): `Hip_L` (`parentId: Root`) -> `Thigh_L` -> `Shin_L` -> `Foot_L` -> `Toe_L`.
   - Right (`-X`): `Hip_R` (`parentId: Root`) -> `Thigh_R` -> `Shin_R` -> `Foot_R` -> `Toe_R`.
   - *Canonicalization Rule:* Trace neural chains descending from `Root` (`y <= yHip`) using Cat 3 `leg_L/R` labels; extract/fit `Toe_L/R` from ankle (`Foot_L/R` head) to distal anterior foot centroid (`+Z`).
4. **Optional 10-Finger Chains (0 or 38 bones — STRICTLY GATED, ZERO FAKE BOX PEGS!):**
   - **Hard Gate (`rig3dContracts.ts:73-80` & Work-Log #43):**
     - Finger bones are created **IF AND ONLY IF** Cat 3 reports `has10Fingers === true` AND `cleftSeparationMm >= 3.0` AND `_count_3d_hand_prongs` (`mat_skeleton_dqs.py:477`) detects `>= 4` distinct 3D distal prongs on BOTH `Hand_L` and `Hand_R`!
     - **ZERO fake `5x1x1` box-peg meshes (`#43`):** Cat 2 NEVER modifies or adds mesh geometry. If Cat 3 produced mitten/fused hands (`cleftSeparationMm < 3.0`), `has10Fingers = False` and `0` finger bones are emitted.
   - When gate passes (`38` bones, matching `mat_skeleton_dqs.py:1008-1035`):
     - Per side (`L`, `R`): `Thumb_{side}_{CMC,MCP,IP}` (3) + `{Index,Middle,Ring,Pinky}_{side}_{Metacarpal,MCP,PIP,DIP}` (16) = `19 × 2 = 38` bones, fitted along Cat 3's separated 3D finger prongs via `_fit_limb_chain_to_mesh` (`mat_skeleton_dqs.py:401`) so every phalanx joint lies strictly inside its finger prong (`SDF < -d_margin`).
5. **Facial Bones & Cat 4 Handoff (`3` or `8` bones — exported BEFORE Cat 4 skinning/packing!):**
   - `Jaw` (`parentId: Head`): Positioned at TMJ condyle `(head_cx, yTmj, zTmj)` strictly inside cranium bounds (`analyze_128_slabs` `zTmjRange`, `[VERIFIED IN CODE/LOGS]`).
   - `Eye_L`, `Eye_R` (`parentId: Head`): Placed at Cat 4 / Stage 1 ocular centers inside the **face** region (`face_y_bounds` from `sam_parts_meta["face_head"]`, strictly BELOW `head_top_hat` — **never inside hat**, enforcing `eyesOnFaceNotHat == True`!).
   - `Tongue_Base -> Tongue_Mid -> Tongue_Blade -> Tongue_Tip -> Tongue_Apex` (5 bones, `parentId: Jaw`): Emitted **ONLY** when `face_mode == "real_3d"` and `hasBuccalPocket == True` (`buccalPocketDepthMm >= 12.0`), strictly clamped inside `zTmjRange` (`tongueInsideBuccalPocket == True`, fixing Work-Log #43's `Tongue_Apex.tail.z = 0.0896` protrusion bug!).
   - **Cat 4 Handoff Payload (`Cat2ToCat4FacialHandoff`):**
     ```python
     {
         "skeletonBoneList": bones,              # Complete ordered BoneSpec[] (0..B-1)
         "headBoneIndex": int,                   # Index of "Head"
         "jawBoneIndex": int,                    # Index of "Jaw"
         "eyeLBoneIndex": int,                   # Index of "Eye_L"
         "eyeRBoneIndex": int,                   # Index of "Eye_R"
         "tongueBoneIndices": list[int],         # Ordered indices of Tongue_Base..Apex (empty if flat)
         "jointWorldPositions": np.ndarray,      # (B, 3) float32 rest positions
         "inverseBindMatrices": np.ndarray,      # (B, 4, 4) float32 IBMs
     }
     ```
     Cat 4 uses these exact bone indices to skin `facial_eyes_mouth` vertices rigidly (`Eye_L/R` `[1,0,0,0]`, upper socket `Head`, lower jaw `Jaw`, tongue `Tongue_*`) and append to the **same single `skins[0]`**!
6. **Dynamic Secondary Chains (`secondaryChains[]` — `XPBDChainBank` in `three3dRigRuntime.ts:2397-2418`):**
   - Neural tree branches located inside Cat 3's `HeroGarmentAndHair` secondary masks (`hair_*`, `skirt_*`, `cape_*`, `coattail_*`, `tail_*`, `hatbrim_*`) are extracted/clustered into 3–4 segment chains (`Hair_01..03`, `Cape_01..03`, `CoatTail_L_01..03`, `Skirt_01..03`, `Tail_01..03`), parented cleanly to `Head`, `Chest`, or `Root`, and exported in `modelMeta.skeleton.secondaryChains` with `{ chainName, boneIds, radiiMm, stiffness, damping, gravityScale }`.
7. **Prop Attachment Bones (`Prop_*` — matching Cat 1 `prop_segments[].attach_bone_hint`):**
   - For each Cat 1/Cat 3 prop (`cane`, `sword`, `hat_detached`, `bag`, etc.), Cat 2 appends `Prop_{id}` (`head` at Cat 1 `grip_xy_norm` projected onto Cat 3 `HeroProps` centroid, `tail` along prop principal SVD axis), parented to `attach_bone_hint` (`Hand_R`, `Hand_L`, `Head`, `Chest`, or `Root`).

### 3.3 Interior Joint Containment Gate (`allJointsInsideMesh`)
Every canonicalized anatomical joint (`Root..Toe`, `Jaw`, `Eye_L/R`, `Tongue_*`) is validated against the Cat 3 `HeroBody` watertight mesh using ray-parity / local slab centroid containment (`_snap_joint_interior` + `_fit_limb_chain_to_mesh` from `mat_skeleton_dqs.py:401-475, 1588-1606`, `d_margin = 0.005 m`). Any joint outside its target part shell is pulled inward along `-n_surf` and logged; if any core joint remains unrecoverable (`NaN` or `> 20 mm` outside), fail closed with `STAGE4_RIG_FAILED`.

---

## 4. Multi-Submesh Neural + Biharmonic Skinning & Weight Transfer

### 4.1 Hybrid Neural-Biharmonic Weight Architecture (No Soft Bleed, No Tearing)

Running neural skinning directly on all 20k–40k vertices across 3+ submeshes is both slow and risks cross-garment/cross-limb bleed. Cat 2 executes a **3-tier deterministic weight pipeline**:

1. **Tier A — `HeroBody` (Primary Watertight Quad Mesh, `>= 18,000` quads):**
   - **Step A1 (Subsampled Neural Prediction):** Uniformly + curvature-weighted sample `N_pc = 8,192` surface points & normals from `HeroBody` (matches `Puppeteer`'s native `--input_pc_num 8192` `[VERIFIED VIA EXTERNAL SOURCE]`). Run Puppeteer's `depth=2` topology-aware joint attention skinning network (mapped from neural bones -> canonicalized `BoneSpec[]` indices) to produce `(8192, B)` raw bone probabilities $W_{\text{neural}}$.
   - **Step A2 (Fast Normal-Aligned k-NN Projection to Full `HeroBody`):** For every vertex $v_i \in \text{HeroBody}$ (`~19k–25k` vertices), query `k = 8` nearest points in the `8,192` neural point cloud via `scipy.spatial.cKDTree` (projected `< 0.15s` `[REQUIRES BENCHMARK]`), weighting neighbors by Gaussian spatial kernel $\exp(-\|d\|^2 / 2\sigma^2)$ gated by **normal alignment** $\max(0, \mathbf{n}_i \cdot \mathbf{n}_j)^2$ and **same Cat 3 part label** (so inner thigh L never samples inner thigh R!).
   - **Step A3 (Geodesic-Barrier Clamped Cotangent Screened Biharmonic Refinement):** Feed the projected weights as the prior `prior` (replacing the pure Euclidean `exp(-dists^2)` prior in `mat_skeleton_dqs.py:1407`) into `compute_biharmonic_heat_weights` (`mat_skeleton_dqs.py:1310-1529`) with `scipy.sparse.linalg.splu(A_FF)` + `GEODESIC_BARRIER_LAMBDA = 50.0` across non-adjacent Cat 3 body parts (`arm_L` vs `torso`, `leg_L` vs `leg_R`).
   - *Why Hybrid beats Raw Neural alone:* Eliminates point-cloud sampling noise, removes jagged weights at UV/quad boundaries, enforces `C^1` smoothness along surface geodesics, and guarantees `0` cross-limb weight bleed!

2. **Tier B — `HeroGarmentAndHair` (Multi-Layer Outerwear, Skirt, Cape, Hair from Cat 3):**
   - **Body-Fitted Garment Zones (Shirt, Jacket, Trousers, Sleeves):** Transfer skinning weights from `HeroBody` to each garment vertex $g_i$ via **Normal-Aligned k-NN Surface Projection** (`k = 6` nearest vertices on `HeroBody` satisfying `dot(n_garment, n_body) > 0.25` and `sign(x)` match near sagittal plane `|x| < 0.04`), followed by **3-iteration cotangent Laplacian smoothing** on `HeroGarmentAndHair`'s own edge graph so inner/outer cloth layers flex identically at elbows/knees/shoulders without clipping!
   - **Overhanging Dynamic Zones (`Skirt_*`, `Cape_*`, `CoatTail_*`, `Hair_*`):** Vertices belonging to Cat 3 secondary-part masks blend smoothly by normalized geodesic distance $s \in [0, 1]$ from the collar/waist anchor (`s = 0`: `100%` transferred body weight on `Head`/`Chest`/`Root`) to the distal hem (`s = 1`: distributed along `Chain_01..Chain_03` bones via Gaussian segment weights) — directly driving `XPBDChainBank` in `three3dRigRuntime.ts`!

3. **Tier C — `HeroProps` (Handheld / Detached Props from Cat 1 -> Cat 3):**
   - Every vertex of prop `p` receives **strictly rigid `[1, 0, 0, 0]` skinning** bound to `Prop_{p}` (`joints_0 = [prop_bone_idx, 0, 0, 0]`, `weights_0 = [1.0, 0.0, 0.0, 0.0]`), matching `mat_skeleton_dqs.py:1523-1527`. Zero bending or stretching of rigid canes, hats, or props!

### 4.2 Mandatory Mathematical & glTF 2.0 Weight Invariants (All Submeshes)
- **Max 4 Influences:** `JOINTS_0` (`uint16`, `VEC4`), `WEIGHTS_0` (`float32`, `VEC4`).
- **Residual-Absorbed Normalization (`mat_skeleton_dqs.py:1515-1521`):**
  - `weights_0 >= 0.0` (no negative weights), all finite.
  - Row-sum error `max |sum(w) - 1.0| <= 1e-6` (exceeding `1e-4` spec floor and passing `rig3dContracts.ts:128` `tolerance = 1e-6` and `clean_stage4_uv_albedo_rig_glb.py:1572`!).
- **DQS Rest-Pose Residual Check (`deform_vertices_dqs`, `mat_skeleton_dqs.py:1625`):**
  - Evaluated with identity dual quaternions (`q0 = [0,0,0,1]`, `qd = [0,0,0,0]`) across EVERY submesh (`HeroBody`, `HeroGarmentAndHair`, `HeroProps`).
  - Gate `G5` (`modal_app.py:1591-1594`): `max ||V_dqs_rest - V_rest||_inf <= 1e-4` (`0.1 mm`) — fail closed with `STAGE4_RIG_FAILED` if violated!

---

## 5. WebGL2 DQS Bone Budget Analysis (`<= 64` Uniforms vs `<= 256` `uDualQuatTex`)

### 5.1 Exact Bone Count Budget Table

| Rig Configuration | Axial+Spine | Face (Cat 4) | Arms+Hands | Legs+Toes | Fingers (Gated) | Secondary (`XPBD`) | Props | **Total Bones** | **WebGL2 DQS Path** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A. Stylized / Mitten Hero (`artist_flat_locked` or `real_3d`, no 10-fingers)** | 6 | 3–8 | 8 | 10 | 0 | 3–12 | 0–4 | **30 – 48** | **Uniform Array (`<= 64`)** (`u_dualQuatRot[64]`) `[VERIFIED IN CODE/LOGS]` |
| **B. Full Articulated 10-Finger Hero (`cleftSeparationMm >= 3.0 mm`)** | 6 | 3–8 | 8 | 10 | **38** | 3–12 | 0–4 | **68 – 86** | **Texture Palette (`65..256`)** (`uDualQuatTex` `2 x B` `RGBA32F`) `[VERIFIED IN CODE/LOGS]` |
| **C. Extreme Multi-Prop / Multi-Chain Hero** | 6 | 8 | 8 | 10 | 38 | 24 | 8 | **102** | **Texture Palette (`<= 256`)** (`uDualQuatTex`, well below `256` cap) `[VERIFIED IN CODE/LOGS]` |

### 5.2 Shader & Runtime Compatibility Audit (`[VERIFIED IN CODE/LOGS]`)
We inspected ALL WebGL2 shader and runtime files in `src/engine/cel3d/`:
1. **`threeDqsSolver.ts:21-24, 121-156`:** Defines `MAX_DQS_BONES = 64` and `MAX_DQS_TEXTURE_BONES = 256`. `fetchDualQuat(int j, ...)` automatically branches on `if (uUseDqsTex > 0.5)` to `texelFetch(uDualQuatTex, ivec2(0, safeIdx), 0)` / `ivec2(1, safeIdx)`!
2. **`CelBodyMaterial.ts:164, 183, 221`:** Uses `DQS_GLSL_ES300_UNIFORMS` + `DQS_GLSL_ES300_TRANSFORM_FN` (`applyDqsSquashAndSkinWithSmoothNormalOutQ0`). **100% compatible with `> 64` bones (`uDualQuatTex`)!**
3. **`InvertedHullMaterial.ts:323, 336, 346`:** Uses `DQS_GLSL_ES300_UNIFORMS` + `DQS_GLSL_ES300_TRANSFORM_FN` (`applyDqsSquashAndSkinWithSmoothNormal`). **100% compatible with `> 64` bones (`uDualQuatTex`)!**
4. **`SobelEdgePass.ts:163, 168, 178` (`GBUFFER_VERTEX_ES300`):** Also uses `DQS_GLSL_ES300_UNIFORMS` + `DQS_GLSL_ES300_TRANSFORM_FN`. **100% compatible with `> 64` bones (`uDualQuatTex`)!**
5. **`three3dRigRuntime.ts:2156, 2361-2369, 3225-3282`:** Automatically sets `useDqsTex = skel.bones.length > 64`, allocates `2 x boneCount` `RGBA32F` `DataTexture` (`<= 4 KB` for 256 bones), and binds `uDualQuatTex` + `uUseDqsTex = 1.0` + `uDqsBoneCount` onto `celMaterial`, `hullMaterial`, and `sobelController.gbufferMaterial`.

### 5.3 Mandatory Single-Skeleton & WebGL2 Guardrails Discovered in `three3dRigRuntime.ts`
1. **Single Unified `skins[0]` Invariant (`[VERIFIED IN CODE/LOGS]`):** `three3dRigRuntime.ts:3243` updates `sobelController.gbufferMaterial` using ONLY `primarySkeleton` (`bundle.skeletons[0]`). If Cat 3/Cat 4 submeshes used separate GLTF `skins[]`, Sobel depth/normal G-buffer would only skin `skins[0]` and leave garment/prop edges misaligned! **Contract:** ALL primitives (`HeroBody`, `HeroGarmentAndHair`, `HeroProps`, `facial_eyes_mouth`) MUST reference the **single unified `skin: 0`** in the packed GLB!
2. **Hard `MAX_DQS_TEXTURE_BONES = 256` Cap:** Fail closed with `STAGE4_RIG_FAILED` if `boneCount > 256` (in practice max `~102` bones, `< 40%` of cap).
3. **Zero-GC Scratch Buffer Hygiene:** `three3dRigRuntime.ts:1048-1049` (`dqsRotScratch`, `dqsTransScratch`) are `64 * 4` floats; `packBoneMatricesToDualQuatArrays` (`threeDqsSolver.ts:584`) allocates a new `Float32Array(boneCount * 8)` per call when not reused. Optional minor runtime optimization: add a reusable `dqsTexelScratch = new Float32Array(256 * 8)` in `three3dRigRuntime.ts` to eliminate per-frame GC when `boneCount > 64`.

---

## 6. Hardware Placement, Speed Acceleration & Mode A Cost Proof

### 6.1 Why Stage 4A Must Run on GPU (L4), Not on the 2-CPU Orchestrator
Currently `run_stage4_uv_albedo_rig_glb` runs in-process on `clean_hero_parallel_orchestrator_cpu` (`_ORCHESTRATE_CPU_FN_KWARGS`: `gpu=None, cpu=2.0, memory=4096`, `modal_app.py:2646-2653`). Running an autoregressive Transformer (`Puppeteer` or `OPT-350M` + `Michelangelo`) on 2 CPUs would add `25–60s` (`[REQUIRES BENCHMARK]`) and risk exceeding `4096 MB` RAM with `4.4 GB+` checkpoints!

### 6.2 Container Topology & Parallel Pipeline Integration (`modal_app.py:3858-3981`)
- **Dedicated Warm L4 Function (`clean_stage4a_neural_rig_l4`):**
  - `gpu="L4"` (`24 GB VRAM`), `cpu=4.0`, `memory=16384` (**`4c/16G` true all-in rate = `$0.00029392/s`**, i.e., `$0.000206/s` GPU + `$0.00008792/s` CPU+RAM — **2.3× cheaper** than L40S `4c/32G` `$0.00067644/s`!), `scaledown_window=20`, `timeout=60`, `volumes={"/weights": _weights_volume}`, `secrets=[kagit-rig-secrets]`.
  - **Honest Billing Reconciliation (`modal_app.py:118, 1484-1529` `[VERIFIED IN CODE/LOGS]`):** `modal_app.py:118` currently hardcodes `L4_ALL_IN_USD_PER_SEC = 0.000268` (`2c/16G`, **-9.67% undercount** for `cpu=4.0, memory=16384` containers). Align `compute_rig_billing()` with `PROOF_SPEED_HARDWARE_COST.md` §1.1 to bill true `4c/16G` **`$0.00029392/s`** (or test `cpu=2.0` in BM-01 if `< 0.5s` delta).
  - **Work-Log #45 Guardrail (`R5`, `test_clean_core_v2.py:65-66`):** **DO NOT set `enable_memory_snapshot=True` or `@modal.enter(snap=True)`!** Keep weights loaded in `@modal.enter()` (`snap=False`, `keep_cached=True`) on the L4 container so warm invocations pay `0s` disk load and avoid Modal's 2–5 min L4 snapshot queue lockups.
- **Exact Pipeline Flow (Clean Core v2 Parallel Orchestrator):**
  1. `t = 0s`: `Stage 1 (L4)` || `Stage 2 (L40S)` spawn in parallel (`Stage 2` finishes ~`7.8s` warm `[VERIFIED IN CODE/LOGS]`).
  2. `t = 7.8s`: `Stage 3 (16c CPU)` spawns immediately (`~29.5s` `[VERIFIED IN CODE/LOGS]`, finishes ~`37.3s`, right alongside `Stage 1` ~`33.0s`).
  3. `t = 37.3s`: `Stage 4A (L4)` runs **Neural Skeleton + `8,192`-pt Skinning** (projected `~3.0–4.0s` warm `[REQUIRES BENCHMARK]`) -> returns `Cat2SkeletonManifest` + `(N_pc, B)` neural priors to Orchestrator / 16c CPU for **k-NN Projection + `splu` Biharmonic Refinement + Multi-Submesh Weight Transfer** (projected `~1.2s` `[REQUIRES BENCHMARK]`), overlapping or preceding Stage 4B UV/Albedo/Face/GLB packing (`~6.0s` baseline `[VERIFIED IN CODE/LOGS]`).

### 6.3 Concrete Acceleration Techniques (Quality Preserved 100%)
1. **`BF16` / `FP16` Mixed Precision + `torch.inference_mode()`:** Halves Transformer & Attention activation memory (projected `< 5.5–8.0 GB` peak VRAM on 24 GB L4 `[REQUIRES BENCHMARK]`) and delivers Tensor Core speedup on Ada Lovelace L4 (`SM 8.9`).
2. **`FlashAttention 2.7.3` (`+cu12torch2.5`):** Already installed in Modal `_image` (`modal_app.py:741`); accelerates self/cross-attention in both `Puppeteer` and `UniRig` (`OPT-350M` + `Michelangelo`) without changing mathematical outputs.
3. **`torch.compile(mode="reduce-overhead")` with Persistent `TORCHINDUCTOR_CACHE_DIR=/weights/inductor_cache`:** Already mounted in `modal_app.py:655`; eliminates Python kernel-launch overhead for autoregressive token decoding after first warm compile (`[REQUIRES BENCHMARK]`).
4. **`8,192`-Point Subsampling + `scipy.spatial.cKDTree` Normal-Aligned Projection:** Avoids $O(V^2)$ neural cross-attention over `20k–40k` multi-submesh vertices; runs neural skinning strictly on `8,192` points (projected `< 1.5s` `[REQUIRES BENCHMARK]`) and transfers to full quad topology + garments via vectorized `cKDTree` (projected `< 0.15s` `[REQUIRES BENCHMARK]`) + sparse `splu` (projected `~1.05s`, total `~1.2s` `[REQUIRES BENCHMARK]`).
5. **Pre-baked `Cat2` Weight Cache in `/weights/Puppeteer` (or `/weights/UniRig`):** Parallel pre-fetch into OS page cache on `@modal.enter(snap=False)` (`mesh_synth_3d.py:1310-1326` pattern).

### 6.4 Stage 4A Latency, VRAM & Mode A Cost Budget

| Metric | Current Baseline (`test_clean_core_v2.py:278-291`) | Cat 2 Added Delta (`L4 4c/16G` Neural + CPU Biharmonic) | Projected Total (`hero_3d`) | Status |
| :--- | :---: | :---: | :---: | :--- |
| **Warm Wall-Clock Time** | `~55.2s` `[VERIFIED IN CODE/LOGS]` | `+4.2s` (`~3.0s` L4 + `~1.2s` `cKDTree`/`splu`) | **`~59.4s`** (vs `320s` orch / `360s` reaper) | **`[REQUIRES BENCHMARK]`** |
| **Peak L4 VRAM** | `~8–12 GB` (Stage 1) | `~5.5–8.0 GB` (Stage 4A isolated L4) | **`<= 16.5 GB`** (`RIG_VRAM_SAFETY_LIMIT_GB`) | **`[REQUIRES BENCHMARK]`** |
| **Stage 4A GPU Cost (Warm `4c/16G` L4)** | `$0.000` (CPU MAT broken) | `(4.0s + 0.8s ov) = 4.8s * $0.00029392/s = $0.00141` (**`+0.072 TL`**) | **~$0.0267 / ~1.37 TL/job** (Cat 1–4 accelerated, vs `$0.075` reserve) | `[VERIFIED RATES]` / **`[REQUIRES BENCHMARK]`** |
| **Stage 4A GPU Cost (Cold `4c/16G` L4)** | — | `(10.0s + 4.0s ov) = 14.0s * $0.00029392/s = $0.00411` (**`+0.211 TL`**) | **~$0.0518 / ~2.65 TL/job** cold worst-case (fits `$0.075` / `3.84 TL` reserve) | `[VERIFIED RATES]` / **`[REQUIRES BENCHMARK]`** |

*(Exact Modal rates aligned with `PROOF_SPEED_HARDWARE_COST.md` §1.1 `[VERIFIED IN CODE/LOGS]`: `L4 4c/16G = $0.00029392/s` [`modal_app.py:118` `0.000268` is `2c/16G` — must reconcile], `L40S 4c/32G = $0.00067644/s` [`modal_app.py:121` `0.000615` is `2c/16G`], `CPU_16C = $0.00024512/s`, `USD_TO_TL = 51.20`, `RIG_RESERVE_USD_BY_TIER.hero_3d = 0.075`.)*

---

## 7. Fail-Closed Error Gates (`STAGE4_RIG_FAILED`) & Verification Suite

1. **Strict Gate Conditions (Zero Silent Fallbacks):**
   - `assert_license_quarantine(require_no_bpy=True)` passes (`0` `bpy`/`pymeshlab`/`nvdiffrast`/`smplx` in Python runtime).
   - Neural model loaded & executed with `KAGIT_ALLOW_CPU_FALLBACK=0` -> any OOM, timeout (`> 45s`), or empty/NaN skeleton raises `STAGE4_RIG_FAILED`.
   - `boneCount >= 18` and `boneCount <= 256`; if `boneCount > 64`, `modelMeta.skinning.useDqsTex = True` is flagged.
   - `allJointsInsideMesh == True`, `eyesOnFaceNotHat == True`, `tongueInsideBuccalPocket == True` (when `hasBuccalPocket`).
   - `has10Fingers == True` ONLY when Cat 3 `cleftSeparationMm >= 3.0` and `cleft3dProngsL >= 4` and `cleft3dProngsR >= 4`; `artificialPegCount == 0`.
   - Across ALL submeshes (`HeroBody`, `HeroGarmentAndHair`, `HeroProps`): `weights_0 >= 0`, `max |sum(weights_0) - 1.0| <= 1e-6`, `dqsRestResidual <= 1e-4` (`G4` & `G5`).
2. **Automated Verification Gates:**
   - Unit + Integration: `tests/test_clean_core_v2.py` (restored `:1196` & multi-submesh skinning tests), `tests/test_cat2_neural_rig.py` (semantic canonicalizer, 10-finger cleft gate, garment transfer normal-alignment, rigid prop pinning, DQS `>64` palette `RGBA32F` parity, license quarantine).
   - Frontend: `npm run typecheck`, `npx vitest run --maxWorkers=2` (`threeDqsSolver`, `cel_and_hull_v3`, `rig3dContracts`).
   - Live Modal Phase 0 Benchmark: Measure cold/warm L4 latency, VRAM, CD-J2J / deformation quality on Baron (`hero_3d`) + secondary character before production enablement.

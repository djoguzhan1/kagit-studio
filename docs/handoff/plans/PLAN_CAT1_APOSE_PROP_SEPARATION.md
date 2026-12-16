# Category 1 Plan: Kanonik A-Pozu + Aksesuar Ayrıştırma (Stage 1 Başı)

**Document ID:** `PLAN_CAT1_APOSE_PROP_SEPARATION.md`  
**Owner Scope:** Stage 1 (`server/kagit_ai_pipeline/pipeline/clean_stage1_multiview_sam2.py`, `turnaround_generator.py`, `sam2_separator.py`, `style_dna.py`, `archetype_router.py`, and Stage 1 / Stage 1->Stage 2 DAG orchestration in `modal_app.py`)  
**Strictly Excluded (Other Category Plans):**
- 3D `HeroProps` geometry synthesis, garment/torso 3D splitting, hidden 3D anatomy completion, Blender quad remeshing (`PLAN_CAT3_MULTIPART_GARMENT.md`).
- 3D neural skeleton & DQS weights (`PLAN_CAT2_NEURAL_SKELETON_WEIGHTS.md`).
- 3D eyeballs/eyelids/mouth cavity sculpt & FACS/PSD morphs (`PLAN_CAT4_REAL_3D_FACE.md`).
- Full cross-category hardware/cost proof (`PROOF_SPEED_HARDWARE_COST.md`).

**Evidence Tagging Discipline (Zero Guesswork):**
- `[VERIFIED IN CODE/LOGS]` — directly observed in `C:\Users\salat\Downloads\kagit-studio` source files or `WORK_LOG_ENTRIES.md` / `SPEC.md`.
- `[VERIFIED VIA EXTERNAL SOURCE]` — verified via live Hugging Face / GitHub / documentation lookup.
- `[REQUIRES BENCHMARK]` — requires empirical timing/VRAM/accuracy measurement on live Modal L4 (`inktrope-gpu-render`) or curated 2D test suite before production cutover.

---

## 1. Baseline Integrity Verification & Work-Log (#32–#51) Guardrails

### 1.1 Verified Current State of Stage 1 & Upstream Intake
1. **Active Production Pipeline & Routing `[VERIFIED IN CODE/LOGS]`:**
   - Clean Core v2 activates in `submit_rig_async_http` (`modal_app.py:3413-3427`) and `submit_rig_http` (`modal_app.py:3502-3516`) ONLY when `MODAL_IS_REMOTE == "1"`, `KAGIT_CLEAN_CORE_V2 != "0"`, `tier == "hero_3d"`, and `route in ("route_b_cartoon", "route_b_hollow", "route_b_prop")`.
   - `archetype_router.py:87-109, 1183` (`classify_drawing_archetype`) executes deterministically on CPU (`cv2.setNumThreads(1)`, `seed=0`, `< 50 ms`) BEFORE GPU dispatch (`modal_app.py:3391`).
   - Current Stage 1 (`clean_stage1_multiview_sam2.py:30-31, 215-547`) enforces `TARGET_VIEW_SIZE = 768`, `MAX_VERTICAL_ALIGN_ERROR_PX = 1.5`, removes `geo_ddpm28` (`"geo_ddpm28_removed": True`), runs 12-step LCM-LoRA MV-Adapter (`[0, 45, 90, 180, 270, 315]` where `0°` = `original_2d_locked`), and runs `sam2.1_hiera_small` on CUDA (`bfloat16`).
2. **Baseline Gaps & Regressions Found During Inspection `[VERIFIED IN CODE/LOGS]`:**
   - **No A-Pose Check or Normalization in Clean Core v2 Stage 1:** `clean_stage1_multiview_sam2.py:239-307` passes the raw standardized drawing directly to `0°` and MV-Adapter. Crossed arms, hands in pockets, or arms pressed against the torso go straight into TRELLIS.2-4B fused as a single slab.
   - **No Pre-Stage-2 Prop Separation in Clean Core v2:** `clean_stage1_multiview_sam2.py:464-471` only prompts `head_top_hat`, `face_head`, `torso`, `right_limb_hand`, `left_limb_hand`, `lower_legs`. Handheld props (cane, staff, sword, shield, bag) are NOT extracted into `prop_segments[]` and NOT inpainted behind the prop before Stage 2! Meanwhile, legacy `sam2_separator.py:1126-1291, 2158-2297` implements `subtract_prop_protecting_fingers` + `inpaint_behind_prop` (`LaMa ONNX`), which Clean Core v2 never invokes.
   - **Parallel Stage 1 || Stage 2 Raw-Image Race (`modal_app.py:3886-3890`):** `clean_hero_parallel_orchestrator_cpu` currently spawns `clean_stage1_multiview_sam2_l4(input_png_bytes)` and `clean_stage2_trellis2_l40s(input_png_bytes)` simultaneously with raw `input_png_bytes`. If Cat 1 modifies the front image (prop removal or A-pose unfolding), feeding raw `input_png_bytes` to Stage 2 would cause a silhouette mismatch between Stage 2 geometry and Stage 1 views! (Solved in **Section 6** via Case A / Case B Modal RPC topology).
   - **Hata #43 `holds_prop` Early Mitten Veto (`sam2_separator.py:1352-1434, 2281-2285, 2833-2853`):** In `sam2_separator.py:2281-2282`, subtracting a prop (`hand_l &= ~c_mask`, `hand_r &= ~c_mask`) reduces hand pixel area and clips finger gaps without reconstructing the occluded palm/finger pixels; `classify_hand_style` (`:1363`) then immediately forces `area < 400 -> "mitten_stylized"`, and `segment_character_limbs` (`:2839`) skips digit separation (`digitsPerHand = 0`).
   - **Hardcoded Mouth Center & Coordinate Frame Mismatch (`modal_app.py:3863`, `clean_stage3_blender_quad.py:647-648`):** `clean_hero_parallel_orchestrator_cpu` hardcodes `mouth_center_norm_xy = (0.50, 0.22)` and `process_clean_hero_route_b_cpu` (`:4225`) does not forward `route` or `guidedHints` (`partPins`) into the orchestrator. Crucially, `clean_stage3_blender_quad.py:647-648` interprets `mouth_center_norm_xy` relative to the **tight foreground bbox (`ref_fg_bbox`)**, NOT the `768x768` canvas!
   - **Known Out-of-Scope Baseline Defects (Verified Broken in `SPEC.md §1.3`):** `clean_stage4_uv_albedo_rig_glb.py:1196, 1805` has broken #51 revert stubs (`NameError`), and `modal_app.py:4110, 4130` hardcodes 0 blendshapes. Cat 1 MUST NOT modify Stage 4 files (owned by Cat 2/Cat 4), and Cat 1 Stage 1 unit tests MUST run cleanly independent of Stage 4.

### 1.2 Work-Log (#32–#51) Non-Regression Mandates for Category 1
| Work-Log ID | Historical Defect | Mandatory Cat 1 Guardrail |
| :--- | :--- | :--- |
| **#37 (G1–G9)** `[VERIFIED IN CODE/LOGS]` | Idle GPU burn, reverse `KAGIT_ALLOW_CPU_FALLBACK` flag, missing CUDA cache flush, banned commercial modules (`briarmbg`, `era3d`, `unique3d`, `smplx`, `nvdiffrast`, etc.). | `KAGIT_ALLOW_CPU_FALLBACK=0` on Modal GPU; `assert_license_quarantine(require_no_bpy=True)` at container start; `finally: _flush_cuda_cache()`; commercial-clean license audit on all Cat 1 weights (Apache-2.0 / MIT / OpenRAIL++-M only). |
| **#40 & #41** `[VERIFIED IN CODE/LOGS]` | Silent fallback to TripoSG/CPU; `use_gpu=False` caused 49s serial MV-Adapter bottleneck; hidden lowering of `TARGET_VIEW_SIZE` or `MAX_VERTICAL_ALIGN_ERROR_PX`. | Keep `TARGET_VIEW_SIZE = 768`, `MAX_VERTICAL_ALIGN_ERROR_PX = 1.5`, single batched 6-view `run_pipeline(num_views=6)` on L4. Zero silent fallback on alignment/preservation gate failure (`STAGE1_*_FAILED`). |
| **#42** `[VERIFIED IN CODE/LOGS]` | Cramming unbenchmarked heavy multi-view diffusion into a 150s L4 budget. | Stage 1A (`60s` timeout) + Stage 1B (`110s` timeout) VRAM (`<= 16.5 GB` peak on 24 GB L4) and step count explicitly budgeted; unmeasured sub-stage timings tagged `[REQUIRES BENCHMARK]`. |
| **#43** `[VERIFIED IN CODE/LOGS]` | `holds_prop` early hand-mitten veto (`sam2_separator.py:1363, 1426, 2281`); non-square drawing squashed; dead multi-view wiring; L4 `4c/16G` billing undercount. | Fix `holds_prop` hand-grip mask reconstruction before `classify_hand_style`; preserve aspect ratio via `standardize_2d_input` (`fill_ratio=0.88`); reconcile L4 `4c/16G` rate to `$0.00029392/s`. |
| **#45** `[VERIFIED IN CODE/LOGS]` | `enable_memory_snapshot=True` caused 2–5 min L4 queue lockups (`test_clean_core_v2.py:65-66`). | **NEVER** set `enable_memory_snapshot=True` on `_CLEAN_STAGE1_L4_FN_KWARGS` (or any new Stage 1A/1B L4 function); rely on `keep_cached=True` module-level caches. |
| **#50 & #51** `[VERIFIED IN CODE/LOGS]` | AI-slop / synthetic OpenCV stickers / Liquify destroying artist's original drawing; static `0°` frame regressed vs Kayıt #46. | **Anti-AI-Redraw Law:** Unoccluded A-pose inputs bypass generative re-posing (`0° == original_2d_locked` bit-exact). Re-posed inputs lock original head/face/untouched pixels via deterministic alpha-compositing and pass strict mathematical preservation gates. |

---

## 2. Route / Archetype Isolation Gate (Stage 0 -> Stage 1A)

Cat 1 A-pose normalization and Stage 1 prop separation MUST strictly gate on both `tier` and `route`:

| `tier` | `route` (from `archetype_router.py`) | Cat 1 A-Pose Normalization | Cat 1 2D Prop Separation | Rationale `[VERIFIED IN CODE/LOGS]` |
| :--- | :--- | :--- | :--- | :--- |
| `hero_3d` | `route_b_cartoon`, `route_b_hollow`, `route_b_prop` | **ENABLED** (Tier 0/1/2 gate) | **ENABLED** | Bipedal humanoid hero characters entering Clean Core v2 (`modal_app.py:3416-3417`). |
| `hero_3d` | `route_c_creature` | **BYPASSED** (`apose_action="bypassed_creature"`) | **BYPASSED** (handled by Route C UniRig path) | Quadrupeds, dragons, non-bipeds must NEVER be forced into humanoid A-pose. |
| `any` | `route_a_stick_line` | **BYPASSED** (`apose_action="bypassed_stick"`) | **BYPASSED** | CPU-only SDF route (`process_route_a_cpu`, `modal_app.py:2870`); zero GPU wake. |
| `fast_draft` | `any` | **BYPASSED** (`apose_action="bypassed_draft"`) | **BYPASSED** | 12-step TripoSG draft path (`modal_app.py:1796`, 60s SLA). |

**Implementation Fix (`modal_app.py:4224-4225`):** Pass `route=eff_route`, `route_meta=route_meta`, and `guided_hints=payload.get("guidedHints")` from `process_clean_hero_route_b_cpu` into `clean_hero_parallel_orchestrator_cpu`, and assert `route in {"route_b_cartoon", "route_b_hollow", "route_b_prop"}` inside Stage 1A (fail-closed `RigContractError` if misrouted).

---

## 3. 2D Prop & Accessory Separation + Behind-Prop Inpainting

### 3.1 Commercial-Safe Detection & Segmentation Stack
All models below pass `BANNED_COMMERCIAL_MODULES` (`modal_app.py:313-330`) and carry permissive commercial licenses:

1. **DWPose Wholebody ONNX (`rtmlib` + `yolox_l.onnx` + `dw-ll_ucoco_384.onnx`) `[VERIFIED VIA EXTERNAL SOURCE]`:**
   - **License:** Apache 2.0 (`IDEA-Research/DWPose`, `TauJ/rtmlib`, `Megvii/YOLOX`).
   - **Footprint:** ~344–440 MB disk; **~1.0–2.0 GB VRAM** on `onnxruntime-gpu` (`CUDAExecutionProvider`); **80–350 ms** per frame.
   - **Role:** Extracts 133 COCO-WholeBody keypoints (body, feet, hands/fingers, 68 facial landmarks including mouth & eyes) on `original_2d_locked_rgba`. Gives exact `wrist_L/R`, `elbow_L/R`, `shoulder_L/R`, `hip_L/R`, and **`mouth_center_fg_bbox_xy`** (normalized within `ref_fg_bbox`, matching `clean_stage3_blender_quad.py:647-648` directly and eliminating ~6% / ~10 cm vertical buccal drift!) alongside `mouth_center_canvas_xy`.
   - *Cartoon/Stylized Robustness Guard:* If DWPose keypoint confidence `< 0.35` on stylized/non-anatomical cartoons (e.g., exaggerated chibis or hollow coloring-book characters), fuse with `sam2_separator.py` topological skeleton + `clean_stage1_multiview_sam2.py` anatomical band prompts rather than trusting low-confidence keypoints alone.
2. **Florence-2-base (`microsoft/Florence-2-base`, 230M params) `[VERIFIED VIA EXTERNAL SOURCE]`:**
   - **License:** **MIT License** (commercial-clean, zero `GroundingDINO` Swin-B dependency overhead).
   - **Footprint:** **~0.85–1.5 GB VRAM** (`float16`), **~200–450 ms** on L4 (`<CAPTION_TO_PHRASE_GROUNDING>` / `<OPEN_VOCABULARY_DETECTION>`).
   - **Role:** Detects handheld and detachable props via targeted vocabulary prompt:
     `"cane, walking stick, staff, sword, spear, axe, wand, shield, umbrella, backpack, handbag, satchel, lantern, guitar, detachable hat, crown, cape"`.
   - **Why Florence-2-base over GroundingDINO:** GroundingDINO Swin-T/B requires 6–12 GB VRAM `[VERIFIED VIA EXTERNAL SOURCE]` and custom C++ `MultiScaleDeformableAttention` CUDA ops that complicate CUDA 12.4 builds; Florence-2-base runs in pure PyTorch `transformers>=4.46.0` (already installed at `modal_app.py:703`) in ~1.0 GB VRAM.
3. **SAM-2.1-hiera-small (`facebook/sam2.1-hiera-small`) `[VERIFIED IN CODE/LOGS & EXTERNAL SOURCE]`:**
   - **License:** Apache 2.0 (already installed & cached in `clean_stage1_multiview_sam2.py:475-482`).
   - **Footprint:** **~0.5–1.0 GB VRAM** (`bfloat16`), ~30–100 ms image encode + ~15 ms/prompt.
   - **Role:** Refines each Florence-2 prop candidate box + `sam2_separator.py` automatic `S_prop` unpaired-chain candidates + user `partPins` (`held_prop_*`) into pixel-accurate binary masks, explicitly passing DWPose/SAM2 `hand_L`, `hand_R`, `face_head`, and `torso` points as **negative prompts (`label=0`)** so the prop mask never swallows fingers or coat sleeves.
   - **Seam Snapping & Garment Veto:** Apply `check_garment_continuity_veto` (`sam2_separator.py:1010+`) and `refine_part_seams_geodesic_voronoi` (`sam2_separator.py:2508`) so coat tails, sleeves, or torso folds matching torso Lab color/ink-border continuity are NEVER falsely extracted as props.
   - **Headgear Policy:** Detachable hats/helmets/crowns are ONLY separated into `prop_segments[]` if `has_head_accessory` AND either (a) non-occluding crown/hat cleanly separable above browline without missing skull top, or (b) `guidedHints` marks `hat_or_horns` detachable; otherwise horns/hair/hat fused to skull remain on the head with `attach_bone_hint = "Head"` so we do not scalp stylized characters into half-heads.

### 3.2 Behind-Prop Occluded-Body Inpainting (`LaMa ONNX` on `onnxruntime-gpu`)
When `len(prop_segments) > 0`:
1. Compute `subtract_prop_protecting_fingers(fg_mask, prop_mask, combined_hands)` (`sam2_separator.py:1126`, clamping dilation inside `M_hand` to `r_dil = 1 px` and `2..5 px` outside).
2. Run `inpaint_behind_prop(rgba, inpaint_zone)` using **`Carve/LaMa-ONNX` (`lama_fp32.onnx`, Apache 2.0, 208 MB)** `[VERIFIED VIA EXTERNAL SOURCE]` executed via **`onnxruntime-gpu`** (`CUDAExecutionProvider`, replacing CPU `onnxruntime>=1.19.0` at `modal_app.py:717` so `DWPose` and `LaMa-ONNX` share one conflict-free GPU runtime!):
   - **Dual-Mask Strategy:**
     - **Foreground Body Alpha Reconstruction:** If a vertical/diagonal prop (e.g. a cane crossing a coat leg or shirt) leaves an interior notch inside the silhouette, bridge the silhouette boundary across `inpaint_zone` where neighboring foreground spans both sides (`cross_width <= 36 px`), keeping exterior air pixels transparent (`alpha = 0`).
     - **RGB Texture Inpaint:** Run `lama_fp32.onnx` (`CUDAExecutionProvider` ~0.4 GB VRAM `[REQUIRES BENCHMARK]`, or `CPUExecutionProvider` fallback only in local unit tests) on `inpaint_zone & reconstructed_body_mask`, then **StyleDNA Color-Snap**: clamp inpainted interior RGB to the nearest local neighboring CIE L\*a\*b\* region cluster (from `style_dna.py`) and restore crisp ink border continuity across `is_ink_border` endpoints via `close_directional_contours` (`sam2_separator.py:766`) so LaMa never leaves blurry watercolor smudges on flat cel-shaded suits.
3. **Prop-Only Canvas Stability:** When props are removed without Tier 1/2 limb rotation, lock the original `ref_fg_bbox` scale/origin (if props extended outside the character body, record the exact shift `(sx, sy, tx, ty)` in `head_face_alignment_transform` with `is_identity = (scale == 1.0 and tx == 0.0 and ty == 0.0)`).

### 3.3 Fixing Hata #43 (`holds_prop` Early Hand-Mitten Veto)
In `sam2_separator.py`:
- **Defect Location `[VERIFIED IN CODE/LOGS]`:**
  1. `sam2_separator.py:2281-2282` unconditionally executes `hand_l &= ~c_mask` / `hand_r &= ~c_mask` when a prop overlaps the hand.
  2. `sam2_separator.py:1358` docstring states `not holds_prop and ...`, and `:1363` immediately returns `"mitten_stylized"` if `area < 400`, before checking whether prop subtraction amputated the hand below `400 px`.
  3. `sam2_separator.py:2833-2853` skips `separate_hand_clefts_with_retry` whenever `h_style == "mitten_stylized"`.
- **Exact Cat 1 Repair:**
  1. Before classifying hand style, compute `reconstructed_hand_mask = hand_mask | (inpaint_zone & morphological_dilate(hand_mask, 4) & grip_closure_mask)` using the behind-prop inpainted hand region (`hand_l` / `hand_r`).
  2. Remove the `not holds_prop` veto from `classify_hand_style` (`:1358`) and evaluate `classify_hand_style` on `reconstructed_hand_mask` (with `area_threshold_px = 280` when `holds_prop=True` AND `n_tips >= 3` or clear finger ridges exist inside the grip).
  3. Emit `hand_grip_reconstructed: bool` and `grip_xy_norm: [gx, gy]` on the corresponding `prop_segments[]` entry so Cat 3 synthesizes clean 5-finger hands (`cleftSeparationMm >= 3.0`) and separate 3D `HeroProps` without welded cane-to-shoe T-artifacts (`WORK_LOG_ENTRIES.md` #51).

### 3.4 Canonical `prop_segments[]` Metadata & Separate Binary `prop_assets` Contract
To keep `stage1_summary` lightweight JSON (zero raw PNG bytes inside JSON metadata!), split metadata from binary PNG payloads with consistent `_rgba_png` / `_mask_png` naming:

```python
# 1) Lightweight JSON metadata inside `stage1_summary["prop_segments"]`
PropSegmentMeta = {
    "id": "held_prop_0",                # unique ID matching held_prop_k / Cat 3 HeroProps
    "label": "cane",                    # Florence-2 semantic label or "held_prop"
    "category": "handheld_staff",       # handheld_staff | handheld_blade | shield | bag | headgear
    "attach_bone_hint": "Hand_R",       # Hand_L | Hand_R | Spine_02 | Head (consumed by Cat 2)
    "bbox_norm": [x0, y0, x1, y1],      # normalized [0..1] in 768x768 canonical canvas
    "depth_order": 1.0,                 # ANATOMICAL_LAYER_PRIORITY (front=1.0, back=0.05)
    "grip_xy_norm": [gx, gy],           # contact centroid with attach_bone_hint
    "hand_grip_reconstructed": True,    # Hata #43 telemetry
    "confidence": 0.94,                 # combined Florence-2 / S_prop / SAM-2 score
    "source": "florence2_sam2_sprop",   # or "guided_pin"
    "asset_ref": "prop_assets:held_prop_0",  # points to Modal return dict / R2 key (never inline bytes in JSON)
}

# 2) Separate binary payload dict in Stage 1A return dict (or R2 object keys when > inline threshold)
prop_assets["held_prop_0"] = {
    "mask_png": bytes,                  # 768x768 single-channel PNG (aligned to canonical_apose canvas)
    "rgba_png": bytes,                  # 768x768 RGBA PNG (exact untouched artist prop pixels!)
}
```
> **Note:** `prop_assets[id]["rgba_png"]` preserves **100% untouched original artist pixels** of the prop; Stage 1 never runs diffusion on the prop itself.

---

## 4. Zero AI-Slop Canonical A-Pose Normalization Architecture

### 4.1 Hard Anti-AI-Redraw Principle
> *"Gerçek çizimin bozulmaması bizim için aşırı derecede önemli. Yapay zeka yapımı çizimler karşıtıyız."* (`ORIGINAL_REQUEST.md`)

To guarantee zero generic AI redrawing, Stage 1A uses a **strict 3-tier escalation ladder** where generative diffusion is **physically unreachable** unless geometric clearance fails AND deterministic piecewise limb rotation cannot unfold the occlusion:

```
[prop-free 768x768 RGBA]
   │
   ├─► DWPose + SAM-2.1 Pose & Clearance Analyzer
   │
   ├─(TIER 0: clearance >= 6.0 px & occlusion_iou <= 0.03 & abduction in [22°, 65°] & no crossed arms)
   │     └─► LOCK ORIGINAL: canonical_apose_front_rgba = prop_free_original_rgba (0 ms diffusion, 0 DINOv3 needed, 100% pixel-exact!)
   │
   ├─(TIER 1: arms close/down, clearance < 6.0 px, BUT torso_occlusion_iou <= 0.08 & clean arm masks)
   │     └─► DETERMINISTIC TPS / ARAP LIMB ROTATION:
   │           Pivot left/right arm masks around shoulder_xy to 38° abduction
   │           + LaMa ONNX underarm 1-pass fill + StyleDNA ink/palette snap
   │           + Compute true non-identity `head_face_alignment_transform` (is_identity=False when re-framed!)
   │           + 100% untouched head/face/torso/legs pixels! (0 diffusion!)
   │
   └─(TIER 2: crossed arms, hands in pockets, torso_occlusion_iou > 0.08)
         └─► MASK-LOCKED HYBRID DIFFUSION + PIXEL-ANCHORED COMPOSITING:
               1. Target DWPose A-pose skeleton built from character's OWN bone lengths (L_upper, L_forearm)
               2. ControlNet-Union-SDXL-1.0 (OpenPose + Lineart/Canny of untouched borders)
                  + IP-Adapter SDXL (conditioned on StyleDNA + original torso/sleeve crops)
                  + SDXL-Base-1.0 + LCM-LoRA-SDXL (12 steps, MASKED INPAINT on repose_zone ONLY!)
               3. Deterministic Pixel-Anchored Compositing:
                  Hard-paste untouched original head + face + hat + neck + lower body + shoes
                  onto output with 3 px feathered boundary + StyleDNA Lab color quantization!
               4. Fail-Closed Artist Preservation Gate (SSIM/LPIPS/ContourIoU/PaletteEMD/DINOv3).
```

### 4.2 Exact Pose Clearance & Occlusion Decision Rules
Measured on the prop-free `768x768` foreground mask (`canonical_h_px ~ 0.88 * 768 ~ 676 px`, `1 px ~ 2.51 mm` at `1700 mm` canonical height):
1. **`arm_torso_clearance_px`:** Minimum Euclidean distance between `arm_L` (below shoulder cuff `y > y_shoulder + 0.08*H`) and `torso_core`, and `arm_R` and `torso_core`. Threshold: **`>= 6.0 px`** (`~15.1 mm` world space > `VOXEL_SIZE_HERO_M = 4.0 mm` * 3.7x, guaranteeing TRELLIS.2 & Blender voxelization never fuse arm-to-torso).
2. **`arm_abduction_deg`:** Angle between vector `(shoulder -> wrist)` (or `(shoulder -> elbow)`) and downward vertical `(0, +1)` for both left and right arms. Target A-pose range: **`[25°, 55°]`** (canonical target `38°`).
3. **`torso_occlusion_iou`:** `area((arm_L | arm_R) & torso_core_bbox_mask) / max(1, area(arm_L | arm_R))`.
   - `<= 0.03` and `clearance >= 6.0` and `abduction in [22°, 65°]` and `not hands_in_pockets` -> **Tier 0 (`locked_original`)**.
   - `<= 0.08` and `not arms_crossed_midline` -> **Tier 1 (Piecewise Rigid + MLS/TPS Limb Rotation)**.
   - `> 0.08` or `arms_crossed_midline` or `hands_in_pockets` -> **Tier 2 (Mask-Locked ControlNet-Union + IP-Adapter + Original-Pixel Compositing)**.
   - *Hands-in-pockets detector:* `wrist_conf < 0.30` OR (`wrist_xy` inside `hip/pocket` box `torso_core` AND distal hand mask absent outside torso).

### 4.3 Tier 2 Anti-AI-Slop Engineering Details (Verified Commercial Stack)
- **Base & Adapters (All Commercial-Safe):**
  - `stabilityai/stable-diffusion-xl-base-1.0` (**OpenRAIL++-M**, already in `/weights/sdxl-base-1.0` at `clean_stage1_multiview_sam2.py:250`)
  - `latent-consistency/lcm-lora-sdxl` (**OpenRAIL++-M**, already in `/weights/lcm-lora-sdxl` at `:266`)
  - `xinsir/controlnet-union-sdxl-1.0` (**Apache 2.0** `[VERIFIED VIA EXTERNAL SOURCE]`, ~2.8 GB VRAM FP16) — single unified ControlNet supporting both OpenPose (`DWPose` target A-pose) AND Canny/Lineart boundary locking!
  - `h94/IP-Adapter` (`sdxl_models/ip-adapter_sdxl.bin`, **Apache 2.0** `[VERIFIED VIA EXTERNAL SOURCE]`, ~0.5–1.5 GB VRAM) — conditions cross-attention directly on the original artist drawing & StyleDNA sleeve/coat texture.
- **Strict Mask-Locked Inpainting & Pixel Anchoring:**
  - `repose_mask = dilate(orig_arm_masks | target_apose_arm_corridors | occluded_torso_band, 12 px) & (~head_face_hat_lock_mask) & (~lower_legs_boots_lock_mask)`.
  - Inside `M_untouched = fg_mask & (~repose_mask)` (which ALWAYS covers 100% of head, eyes, nose, mouth, hat, hair, lower torso, legs, boots), **original `original_2d_locked_rgba` pixels are hard-composited** over the diffusion output with a 3 px distance-feathered seam!
  - Inside `repose_mask`, apply **StyleDNA Palette & Stroke Post-Lock**:
    - Extract foreground ink stroke mask (`compute_ink_border_mask`, `sam2_separator.py:600`), snap stroke color to `style_dna["inkColor"]` and thickness to `style_dna["styleDnaV2"]["nativeLineWeightPx"]`.
    - Quantize non-ink fill pixels toward `style_dna["styleDnaV2"]["centroids"]` (`0.75 * nearest_medoid + 0.25 * diff_rgb` when `isAchromatic` or flat cel, preventing AI airbrush gradients!).

### 4.4 Mathematical Artist-Preservation Gates, Tier 1 Affine Transform & DINOv3 Placement
Every `canonical_apose_front_rgba` MUST pass ALL 6 fail-closed gates before Stage 1B/Stage 2 dispatch:

| Gate Metric | Tier 0 (`locked_original`) | Tier 1 (TPS Rotation) | Tier 2 (Mask-Locked Diffusion) | Failure Action |
| :--- | :--- | :--- | :--- | :--- |
| **`untouched_head_ssim`** (affine-aligned original head+face crop vs canonical crop) | `1.000` (analytic) | `>= 0.995` | `>= 0.985` | Fail-closed `STAGE1_ARTIST_PRESERVATION_FAILED` |
| **`untouched_head_lpips`** (VGG/AlexNet LPIPS on aligned head+face crop) | `0.000` (analytic) | `<= 0.010` | `<= 0.025` | Fail-closed `STAGE1_ARTIST_PRESERVATION_FAILED` |
| **`untouched_contour_iou`** (black-hat/Sobel ink edge IoU on `M_untouched`, +-2 px tolerance) | `1.000` (analytic) | `>= 0.960` | `>= 0.940` | Retry Tier 2 once (`seed+1`, higher ControlNet scale `0.95`), else fail-closed |
| **`palette_emd_lab`** (CIE L\*a\*b\* Earth Mover's Distance vs `original_2d_locked` fills) | `0.00` (analytic) | `<= 2.50` | `<= 6.00` | Apply hard StyleDNA medoid re-snap; if still `> 6.0`, fail-closed |
| **`dinov3_cosine_sim`** (DINOv3 ViT-L/16 `[CLS]` cosine sim `[VERIFIED VIA EXTERNAL SOURCE]`) | `1.000` (analytic — **DINOv3 NOT loaded in Stage 1A!**) | `>= 0.920` (Tier 1/2 only) | `>= 0.850` (Tier 1/2 only) | Fail-closed `STAGE1_ARTIST_PRESERVATION_FAILED` |
| **`apose_clearance_px`** (`min_dist(arm, torso)`) | `>= 6.0` | `>= 6.0` | `>= 6.0` | Escalate Tier 1 -> Tier 2; if Tier 2 `< 6.0`, fail-closed |

- **Critical Fix — Tier 1 `head_face_alignment_transform.is_identity`:**
  When Tier 1 abducts arms horizontally, character bbox width `cw` widens; if `standardize_2d_input` (`clean_stage1_multiview_sam2.py:66-79`) re-fits `max(cw, ch)` into `768x768`, the head **scales and translates**! Therefore:
  1. Stage 1A computes the **exact non-identity 2D affine matrix** `M_orig_to_apose` (`scale_x`, `scale_y`, `rotation_deg`, `tx`, `ty`) mapping `original_2d_locked_rgba` head landmarks/bbox onto `canonical_apose_front_rgba` head landmarks/bbox (and applies this inverse warp when evaluating `untouched_head_ssim` / `untouched_head_lpips`).
  2. `is_identity` MUST be `False` whenever `abs(scale - 1.0) > 1e-4` or `hypot(tx, ty) > 0.25 px` or `abs(rotation_deg) > 0.05` (it is `True` ONLY when `canonical_apose_front_rgba` preserves the exact pixel coordinates of `original_2d_locked_rgba`, e.g., Tier 0 without re-framing).
- **Critical Fix — DINOv3 Placement:**
  - **Tier 0:** Bit-exact `original_2d_locked == canonical_apose` (when `0` props) -> all similarity metrics are `1.000` / `0.000` by construction; **NEVER load DINOv3 on Stage 1A for Tier 0**.
  - **Tier 1 / Tier 2 (or prop-inpainted body):** Run DINOv3 ViT-L/16 similarity verification ONLY when the front image was modified (inside Stage 1A when Tier 1/2 runs, or on Stage 2 L40S where `/weights/dinov3-vitl16-pretrain-lvd1689m` is already loaded and cached at `clean_stage2_trellis2_geometry.py:275`, saving ~0.7–1.2 GB VRAM on L4!). Preserves `DINOV3_ATTRIBUTION = "Built with DINOv3"` (`clean_stage4_uv_albedo_rig_glb.py:44`).
- **Contract Output `head_face_alignment_transform` (Consumed by Cat 4 `artist_flat_locked` & Stage 3):**
  ```python
  {
      "affine_2x3": [[s*cos_t, -s*sin_t, tx], [s*sin_t, s*cos_t, ty]],  # maps orig 768x768 head -> canonical A-pose 768x768 head
      "scale": float,
      "rotation_deg": float,
      "translation_px": [tx, ty],
      "orig_face_bbox_norm": [x0, y0, x1, y1],     # 768x768 canvas norm
      "apose_face_bbox_norm": [x0, y0, x1, y1],    # 768x768 canvas norm
      "mouth_center_fg_bbox_xy": [mx_fg, my_fg],   # ref_fg_bbox normalized (consumed by Stage 3 :647-648 & Stage 4 :398-399!)
      "mouth_center_canvas_xy": [mx_c, my_c],      # 768x768 canvas normalized
      "eye_l_canvas_xy": [elx, ely],
      "eye_r_canvas_xy": [erx, ery],
      "is_identity": bool,                         # True ONLY when scale==1 & trans==0 & rot==0
  }
  ```

---

## 5. Preserved Stage 1 Downstream Contract (Zero Breakage for Stage 2/3/4)

All existing fields read by `clean_stage4_uv_albedo_rig_glb.py` (`:1768-1803`), `clean_stage3_blender_quad.py` (`:647-648`), and `modal_app.py` (`:3997-4176`) remain **100% intact**:
- `cel_views`: 6 views `[0, 45, 90, 180, 270, 315]` at `768x768` RGBA (`0°` = `canonical_apose_front_rgba`, `source="original_2d_locked"` on Tier 0 or `"canonical_apose_locked"` on Tier 1/2; `45/90/180/270/315` generated by MV-Adapter LCM-12 from `canonical_apose_front_rgba` and vertically aligned within `MAX_VERTICAL_ALIGN_ERROR_PX = 1.5`).
- `stage1_summary` (pure JSON-serializable dict, zero raw PNG bytes):
  - `mv_metrics`: `backend`, `load_sec`, `geo_ddpm28_sec=0.0`, `geo_ddpm28_removed=True`, `cel_lcm12_sec`, `total_sec`, `peak_vram_gb`, `max_vertical_align_error_px`, `alignment_locked`, `ref_fg_bbox`.
  - `sam_metrics`: `backend`, `total_sec`, `peak_vram_gb`, `median_half_width_px`, `is_thin_line_drawing`, `part_count`, `part_scores`, `part_ratios`, `part_prompts`.
  - `cel_meta[str(deg)]`: `fg_bbox`, `vertical_error_px`, `source`.
  - `sam_parts_meta`: all 6 canonical Stage 1 parts (`head_top_hat`, `face_head`, `torso`, `right_limb_hand`, `left_limb_hand`, `lower_legs`) **computed on `canonical_apose_front_rgba`** so Stage 4 MAT skeleton placement aligns with the A-pose!
  - **Additive Cat 1 JSON Metadata:** `prop_segments` (list of `PropSegmentMeta` without raw PNG bytes), `head_face_alignment_transform`, `mouth_center_fg_bbox_xy`, `mouth_center_canvas_xy`, `artist_preservation_metrics`.
- **Separate Binary Payload Fields (Returned alongside JSON / stored in R2):**
  - `original_2d_locked_rgba_png` (`bytes`)
  - `canonical_apose_front_rgba_png` (`bytes`)
  - `prop_assets` (`dict[prop_id, {"mask_png": bytes, "rgba_png": bytes}]`) — forwarded to Cat 3 (`HeroProps`).

---

## 6. Modal RPC Topology, Speed, Acceleration & True L4 (`4c/16G`) Billing

### 6.1 Valid Modal `.spawn()` / `.get()` RPC Topology (Zero Mid-Function Yields)
Modal `.spawn()` / `.get()` cannot return mid-function and keep executing. Therefore `clean_hero_parallel_orchestrator_cpu` uses a **strict two-case Modal RPC DAG** with explicit per-stage timeouts fitting comfortably inside the **320s** orchestrator (`_ORCHESTRATE_CPU_FN_KWARGS`) and **360s** Worker reaper:

- **Case A — Known Tier 0 Fast-Path (`aposeMode == "skip"` or deterministic CPU pre-screen confirms unoccluded A-pose & 0 props):**
  ```
  [Orchestrator CPU, t=0]
     ├──► clean_stage1_multiview_sam2_l4(input_png_bytes)             [L4 4c/16G, timeout=110s]
     └──► clean_stage2_trellis2_l40s(input_png_bytes)                 [L40S 4c/32G, timeout=140s]
                └──► clean_hero_cpu_stage3_remesh(mesh_blob, ...)     [16c CPU, timeout=180s]
     ──► run_stage4_uv_albedo_rig_glb(...)                            [In-process CPU, ~6s]
  ```
  *Zero extra Stage 1A hop, zero added latency (~55.2s warm baseline `[VERIFIED IN CODE/LOGS]`).*

- **Case B — Default Safe Path (Tier 1/2 Repose OR Props Detected OR Unverified Front Pose):**
  ```
  [Orchestrator CPU, t=0]
     ├──► Step 1 (Run to Completion FIRST):
     │      clean_stage1a_apose_prop_l4(input_png_bytes, route, guided_hints)
     │        [L4 4c/16G, timeout=60s, no enable_memory_snapshot, ~2–4s warm [REQUIRES BENCHMARK]]
     │        returns: canonical_apose_front_rgba_png, original_2d_locked_rgba_png,
     │                 prop_segments[], prop_assets, head_face_alignment_transform,
     │                 mouth_center_fg_bbox_xy, artist_preservation_metrics
     │
     ├──► Step 2 (Launch IN PARALLEL after Step 1 completes):
     │      ├── Branch A: clean_stage1b_multiview_sam2_l4(canonical_apose_front_rgba_png)
     │      │               [L4 4c/16G, timeout=110s, ~18–26s warm [REQUIRES BENCHMARK]]
     │      └── Branch B: clean_stage2_trellis2_l40s(canonical_apose_front_rgba_png, prop_segments, prop_assets)
     │                      [L40S 4c/32G, timeout=140s, ~7.8s warm]
     │                        └──► clean_hero_cpu_stage3_remesh(mesh_blob, mouth_center_fg_bbox_xy)
     │                               [16c CPU, timeout=180s, ~29.5s warm]
     │
     └──► Step 3: run_stage4_uv_albedo_rig_glb(...)  [In-process CPU, ~6s]
  ```
  **Why Case B Preserves Parallel Speed:**
  - `clean_stage1a_apose_prop_l4` finishes completely (`~2–4s` warm for Tier 0/1 `[REQUIRES BENCHMARK]`, `~5–8s` for Tier 2 `[REQUIRES BENCHMARK]`), returning `canonical_apose_front_rgba_png` and `mouth_center_fg_bbox_xy` BEFORE Stage 2 starts, **completely eliminating the Stage 1 || Stage 2 silhouette race**.
  - Because `Branch B` (`Stage 2 ~7.8s + Stage 3 ~29.5s = 37.3s`) dominates `Branch A` (`Stage 1B ~20–26s`), running `Stage 1A` (`~2–4s`) before the parallel fork yields **~57–63s total warm wall-clock** (`<< 320s` orchestrator / `360s` Worker reaper)!
  - **Container Reuse Optimization:** When `Tier 2` diffusion is NOT needed (Tier 0 & Tier 1), `clean_stage1a_apose_prop_l4` never loads SDXL (`~3.5 GB` VRAM max). When `Tier 2` IS needed, `clean_stage1a_apose_prop_l4` loads `SDXL + ControlNet-Union + IP-Adapter + LCM-LoRA` (`~13.0 GB` VRAM) and evicts ControlNet/IP-Adapter via `_flush_cuda_cache()` on exit (`finally:`).

### 6.2 Verified L4 (24 GB) VRAM Budget, Acceleration & True L4 `4c/16G` Billing
| Component | Precision / Backend | Peak VRAM (L4 = 24 GB) | Latency | Evidence Tag |
| :--- | :--- | :--- | :--- | :--- |
| `DWPose` (`yolox_l` + `dw-ll_ucoco_384`) | `onnxruntime-gpu` CUDA | `1.0 – 2.0 GB` | `80 – 350 ms` | `[VERIFIED VIA EXTERNAL SOURCE]` |
| `Florence-2-base` (prop/ambiguous only) | `FP16` (`transformers`) | `0.85 – 1.5 GB` | `200 – 450 ms` | `[VERIFIED VIA EXTERNAL SOURCE]` |
| `SAM-2.1-hiera-small` | `BF16` (`torch.autocast`) | `0.5 – 1.0 GB` | `50 – 120 ms` | `[VERIFIED VIA EXTERNAL SOURCE]` |
| `LaMa-ONNX` (`lama_fp32.onnx`) | `onnxruntime-gpu` CUDA | `~0.4 – 0.8 GB` | `~80 – 180 ms` | `[REQUIRES BENCHMARK]` |
| `Tier 1 TPS/ARAP Limb Unfold` | NumPy / OpenCV vectorized | `0.0 GB` | `~40 – 90 ms` | `[REQUIRES BENCHMARK]` |
| `SDXL-Base-1.0` + `ControlNet-Union` + `IP-Adapter` + `LCM-LoRA` (Tier 2 only) | `FP16`/`BF16` + `flash_attn` | `~11.5 – 13.0 GB` | `~3.0 – 5.0s` (12 LCM steps) | `[VERIFIED VIA EXTERNAL SOURCE]` / `[REQUIRES BENCHMARK]` |
| `MV-Adapter SDXL` (6 views @ `768x768`, 12 LCM steps) | **`BF16` + `channels_last` + `torch.compile` + `flash_attn`** | `~13.0 – 14.5 GB` | `33.0s` baseline -> `~18–24s` opt | `[VERIFIED IN CODE/LOGS]` / `[REQUIRES BENCHMARK]` |
| `DINOv3 ViT-L/16` (Tier 1/2 ONLY; skipped on Tier 0) | `FP16` | `~0.7 – 1.2 GB` | `~40 – 80 ms` | `[REQUIRES BENCHMARK]` |

- **Peak VRAM Safety Check (`RIG_VRAM_SAFETY_LIMIT_GB = 16.5`):**
  - `Stage 1A` (Tier 0/1): `~3.5 – 4.5 GB` (`<< 16.5 GB`).
  - `Stage 1A` (Tier 2): `~14.5 GB` (`<= 16.5 GB`).
  - `Stage 1B` (`MV-Adapter SDXL` + `SAM-2.1`): `~14.5 – 15.5 GB` (`<= 16.5 GB`).
- **Stage 1B Acceleration Synced with `PROOF_SPEED_HARDWARE_COST.md`:**
  1. **Enabled by Default:** `BF16` + `channels_last` memory format + `torch.compile(mode="reduce-overhead")` (using persistent `/weights/{triton_cache, inductor_cache}` at `modal_app.py:654-655`) + `flash_attn==2.7.3` (`modal_app.py:652`).
  2. **No `TeaCache` on 12-Step `LCM-LoRA`:** Do NOT enable `TeaCache` by default on `12`-step `LCM-LoRA` `MV-Adapter` because skipping timesteps on an already distilled 12-step trajectory risks breaching `MAX_VERTICAL_ALIGN_ERROR_PX <= 1.5`.
  3. **Optional Future Speedup `[REQUIRES BENCHMARK]`:** 8-step `LCM-LoRA` / `SDXL-Lightning` (`OpenRAIL++-M`) `[VERIFIED VIA EXTERNAL SOURCE]` requires live `MAX_VERTICAL_ALIGN_ERROR_PX <= 1.5` and cel sharpness benchmark before replacing 12-step `LCM-LoRA`.
- **Reconciled True L4 `4c/16G` Billing Math (`modal_app.py:118` vs `:2686-2689`):**
  - `modal_app.py:118` currently defines `L4_ALL_IN_USD_PER_SEC = 0.000268` (`2c/4G`-equivalent CPU/RAM), whereas `_CLEAN_STAGE1_L4_FN_KWARGS` (`:2686`) allocates `cpu=4.0, memory=16384`.
  - **True L4 `4c/16G` Rate:** **`$0.00029392/s`** (`~$0.000206/s` GPU + `$0.00008792/s` 4c/16G CPU/RAM).
  - **Cat 1 Stage 1A Marginal Cost:**
    - Case A (Tier 0 fast-path): **`+$0.0000`** (`0.00 TL`).
    - Case B Tier 0/1 (`~2.5s` warm + `0.8s` overhead = `3.3s` @ `$0.00029392/s`): **`+$0.00097`** (**`+0.05 TL`**).
    - Case B Tier 2 (`~5.0s` warm + `0.8s` overhead = `5.8s` @ `$0.00029392/s`): **`+$0.00170`** (**`+0.09 TL`**).
    - Both stay comfortably inside `RIG_RESERVE_USD_BY_TIER.hero_3d = 0.075` and `2,601 TL/month` Mode A cap!

---

## 7. Exact File-Level Implementation & Verification Plan

| File | Exact Planned Changes (Cat 1 Only) | Verification / Unit & Live Gates |
| :--- | :--- | :--- |
| `server/kagit_ai_pipeline/pipeline/clean_stage1_multiview_sam2.py` | 1. Add `run_stage1a_apose_and_prop_separation_cuda(...)` implementing DWPose (`rtmlib`), conditional `Florence-2-base`, `SAM-2.1`, `S_prop` + `LaMa ONNX` (`CUDAExecutionProvider`) behind-prop inpaint, Tier 0/1/2 A-pose gate, StyleDNA color/ink lock, `head_face_alignment_transform` (with true `is_identity` check), `mouth_center_fg_bbox_xy` + `mouth_center_canvas_xy`, and 6 Artist-Preservation Gates (skipping DINOv3 load on Tier 0).<br>2. Return lightweight JSON `stage1_summary` separately from binary `prop_assets` (`mask_png`, `rgba_png`).<br>3. Update `generate_stage1_multiviews_cuda` to accept `canonical_apose_rgba` + `original_2d_locked_rgba`, using `BF16` + `channels_last` + `torch.compile` + `flash_attn` (no `TeaCache` on 12-step LCM; `TARGET_VIEW_SIZE=768`, `MAX_VERTICAL_ALIGN_ERROR_PX=1.5`). | Unit tests exercising Tier 0 bypass (0 DINOv3 calls), Tier 1 TPS rotation (`is_identity=False`, exact affine error `< 0.5 px`), Tier 2 mask compositing, preservation gate fail-closed (`STAGE1_ARTIST_PRESERVATION_FAILED`), `mouth_center_fg_bbox_xy` vs `ref_fg_bbox`, and `MAX_VERTICAL_ALIGN_ERROR_PX <= 1.5`. |
| `server/kagit_ai_pipeline/pipeline/sam2_separator.py` | Fix Hata #43 at `:1358, :1363, :2281-2285, :2833-2853`: reconstruct occluded gripping hand pixels inside `inpaint_zone & hand_dilated` BEFORE `classify_hand_style`, remove `holds_prop` early mitten veto, and emit `hand_grip_reconstructed` + `grip_xy_norm`. | Regression unit test: 5-finger hand holding a vertical cane (`holds_prop=True`) MUST classify as `articulated_5_digit` (NOT `mitten_stylized`) and emit clean `prop_segments[]` without amputating fingers. |
| `server/kagit_ai_pipeline/pipeline/turnaround_generator.py` | Keep `ALIGNMENT_TOLERANCE_PX = 1.0`, `FRONT_ARM_ABDUCTION_DEG = 35.0`, `MV_HERO_RESOLUTION = 768`; expose helper for `head_face_alignment_transform` affine matrix & `ref_fg_bbox` coordinate conversion. | Existing turnaround unit tests + affine round-trip test (`max error < 0.5 px`). |
| `server/kagit_ai_pipeline/modal_app.py` | 1. Replace `"onnxruntime>=1.19.0"` (`:717`) with `"onnxruntime-gpu>=1.19.0"` in `_image`.<br>2. Add `clean_stage1a_apose_prop_l4` (`L4 4c/16G`, `timeout=60`, NO `enable_memory_snapshot` per #45!) and update `clean_stage1b_multiview_sam2_l4` (`timeout=110`) + `clean_hero_parallel_orchestrator_cpu` for Case A (`Stage 1 || Stage 2`) vs Case B (`Stage 1A -> (Stage 1B || (Stage 2 -> Stage 3)) -> Stage 4`).<br>3. Forward `route`, `guidedHints`, `canonical_apose_front_rgba_png` & `prop_assets` to Stage 2, and `mouth_center_fg_bbox_xy` to Stage 3/4.<br>4. Add `rtmlib`, `Florence-2-base`, `controlnet-union-sdxl-1.0`, `IP-Adapter`, `lama_fp32.onnx` to `_image` / `/weights`; reconcile L4 `4c/16G` billing rate (`$0.00029392/s`); assert `assert_license_quarantine()`. | `test_modal_strict_gpu_cost.py`, `test_clean_core_v2.py` (must still pass `notIn("enable_memory_snapshot")` and `KAGIT_ALLOW_CPU_FALLBACK=0`), plus route-bypass check for `route_a_stick_line` & `route_c_creature`. |

**Mandatory Empirical Proof Gates Before Cutover `[REQUIRES BENCHMARK]`:**
1. **Curated 2D Character Benchmark Suite (4 Archetypes):** (a) *Baron* (already A-pose + cane prop -> extracts `cane` prop, `hand_grip_reconstructed=True`, `articulated_5_digit`, `mouth_center_fg_bbox_xy` accurate within `<= 2 px`), (b) *Stick Figure* (`route_a_stick_line` -> bypasses A-pose), (c) *Crossed-Arms / Arms-Down Cartoon* (triggers Tier 1 or Tier 2, passes `arm_torso_clearance_px >= 6.0`, `untouched_head_ssim >= 0.985`, `dinov3_cosine_sim >= 0.85`, `palette_emd_lab <= 6.0`, and `is_identity=False`), (d) *Quadruped Creature* (`route_c_creature` -> bypasses A-pose).
2. **Visual `read_file` Inspection Gate (#44, #51):** Inspect rendered `canonical_apose_front_rgba_png`, `prop_assets[id]["rgba_png"]`, `cel_contact_sheet_png`, and `sam2_masks_png` directly with human/vision verification — never rely solely on numeric metrics.
3. **Live Modal L4 Timing & VRAM Benchmark:** Measure cold & warm Stage 1A (`60s` timeout) + Stage 1B (`110s` timeout) seconds, peak VRAM (`<= 16.5 GB`), `torch.compile` + `BF16` + `channels_last` speedup, and confirm total wall-clock `< 65s` warm and true L4 `4c/16G` billing (`$0.00029392/s`) `< 1.65 TL/job`.

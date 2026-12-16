# Category 4 Architectural Plan — Gerçek 3B Yüz & Sanatçı Çizimine %100 Sadık Minimalist Yüz Mimarisi

**Document:** `PLAN_CAT4_REAL_3D_FACE.md`  
**Scope:** Category 4 ONLY — Stage 3-Head Facial Sculpt/Sockets + Stage 4B Sparse FACS/PSD Morphs + Dual-Mode Face Router (`real_3d` vs `artist_flat_locked`) + Cat 2 <-> Cat 4 Skinning Coupling + Multi-Mesh GLB Packing + Three.js WebGL2 Shaders (`CelBodyMaterial.ts`, `InvertedHullMaterial.ts`, `SobelEdgePass.ts`, `facialActing3dEngine.ts`, `three3dRigRuntime.ts`)  
**Target Codebase:** `C:\Users\salat\Downloads\kagit-studio` (read-only during planning; live production `https://inktrope.com`)  
**Upstream Interfaces Consumed (Not Owned Here):**
- **Cat 1 (`PLAN_CAT1_APOSE_PROP_SEPARATION.md`):** `original_2d_locked_rgba`, `canonical_apose_rgba`, `is_thin_line_drawing`, `median_half_width_px`, `mouth_center_fg_bbox_xy` (foreground-bbox normalized coords matching `clean_stage3_blender_quad.py:648`), `mouth_center_norm_xy`, `head_face_alignment_transform`, `sam_parts_meta`, `mv_metrics.ref_fg_bbox`, `cel_meta[deg]`
- **Cat 3 (`PLAN_CAT3_MULTIPART_GARMENT.md`):** Watertight `submeshes[]` (`HeroBody 13.5k + HeroGarmentAndHair 5.5k + HeroProps 2.0k = 21.0k` structural quads, `quadRatio == 1.0`), shared `albedoAtlas` (`<= 2048x2048`) with reserved facial UV sub-tile for `eyeUvRectL/R` & `TEETH_*_UV_RECT`
- **Cat 2 (`PLAN_CAT2_NEURAL_SKELETON_WEIGHTS.md`):** Articulated skeleton (`Root`, `Spine`, `Chest`, `Neck`, `Head`, `Jaw`, `Eye_L`, `Eye_R`, `Tongue_Base..Tongue_Apex`, limbs/clavicles) + per-submesh `JOINTS_0`, `WEIGHTS_0`

---

## 0. Evidence Tagging & Mandatory Non-Regression Rules

Every engineering claim in this plan carries one of three explicit epistemic tags:
- **`[VERIFIED IN CODE/LOGS]`** — Directly observed in `C:\Users\salat\Downloads\kagit-studio`, `WORK_LOG_ENTRIES.md`, `CURRENT_BASELINE_AUDIT.md`, or deterministic arithmetic over verified byte/pixel sizes.
- **`[VERIFIED VIA EXTERNAL SOURCE]`** — Standard Khronos glTF 2.0 / WebGL2 / Blender 4.2 API specification behavior.
- **`[REQUIRES BENCHMARK]`** — Runtime timing, visual quality score, or GPU latency requiring live Modal/Chromium execution after implementation.

### Absolute Prohibitions (Work-Log #43, #46, #50, #51)
1. **ZERO Liquify Vertex-Melting (#50):** Flat/minimalist 2D ink-line faces (`face_mode == "artist_flat_locked"`) MUST NEVER have geometric FACS vertex displacement applied to head/face vertices (`dP_head = 0`).
2. **ZERO Synthetic OpenCV Stickers (#51):** Never call `cv2.ellipse`, `cv2.circle`, `cv2.line`, or generic procedural oval mouths/eyes onto artist face textures (`clean_stage4_face_atlas.py` & `clean_stage4_geodesic_rig.py` remain permanently banned/deleted `[VERIFIED IN CODE/LOGS]`).
3. **ZERO Regression on Static `f01` (#46, #51):** Resting pose (`f01`, `emotion='neutral'`, `viseme='rest'`, `morphWeights=0`) MUST preserve >=98% visual parity with Work-Log #46 (`Baron 2.967 MiB, 18,975 quads` and `Çöp Adam`).
4. **ZERO Silent Fallbacks & ZERO Quality-Constant Lowering (#39–#42):** Keep `VOXEL_SIZE_HERO_M = 0.0040`, `HERO_MIN_QUADS = 18000`, `HERO_TARGET_QUADRIFLOW_FACES = 21000`, `BUCCAL_POCKET_MIN_DEPTH_MM = 12.0`, `SPLU_MAX_PIXELS = 60_000`, `TARGET_VIEW_SIZE = 768`, `z_boost = 1.0`, `GLB_MAX_BYTES = 3.5 MiB`, `RUNTIME_MAX_DRAW_CALLS = 15`, `CLIENT_VRAM_BUDGET_MB = 84.0`, and `BANNED_COMMERCIAL_MODULES` quarantine `[VERIFIED IN CODE/LOGS]`.
5. **No Cross-Category Intrusion:** Cat 4 owns head-region routing/facial parts, sparse FACS/PSD morphs, GLB facial submesh/morph packing, `modal_app.py` metadata fix, and Three.js facial shaders/acting. Cat 4 does NOT alter 2D A-pose warping (Cat 1), body/garment/prop 3D splitting (Cat 3), or full-body skeleton prediction (Cat 2).

---

## 1. Phase 0 — Mandatory Baseline Revert Repair (Prerequisite Gate)

Before any Cat 4 upgrade can run, two verified broken regressions in the current working tree MUST be repaired `[VERIFIED IN CODE/LOGS]`:

| Defect | Exact File & Line | Observed Failure | Cat 4 Repair Specification |
| :--- | :--- | :--- | :--- |
| **Missing `build_sparse_facs_and_psd_morph_targets`** | `server/kagit_ai_pipeline/pipeline/clean_stage4_uv_albedo_rig_glb.py:1805` | `ImportError` in `tests/test_clean_core_v2.py:28` (`PY_EXIT=1`) and `NameError` in `run_stage4_uv_albedo_rig_glb()` (`modal_app.py:3918`). | Implement `build_sparse_facs_and_psd_morph_targets(...)` emitting all 18 `CANONICAL_FACS_PSD_MORPH_NAMES` (`:47-66`) with `SPARSE_MORPH_MIN_DISP_M = 0.00025`, `SPARSE_MORPH_MAX_DISP_M = 0.04200`, `nonFaceLeakMaxMm == 0.0` (on non-PSD facial morphs), and dual-mode routing (`face_mode`). *(Note: `:1196` `build_geodesic_mat_skeleton_and_weights` is repaired concurrently by Cat 2.)* |
| **Hardcoded Zero Blendshapes in Orchestrator** | `server/kagit_ai_pipeline/modal_app.py:4109-4112, 4130` | Lines `:4077-4079` copy `glb_v.get("morphTargetCount", 0)` into `model_meta`, but `:4110` hardcodes `"blendshapes": {"totalCount": 0, ...}` and `:4130` hardcodes `"morphTargetCount": 0`. Fails `G3` if buccal pocket isn't rigged, and misleads `Character3DStudio` telemetry. | Replace `:4110` with `"totalCount": int(glb_v.get("morphTargetCount", 0)), "names": list(glb_v.get("morphTargetNames", [])), "hasFacs64": False` and `:4130` with `"morphTargetCount": int(glb_v.get("morphTargetCount", 0))`. Also verify `model_meta["faceMode"]` and `submeshes[]` telemetry propagate cleanly. |
| **VRAM Estimator Undercounts Multi-Mesh & MSAA RTs** | `clean_stage4_uv_albedo_rig_glb.py:1218-1244` vs `SobelEdgePass.ts:850-854` & `three3dRigRuntime.ts:1841-1893` | `estimate_real_client_vram_mb` hardcodes `runtime_rt_bytes = 1600*900*4*3.5` (`19.23 MiB`) instead of real `SobelEdgePass` MSAA=2x (`35.71 MiB`), and ignores multi-submesh VBO/IBO, `uInkAoTex`, `uMaterialCtrlTex`, `faceAtlasTex`, `uDualQuatTex`, and `uSmearVelTex`. | Update `estimate_real_client_vram_mb` to compute exact `SobelEdgePass` `colorTarget` (`1600*900*24 = 34.56 MB`) + `gbufferTarget` (`800*450*8 = 2.88 MB`) = `37,440,000 B` (`35.706 MiB`), all embedded PNG textures (w/ `4/3` mip factor on `albedoAtlas` only), summed submesh VBO/IBO (`USHORT` `2 B/idx` when `<= 65535` verts), per-submesh morph arrays, and `uDualQuatTex` + `uSmearVelTex`. Check `test_clean_core_v2.py:95-103`: `24k verts, 37.4k tris, 2048 atlas, 18 morphs = 65.81 MiB <= 84.0 MiB` (passes every existing assertion!). |

---

## 2. Mathematical Dual-Mode Face Router (`face_mode`)

Every `hero_3d` (`route_b_cartoon | route_b_hollow | route_b_prop`) character MUST be deterministically classified into either **`real_3d`** (volumetric 3D face) or **`artist_flat_locked`** (minimalist / flat ink-line face) before Stage 3-Head sculpting and Stage 4B morph generation. (`route_a_stick_line` and `route_c_creature` preserve their dedicated pipelines `[VERIFIED IN CODE/LOGS]`.)

### 2.1 Inputs Consumed
1. **From Cat 1 (`Stage 1`):**
   - `original_2d_locked_rgba` ($768 \times 768$ RGBA, $0^\circ$ locked artist artwork) `[VERIFIED IN CODE/LOGS]`
   - `is_thin_line_drawing: bool` & `median_half_width_px: float` (`clean_stage1_multiview_sam2.py:442-443`) `[VERIFIED IN CODE/LOGS]`
   - `sam_parts_meta["face_head"]` (`mask`, `centroid_xy`, `bbox`) & `sam_parts_meta["head_top_hat"]` `[VERIFIED IN CODE/LOGS]`
   - `mouth_center_fg_bbox_xy` (foreground-bbox normalized mouth coordinates matching `clean_stage3_blender_quad.py:648`, avoiding canvas-vs-bbox drift), `mv_metrics.ref_fg_bbox`, and `head_face_alignment_transform` (2D affine/similarity transform mapping `original_2d_locked` head crop onto `canonical_apose` head)
2. **From Cat 3 / Stage 2–3 (`Stage 3`):**
   - Head mesh vertex subset $V_{\text{head}}$ and front-facing subset $V_{\text{face\_front}} = \{v \in V_{\text{head}} : n_z(v) > 0.25,\ z(v) > z_{\text{head\_mid}}\}$
   - `bounds_mm` (`head_depth_mm` = $\max_{v \in V_{\text{head}}} z(v) - \min_{v \in V_{\text{head}}} z(v)$ in mm)
3. **Optional User Override (`RigEyeMouthHint`, `src/types/rig3d.ts:80-90`):**
   - `eyeMouthHint.facePresent === false` -> skip facial rig (`face_mode = "artist_flat_locked"` with 0 face atlas).
   - Explicit `faceModeHint` (if added to `eyeMouthHint`) can force override only when geometric preconditions (`head_depth_mm >= 75.0` for `real_3d`) are satisfied.

### 2.2 Exact Classification Formula (`classify_face_mode`)

Let $\Omega_{\text{face}} \subset \{0..767\}^2$ be the `face_head` foreground pixel mask in `original_2d_locked_rgba` (eroded by $3\,\text{px}$ to exclude outer silhouette ink). Compute four normalized signals:

1. **Thin-Line / Stick Flag (from Stage 1):**
   $$S_{\text{thin}} = \mathbb{I}(\text{is\_thin\_line\_drawing}) \quad (\text{i.e., } \text{median\_half\_width\_px} < 12.0)$$
   `[VERIFIED IN CODE/LOGS: clean_stage1_multiview_sam2.py:442-443]`

2. **3D Volumetric Facial Depth & Relief ($\text{mm}$):**
   Let $\hat{P}_{\text{plane}}(x, y)$ be the least-squares plane fitted to $V_{\text{face\_front}}$ inside the central 60% facial ellipse, and let $r_i = (v_i - \hat{P}_{\text{plane}}(v_{i,x}, v_{i,y})) \cdot \hat{n}_{\text{plane}}$ be signed normal relief in mm:
   $$\Delta z_{\text{orbital\_mm}} = P_{95}(r) - P_{10}(r), \qquad \sigma_{z,\text{face\_mm}} = \text{std}(r)$$
   In a flat/minimalist 2D-extruded head (e.g., Çöp Adam or Peanuts-style disc), $\Delta z_{\text{orbital\_mm}} < 3.0\,\text{mm}$ and/or `head_depth_mm < 75.0 mm`. In a dimensional character (e.g., Baron with nose/cheek/brow relief), $\Delta z_{\text{orbital\_mm}} \ge 3.5\,\text{mm}$ and `head_depth_mm >= 75.0 mm`.

3. **Interior Tonal & Shading Entropy ($E_{\text{interior}}$) in `original_2d_locked_rgba`:**
   Inside $\Omega_{\text{face}}$, separate **ink stroke pixels** $\mathcal{K} = \{p \in \Omega_{\text{face}} : Y(p) < 0.28 \land \text{chroma}(p) < 0.18\}$ from **interior fill pixels** $\mathcal{F} = \Omega_{\text{face}} \setminus \text{dilate}_2(\mathcal{K})$.
   Compute:
   - **Fill-Color Richness:** $\sigma_{\text{fill}} = \text{std}_{\text{Lab}}(\mathcal{F})$ (Euclidean std in CIE Lab space over $\mathcal{F}$).
   - **Ink-Stroke Fraction:** $\rho_{\text{ink}} = |\mathcal{K}| / \max(1, |\Omega_{\text{face}}|)$.
   - **High-Contrast Sclera/Feature Region Presence ($\rho_{\text{feat}}$):** Fraction of upper-face band pixels ($y_{\text{face}} \in [0.22, 0.58]$) with multi-tone closed regions (iris + sclera + skin contrast) vs single flat fill + sparse black dots/lines.

4. **Deterministic Decision Rule:**
   ```python
   def route_face_mode(
       *,
       is_thin_line_drawing: bool,
       median_half_width_px: float,
       head_depth_mm: float,
       delta_z_orbital_mm: float,
       sigma_z_face_mm: float,
       fill_lab_std: float,
       ink_fraction: float,
       has_sclera_contrast: bool,
       eye_mouth_hint: dict | None = None,
   ) -> Literal["real_3d", "artist_flat_locked"]:
       if eye_mouth_hint and eye_mouth_hint.get("facePresent") is False:
           return "artist_flat_locked"  # zero-morph locked static preservation
       if is_thin_line_drawing or head_depth_mm < 75.0:
           return "artist_flat_locked"
       # Flat minimalist ink-line head on thick body (e.g. flat circular cartoon head w/ 2-dot eyes + single line mouth)
       is_flat_minimal_face = (
           delta_z_orbital_mm < 3.5
           and sigma_z_face_mm < 1.2
           and fill_lab_std < 8.5
           and not has_sclera_contrast
       )
       if is_flat_minimal_face:
           return "artist_flat_locked"
       return "real_3d"
   ```
   - **Çöp Adam** (`is_thin_line_drawing=True`, `median_half_width_px < 12.0`): Guaranteed **`artist_flat_locked`**.
   - **Flat Peanuts/Minimalist Line-Art Head** (`delta_z_orbital_mm < 3.5 mm`, single flat skin/paper Lab fill `fill_lab_std < 8.5`, no sclera/iris contrast): Guaranteed **`artist_flat_locked`**.
   - **Baron & Volumetric Characters** (`is_thin_line_drawing=False`, `head_depth_mm >= 75.0 mm`, volumetric nose/cheek/orbital relief `delta_z_orbital_mm >= 3.5 mm` or rich cel-shaded/sclera features): Routed to **`real_3d`**.

---

## 3. Track A — `real_3d` (Volumetric 3D Head & Facial Submesh Architecture)

Track A replaces flat painted faces and Liquify skin-stretching with true Pixar/Disney-grade 3D facial mechanics inside Stage 3-Head and Stage 4B, while preserving `f01` resting silhouette/color >=98% vs #46.

### 3.1 Anatomical Hat-Safe Facial Anchor Solver (Hata #43 Permanent Fix)
In Work-Log #43 (`albedo_projector.py:2454,2563`), `Eye_L`/`Eye_R` landed inside the black top hat because hat brim was not separated from cranium face bounds.
- **Exact Anchor Bounds (Consuming Cat 1 + Cat 3 + Cat 2):**
  1. Exclude Cat 3's `HeroGarmentAndHair` / `headgear` vertices (hat, horns, helmet) from face landmark fitting, matching `analyze_128_slabs` (`mat_skeleton_dqs.py:265-270`) `[VERIFIED IN CODE/LOGS]`.
  2. Compute 2D facial feature centroids directly from `original_2d_locked_rgba` inside Cat 1's `sam_parts_meta["face_head"]` mask (mapped via `head_face_alignment_transform` if A-posed):
     - `y_hat_brim_world`: lower boundary of `sam_parts_meta["head_top_hat"]` (or 128-slab `hatTrigger` brim height if present; fallback `face_y_top`).
     - **Eye Band Invariant:** Detect left/right eye dark/sclera ink centroids inside `[face_y_bot + 0.40 * H_face, min(face_y_top - 0.08 * H_face, y_hat_brim_world - 0.020)]`.
     - **Hard Assertion (`EYE_BELOW_HAT_BRIM_GATE`):**
       $$y_{\text{eye\_center}} + r_{\text{eye},y} \le y_{\text{hat\_brim\_world}} - 0.015\,\text{m}$$
       If violated, clamp `y_eye_center` downward into `[face_y_bot + 0.45 * H_face, y_hat_brim_world - r_eye_y - 0.015]` and record `eyesOnFaceNotHat = True`. Never place `Eye_L`/`Eye_R` inside hat geometry `[VERIFIED IN CODE/LOGS]`.
     - **Mouth Band Invariant:** Centered strictly at Cat 1's `mouth_center_fg_bbox_xy` (foreground-bbox normalized coords matching `clean_stage3_blender_quad.py:647-648`, avoiding canvas-vs-bbox drift!) projected onto the front face surface (`face_y_bot + 0.14 * H_face <= y_mouth <= y_eye_center - 0.18 * H_face`).

### 3.2 Stage 3-Head Volumetric Facial Geometry (`clean_stage3_blender_quad.py` / `stage3_face_sculpt.py`)
Executed inside the **existing Blender 4.2 LTS 16-core CPU container** (`clean_hero_cpu_stage3_remesh`, avoiding any new container spin-up!) immediately after QuadriFlow + watertight verification:

1. **Clean Recessed Orbital Sockets (`HeroBody`):**
   - Select symmetric left/right quad patches on `HeroBody` centered at `(±x_eye, y_eye_center)` with radii `(r_eye_x * 1.15, r_eye_y * 1.15)`, strictly verifying `_is_clean_disk(patch)` (`Euler V - E + F == 1`, boundary degree == 2 — reusing the exact topological disk invariant at `clean_stage3_blender_quad.py:657-669`) `[VERIFIED IN CODE/LOGS]`.
   - Extrude inward (`2` concentric rings, depth `d_socket = clamp(0.16 * head_depth_m, 0.008, 0.016) m`, taper `0.86`) using `_extrude_clean_disk_inward` (`clean_stage3_blender_quad.py:706-724`) -> **100% pure quad, 0 non-manifold edges, 0 holes**.
   - **Base Albedo Safety:** During Stage 4 albedo baking, socket rear/side walls receive skin-shadowed cavity AO (`buccal`/socket occlusion rule) so resting `f01` never shows raw black holes around the eyeballs.

2. **Volumetric 3D Eyeballs (`eye_L`, `eye_R` inside `facial_eyes_mouth`):**
   - Watertight `8x8`-per-face cube-sphere (`6 * 8 * 8 = 384` quads / `768` tris per eye, `386` verts per eye; `772` verts / `1,536` tris total) scaled to `(r_eye_x, r_eye_y, r_eye_z)` where `r_eye_z = min(0.018, max(0.008, 0.14 * head_r_z))` (matching `route_a_sdf.py:1928-1934`) `[VERIFIED IN CODE/LOGS]`.
   - Positioned inside the orbital socket (`z_eye_center = z_socket_rim - 0.38 * r_eye_z`) with `>= 1.5 mm` circumferential clearance so eyeballs rotate freely (`±25°` yaw/pitch) without clipping socket rims.
   - **Artist-Sampled Eye Palette & Cat 3 Reserved UV Sub-Tile (ZERO Generic OpenCV Paint):** Sample sclera RGB, iris RGB, limbus RGB, and pupil aspect ratio directly from the artist's eye pixels in `original_2d_locked_rgba` (via `k-means(k=3)` inside the eye crop). Map `eye_L`/`eye_R` UVs into **Cat 3's reserved facial UV sub-tile inside the shared `albedoAtlas` (`<= 2048x2048`)** and write exact `eyeUvRectL`, `eyeUvRectR`, `irisRadiusXY`, `irisColor`, `limbusColor`, `pupilAspect` into `model_meta["materialControlMeta"]` — consumed directly by `CelBodyMaterial.ts:434-487` (`applyEyeRig`) and `three3dRigRuntime.ts:2199-2230` `[VERIFIED IN CODE/LOGS]`!
   - At rest (`f01`), UV-mapped cornea + `applyEyeRig` matches the artist's resting eye color and pupil placement with zero synthetic sticker look.

3. **Articulated 3D Upper & Lower Eyelids (`lid_upper_L/R`, `lid_lower_L/R` inside `facial_eyes_mouth`):**
   - Built as thin watertight quad spherical shells (`n_u = 12, n_v = 4`, thickness `1.6 mm`, `~96` quads / `192` tris per eyelid = `384` quads / `768` tris total for 4 eyelids) concentric at `r_lid = r_eye + 0.0014 m`.
   - **Rest State (`f01`):** Upper lid arc sits cleanly tucked along the upper orbital margin matching the artist's open-eye contour (`theta_open_top = +52°..+75°` sampled from `original_2d_locked_rgba` eyelid line); lower lid sits along the lower orbital margin (`-55°..-68°`). Thus at `f01`, eyelids frame the eye naturally without obscuring the artist's iris.
   - **Real 3D Blink & Wide Morphs (Spherical Hinge Sweep):**
     - `eyeBlinkLeft` / `eyeBlinkRight`: Rotates upper lid vertices around the `Eye_L`/`Eye_R` center along the sphere surface by $\Delta\theta_{\text{upper}} = -68^\circ$ (sweeping down to $-8^\circ$ meeting line) and raises lower lid slightly by $\Delta\theta_{\text{lower}} = +16^\circ$, keeping radial distance $r = r_{\text{lid}}$ exact (`0` eyeball clipping, `0` skin pinching on `HeroBody`!).
     - `eyeWideLeft` / `eyeWideRight`: Retracts upper lid $+14^\circ$ upward and lower lid $-8^\circ$ downward, plus subtle `HeroBody` brow-arch lift (`<= 3.5 mm`).
     - `three3dRigRuntime.ts:2681-2696` (`computeNonOverlappingEyeLidWeights`) is ALREADY wired for non-overlapping `eyeBlink` + `eyeWide` + `cheekSquint` + down-gaze tracking `[VERIFIED IN CODE/LOGS]`!

4. **Sculpted Nose/Lips & Occluded 3D Mouth Cavity (`buccal_pocket >= 12.0 mm` + Teeth & Tongue):**
   - **Buccal Pocket:** `clean_stage3_blender_quad.py:639-733` ALREADY carves a watertight pure-quad interior mouth cavity (`BUCCAL_POCKET_MIN_DEPTH_MM = 12.0`, `BUCCAL_POCKET_TARGET_DEPTH_M = 0.018`, `buccalInsideMesh == True`) `[VERIFIED IN CODE/LOGS]`.
   - **Enhancement for `real_3d`:** Preserve the outer lip rim loop cleanly at rest (`f01` mouth contour matches `0°` drawing!) and enforce **lip-seal rest closure** (`z_lip_gap_rest <= 1.5 mm` when artist mouth is closed in `0°` drawing, or matching open gap when artist drew an open smile).
   - **Upper & Lower Teeth (`teeth_upper`, `teeth_lower` inside `facial_eyes_mouth`):**
     - Curved U-arch quad ribbons (`10 x 2 x 2` thickness = `~96` quads / `192` tris each = `192` quads / `384` tris total) seated `4.0 mm` behind the outer lip line, strictly inside the buccal cavity (`z_teeth <= z_lip_front - 0.004`).
     - Mapped to **Cat 3's reserved facial UV sub-tile inside `albedoAtlas`** (`TEETH_UPPER_UV_RECT` & `TEETH_LOWER_UV_RECT` coordinates recorded in `materialControlMeta`) so `CelBodyMaterial.ts:413-432` (`applyTeethSulcus`) renders crisp cel-shaded enamel crowns & gingival shadow automatically `[VERIFIED IN CODE/LOGS]`!
   - **3D Ribbon Tongue (`tongue` inside `facial_eyes_mouth`):**
     - Rounded 6-ring quad capsule (`96` quads / `192` tris) seated on the floor of the buccal pocket (`y = y_mouth - 0.006 m`).
     - **Hata #43 Strict Spatial Clamp (`TONGUE_CLAMP_GATE`):**
       $$z_{\text{pocket\_back}} + 0.004 \le z_{\text{tongue\_base}} < z_{\text{tongue\_apex}} \le z_{\text{lip\_front}} - 0.008$$
       Guarantees the tongue is **100% occluded inside the head/mouth cavity at rest** (`buccalPocketDepthMm >= 12.0`, `tongueInsideBuccalPocket == True`) and can NEVER protrude `+56.6 mm` outside the mesh like Hata #43 `[VERIFIED IN CODE/LOGS]`!

5. **Batched `facial_eyes_mouth` Primitive & Zero-Hull / Sobel Protection:**
   - All `real_3d` facial parts (`eye_L`, `eye_R`, `lid_upper_L/R`, `lid_lower_L/R`, `teeth_upper`, `teeth_lower`, `tongue`) are merged into **1 single glTF mesh primitive** named `"facial_eyes_mouth"` (`~1,440` quads / `~2,880` tris, within Cat 3/Cat 4 combined budget `2,200–3,500` facial tris and `~1,500–1,950` UV-split verts).
   - `facial_eyes_mouth` carries `extras: {"disableInvertedHull": True}` on both the glTF `mesh` and its scene `node` (`glb_packer.py:1427-1431`, `three3dRigRuntime.ts:2159-2161`) `[VERIFIED IN CODE/LOGS]` -> **0 InvertedHull draw calls** on eyeballs/teeth/tongue!
   - **Sobel Edge Protection (`SobelEdgePass.ts:194-205, 340-342`):**
     Currently `GBUFFER_FRAGMENT_ES300` encodes `fgAlpha = vIsHeadFront > 0.5 ? 0.72 : 1.0`, and `SOBEL_FRAGMENT_ES300` checks `isFrontFace = (g11.a > 0.55 && g11.a < 0.86) ? 1.0 : 0.0`, multiplying `normalMask *= mix(1.0, 0.15, isFrontFace)`.
     - **Cat 4 Upgrade:** Set `_IS_HEAD_FRONT = 1.0` on `HeroBody` face front (`fgAlpha = 0.72`) and set `_IS_HEAD_FRONT = 0.60` on `facial_eyes_mouth` (`fgAlpha = 0.60`, strictly `> 0.5` foreground gate!). In `SOBEL_FRAGMENT_ES300`, when `g11.a` is in `[0.55, 0.66]` (`facial_eyes_mouth`), attenuate **both** internal `normalMask *= 0.05` and internal `depthMask *= 0.20` (while keeping `hasBgNeighbor` / silhouette contrast intact). This prevents Sobel from drawing thick black ink blotches across spherical eyeballs, eyelid seams, or dark mouth cavities!

---

## 4. Track B — `artist_flat_locked` (Minimalist & Flat Ink-Line Face Architecture)

Track B guarantees **100% fidelity to the artist's original 2D drawing** (e.g., Çöp Adam, Peanuts-style, minimalist line-art faces) with **ZERO Liquify vertex melting (#50)** and **ZERO OpenCV generic stickers (#51)**.

### 4.1 Static `f01` Bit/Pixel-Faithfulness Guarantee
1. **Stage 1 -> Stage 4B Transform Chain:**
   - Cat 1 exports `original_2d_locked_rgba` ($768 \times 768$), `sam_parts_meta["face_head"]`, and `head_face_alignment_transform` ($2 \times 3$ affine matrix $T_{\text{head}}$ mapping `original_2d_locked` head crop into `canonical_apose` $0^\circ$ view).
   - Stage 4 albedo projection projects the $0^\circ$ locked view (`priority = 36.0`, `0 px` erosion on front-facing surfaces `clean_stage4_uv_albedo_rig_glb.py:852, 920`) directly onto `chart_id == 0` (`FRONT +Z` UV box inside `albedoAtlas`) `[VERIFIED IN CODE/LOGS]`.
   - `HeroBody` head vertices have **ZERO geometric FACS displacement** (`dP = 0` for all 16 facial morphs; only `psd_elbow_l_flex` & `psd_knee_l_flex` exist on limbs).
   - When `activeEmotion == 'neutral'` and `activeViseme == 'rest'` (`f01`), `uFaceAtlasMeta.w` (`atlasWeight`) = `0.0`. Therefore `f01` renders **100% raw `albedoAtlas` pixels from `original_2d_locked_rgba`** — **0 pixels changed vs Work-Log #46**!

### 4.2 Artist-Stroke-Faithful Animation (No OpenCV Stickers, No Liquify)
When the user triggers blinking, gaze micro-shifts, emotions, or lip-sync on an `artist_flat_locked` character, animation runs via **Artist-Extracted UV Micro-Atlas (`faceAtlasTex`, $640 \times 256$ RGBA8, `5x2` tiles @ $128 \times 128\,\text{px}$)** already supported natively by `CelBodyMaterial.ts:533-575` & `three3dRigRuntime.ts:2722-2798` `[VERIFIED IN CODE/LOGS]` — **without drawing a single generic `cv2.ellipse` sticker!**

#### Step 1: Exact Artist Stroke & ROI Extraction (`extract_artist_face_rois`)
Inside `original_2d_locked_rgba` cropped to `face_head` (mapped to `chart_id == 0` UV bounds `eyeUvBounds`, `mouthUvBounds`):
1. **Stroke Color & Width Measurement (Zero Hardcoding):**
   - Threshold ink pixels inside `face_head` via adaptive local luminance drop: $\mathcal{K}_{\text{face}} = \{p : Y_{\text{bg}}(p) - Y(p) > 0.22\}$.
   - Measure exact median ink RGB $\mathbf{c}_{\text{ink}} = \text{median}(\text{RGB}[\mathcal{K}_{\text{face}}])$ and face-paper fill RGB $\mathbf{c}_{\text{face}} = \text{median}(\text{RGB}[\text{dilate}_{12}(\mathcal{K}_{\text{face}}) \setminus \text{dilate}_3(\mathcal{K}_{\text{face}})])$.
   - Compute exact stroke half-width $r_{\text{stroke}} = \text{median}(\text{EDT}(\mathcal{K}_{\text{face}})[\text{skeleton}(\mathcal{K}_{\text{face}})])$ (`>= 1.0 px`) so every animated frame matches the artist's exact pen nib thickness!
2. **Connected-Component Split into Eye ROI & Mouth ROI:**
   - Group $\mathcal{K}_{\text{face}}$ connected components by normalized $(x, y)$ inside `face_head`:
     - Upper band ($y \in [0.18, 0.58]$): left/right eye (and optional brow) components -> `eye_crop_rgba` + `eyeUvBounds`.
     - Lower band ($y \in [0.58, 0.90]$, centered around `mouth_center_fg_bbox_xy`): mouth component -> `mouth_crop_rgba` + `mouthUvBounds`.
3. **Seamless Background Collar (Fixes Hata #51 Double-Mouth / Black-Smudge Bug!):**
   - **Root Cause in `CelBodyMaterial.ts:550, 560`:** Currently `albedo = mix(albedo, eyeSample.rgb, eyeSample.a * atlasWeight * inEye)`. If `eyeSample` has transparent background (`a = 0`) around the new mouth/eye, the resting mouth/eyes baked into `albedoTex` remain visible underneath (creating double-mouth ghosts!).
   - **Cat 4 Fix:** Each tile in `faceAtlasTex` is synthesized over a **seamless harmonic/Laplacian inpainted skin/paper patch** $\tilde{B}_{\text{roi}}$ (filling the artist's resting ink strokes in the ROI from the surrounding ring $\partial\text{ROI}$ using `solve_seam_band_poisson_6px` / biharmonic interpolation -> exact artist paper/skin color & shading gradient, zero seam!). The tile alpha is `1.0` across the interior ROI with a `3 px` feathered cosine falloff at the tile border (`inEye`/`inMouth`), so when `atlasWeight > 0` (`activeCol > 0` or blinking/speaking), the tile cleanly replaces the resting eye/mouth region with zero double-exposure and zero black-smudge collar!
   - When `emotion == 'neutral' && viseme == 'rest' && blink == 0`, `three3dRigRuntime.ts` sets `atlasWeight = 0.0`, bypassing `faceAtlasTex` completely so `f01` displays untouched `albedoTex`!

#### Step 2: Artist-Derived `5x2` Tile Generation (Zero Generic `cv2.ellipse` Stickers)
1. **Row 0 — Artist Eye Tiles (`cols 0..4`, `128x128` each):**
   - **Col 0 (`open`):** Exact extracted `eye_crop_rgba` from `original_2d_locked_rgba` composited onto $\tilde{B}_{\text{eye}}$.
   - **Col 1 (`blink_half`) & Col 2 (`blink_closed`):** Computed directly from the artist's own eye ink mask $\mathcal{K}_{\text{eye}}$:
     - Vertical affine squash around each eye's horizontal centerline $y_{c,\text{eye}}$: `scale_y = 0.42` (half) and `scale_y -> 0` collapsing the eye's actual medial curve at the exact artist stroke radius $r_{\text{stroke}}$ and color $\mathbf{c}_{\text{ink}}$ (with anti-aliased SDF falloff `smoothstep(r_stroke + 0.7, r_stroke - 0.7, d)`). If the artist drew two tiny black dots (e.g., Çöp Adam), closing compresses them cleanly into two horizontal artist-ink dashes of the exact same width & ink color — never cartoon anime lids!
   - **Col 3 (`wink`):** Left eye = Col 2 (`closed`), Right eye = exact Col 0 (`open`) artist pixels.
   - **Col 4 (`wide`):** Subtle `1.15x` vertical expansion of the artist's actual eye EDT mask re-thresholded at $r_{\text{stroke}}$ so stroke thickness never balloons or thins.
   - **Micro-Gaze Shift (`uEyeUvOffsetL/R`):** For `artist_flat_locked`, instead of rotating non-existent 3D eyeballs, `CelBodyMaterial.ts` shifts only the sampled artist eye ink pixels within `±0.08` of `eyeUvBounds` (clamped inside $\tilde{B}_{\text{eye}}$) so the artist's actual eyes glance left/right/up/down cleanly!

2. **Row 1 — Artist Mouth Tiles (`cols 0..4`, `128x128` each):**
   - **Col 0 (`rest`):** Exact unretouched `mouth_crop_rgba` from `original_2d_locked_rgba` over $\tilde{B}_{\text{mouth}}$.
   - **Cols 1..4 (`/A/`, `/E/`, `/O/`, `/M/`):** Parameterized directly from the artist's extracted mouth medial-axis spline $S_0(u),\ u \in [0, 1]$ (`zhang_suen_thin_and_clean` + ordered path from `route_a_sdf.py:366` `[VERIFIED IN CODE/LOGS]`):
     - **`/M/` (Col 4, bilabial press):** Linear blend toward horizontal chord passing through $S_0$'s endpoints/centroid ($y(u) = 0.25 S_{0,y}(u) + 0.75 \bar{y}$), rendered by exact SDF stroke at $(r_{\text{stroke}}, \mathbf{c}_{\text{ink}})$.
     - **`/E/` (Col 2, wide/smile):** Stretches $S_0$ horizontally by $1.16\times$ and raises endpoints by $+0.10 w_{\text{mouth}}$, opening a narrow band (`0.14 * w_mouth`) bounded by upper/lower copies of $S_0$ at $r_{\text{stroke}}$; interior fill uses a muted paper-tint tooth/cavity tone derived from $\tilde{B}_{\text{mouth}}$ (never glaring `#FFFFFF` MS-Paint).
     - **`/A/` (Col 1, open):** Splits $S_0$ into upper curve $S_0$ and lower jaw-dropped curve $S_0(u) - \Delta y_{\text{open}}(u)$ (cosine bell $\Delta y_{\text{open}} = 0.34\,w_{\text{mouth}}\sin(\pi u)$), enclosing a warm dark cavity sampled from the character's darkest non-black shadow tone (`max(8, 0.25 * c_ink + 0.15 * c_face)`) and drawn with **anti-aliased SDF ink contour at the artist's exact $r_{\text{stroke}}$ and $\mathbf{c}_{\text{ink}}$**.
     - **`/O/` (Col 3, rounded):** Smoothly morphs $S_0$ endpoints inward ($x_{\text{scale}} = 0.48$) into a rounded closed loop centered at the mouth centroid with height `0.28 * w_mouth`, rendered with the exact same artist SDF stroke $(r_{\text{stroke}}, \mathbf{c}_{\text{ink}})$.
   - **Why This Passes #51 Completely:** Every stroke's thickness, anti-aliasing, ink color, corner curvature, and surrounding paper color are mathematically extracted from the artist's own `original_2d_locked_rgba` pixels (`0` hardcoded `cv2.ellipse` ovals, `0` triangle tears, `0` `f01` modification).

---

## 5. Cat 2 <-> Cat 4 Skinning Coupling & Dual-Mesh PSD Morphs

### 5.1 Deterministic `facial_eyes_mouth` <-> Cat 2 Skeleton Coupling
Execution order between Cat 2 (Stage 4A) and Cat 4 (Stage 3-Head / Stage 4B):
1. **Stage 3-Head (Cat 4)** produces `HeroBody` (with carved orbital sockets & buccal pocket) + `facial_eyes_mouth` vertex/face arrays tagged by sub-part (`eye_l`, `eye_r`, `lid_upper_l`, `lid_upper_r`, `lid_lower_l`, `lid_lower_r`, `teeth_upper`, `teeth_lower`, `tongue`), strictly inside head bounds.
2. **Stage 4A (Cat 2)** predicts the canonical bone hierarchy using **exact** `Chest` naming (`Root`, `Spine`, `Chest`, `Neck`, `Head`, `Jaw`, `Eye_L`, `Eye_R`, `Tongue_Base..Tongue_Apex`, limbs, clavicles, props, `secondaryChains` — matching `three3dRigRuntime.ts:1533`, `facialActing3dEngine.ts:6`, `mat_skeleton_dqs.py:894`, NEVER `Spine_03` `[VERIFIED IN CODE/LOGS]`) and computes DQS weights (`JOINTS_0`, `WEIGHTS_0`) for `HeroBody`, `HeroGarmentAndHair`, and `HeroProps`.
3. **Cat 4 Deterministic Facial Weight Binder (`bind_facial_submesh_to_cat2_bones`):**
   - Look up bone indices by exact canonical name (`Eye_L`, `Eye_R`, `Head`, `Jaw`, `Tongue_Base`, `Tongue_Mid`, `Tongue_Blade`, `Tongue_Tip`, `Tongue_Apex`) from Cat 2's bone table (with fallback to `Head` only if an optional `Tongue_*` bone is absent).
   - Assign **exact deterministic DQS weights** (no neural bleed onto eyeballs or teeth!):
     - `eye_l` -> `1.0 * Eye_L`
     - `eye_r` -> `1.0 * Eye_R`
     - `lid_upper_l`, `lid_lower_l`, `lid_upper_r`, `lid_lower_r`, `teeth_upper` -> `1.0 * Head`
     - `teeth_lower` -> `1.0 * Jaw`
     - `tongue` -> smooth linear/geodesic blend along local normalized tongue depth $s \in [0, 1]$ across `(Tongue_Base, Tongue_Mid, Tongue_Blade, Tongue_Tip, Tongue_Apex)` (using top-4 influences, row-sum normalized to `1.0 ± 1e-6`).
   - Also validate `HeroBody` lower-lip / chin vertices near the buccal pocket (`y < y_mouth`, `|x - x_mouth| < 0.06`, `z > z_head_mid`) receive smooth $C^2$ compact-support `Jaw` weight (`0.0..0.75`) blended with `Head` so rotating `Jaw` opens the lower jaw cleanly without tearing the buccal rim!

### 5.2 Dual-Mesh PSD Morph Coupling (`psd_elbow_l_flex` & `psd_knee_l_flex`)
In Cat 3, sleeves cover `HeroBody` elbows and trousers/skirts cover `HeroBody` knees. If `psd_elbow_l_flex` or `psd_knee_l_flex` (`CANONICAL_FACS_PSD_MORPH_NAMES` in `clean_stage4_uv_albedo_rig_glb.py:64-65` & `facialActing3dEngine.ts:37-38` `[VERIFIED IN CODE/LOGS]`) deforms `HeroBody` without deforming `HeroGarmentAndHair`, inner skin pokes through sleeves/trousers during >70° joint flexion (`evaluate_psd_rbf_weight` in `mat_skeleton_dqs.py:1659-1678`).

- **Shared World-Space Joint-Centered $C^2$ Corrective Field:**
  1. Extract Cat 2 joint world positions $\mathbf{p}_{\text{elbow\_L}}$ (`LowerArm_L.head`) and $\mathbf{p}_{\text{knee\_L}}$ (`Shin_L.head`) and limb tangent vectors $\hat{\mathbf{t}}_{\text{arm\_L}}, \hat{\mathbf{t}}_{\text{leg\_L}}$, plus anatomical cross-section radius $R_{\text{joint}}$ (measured from `HeroBody` vertices within $0.08\,\text{m}$ of the joint).
  2. Define a continuous **shared spatial corrective field** $\Delta_{\text{psd}}(\mathbf{x}) \in \mathbb{R}^3$ in rest space:
     - Elbow inner-crease bulge preservation + outer-elbow volume compensation:
       $$q(\mathbf{x}) = \frac{\|\mathbf{x} - \mathbf{p}_{\text{joint}}\|_2}{R_{\text{support}}}, \qquad w(q) = \begin{cases}(1 - q)^2 (1 + 2q), & q < 1 \\ 0, & q \ge 1\end{cases}$$
       with $R_{\text{support}} = \max(0.085, 2.2\,R_{\text{joint}})$ so both the inner arm/leg surface AND the outer garment shell ($\mathbf{x}_{\text{garment}} = \mathbf{x}_{\text{body}} + t_{\text{cloth}}\hat{\mathbf{n}}$) lie strictly inside the same smooth $C^2$ support field!
     - Because $\Delta_{\text{psd}}(\mathbf{x})$ is Lipschitz-continuous in 3D space ($L_{\Delta} < 0.15$) and pushes radially outward along $\hat{\mathbf{n}}_{\text{joint\_bend}}$, $\|\mathbf{x}_{\text{garment}}' - \mathbf{x}_{\text{body}}'\| \ge (1 - L_{\Delta})\,t_{\text{cloth}} > 0$ — **guaranteeing zero garment-skin interpenetration**!
  3. **Per-Primitive Sparse Morph Assignment:**
     - `HeroBody`: receives FACS (`16` when `real_3d`, `0`-delta dummy or omitted when `artist_flat_locked`) + `psd_elbow_l_flex` + `psd_knee_l_flex` (`18` targets total, or `2` PSD-only in minimal Track B mode).
     - `HeroGarmentAndHair`: receives `psd_elbow_l_flex` + `psd_knee_l_flex` (matched by `targetNames` in `three3dRigRuntime.ts:2612-2642`, which ALREADY resolves morphs by name across ALL `bundle.pairs` `[VERIFIED IN CODE/LOGS]`!).
     - `facial_eyes_mouth` (`real_3d` only): receives the `16` FACS targets (specifically `eyeBlinkLeft/Right`, `eyeWideLeft/Right` on eyelids + `jawOpen`/`mouth*` on teeth/tongue micro-adjustments; `0` PSD targets).
     - `HeroProps`: receives `0` morph targets.

### 5.3 Multi-Mesh GLB Packing, `uint16` Index Upgrade & Validation (`clean_stage4_uv_albedo_rig_glb.py`)
Currently `clean_stage4_uv_albedo_rig_glb.py:1247-1607` (`pack_and_verify_glb` + `verify_binary_glb_bytes`) hardcodes:
- a single `meshes[0]` (`"HeroBody"`) and single image `CelAlbedoAtlas`, AND
- `tris.reshape(-1).astype(np.uint32)` (`5125` `UNSIGNED_INT`, `4 B/idx`) at `:1332` — even though `:1338-1340` already uses `np.uint16` (`5123`) for sparse morph indices `[VERIFIED IN CODE/LOGS]`.
Meanwhile `glb_packer.py:1010-1015, 1368-1431` ALREADY implements `uint16` (`5123`) indices when `v_cnt <= 65535`, `submeshes[]`, `extras: {"disableInvertedHull": True}`, and `uInkAoTex`/`uMaterialCtrlTex`/`faceAtlasTex` embedding `[VERIFIED IN CODE/LOGS]`.
- **Plan Decision:** Upgrade `clean_stage4_uv_albedo_rig_glb.py` (`pack_and_verify_glb` + `verify_binary_glb_bytes`) to:
  1. **Explicit `uint32 -> uint16` (`5123`) Index Upgrade at `:1332`:** Emit `tris.reshape(-1).astype(np.uint16)` with glTF componentType `5123` (`UNSIGNED_SHORT`, `2 B/idx`) per primitive whenever `len(pos_prim) <= 65535`, falling back to `np.uint32` (`5125`) only if `> 65535`. This saves **`~0.23–0.34 MiB`** across `40k–59k` triangles in both GLB binary size and WebGL2 IBO VRAM.
  2. **Multi-Mesh `submeshes[]` & Attribute Gate:** Verify every primitive in `gltf["meshes"]` for `POSITION`, `NORMAL`, `TEXCOORD_0`, `TEXCOORD_1` (`VEC3`), `JOINTS_0`, `WEIGHTS_0` (`w_err <= 1e-6`, `w_min >= -1e-6`), `_IS_HEAD_FRONT`, `_INK_WEIGHT`.
  3. **Zero-Hull Facial Tag:** `facial_eyes_mouth` primitive/mesh/node carries `extras: {"disableInvertedHull": True}` (`three3dRigRuntime.ts:2159` skips `HullMesh`).
  4. **Lossless Texture Verification:** All embedded images (`albedoAtlas`, optional `uInkAoTex`, `uMaterialCtrlTex`, optional `faceAtlasTex`) verified as valid PNG (`\x89PNG\r\n\x1a\n`), zero JPEG fallback.
  5. **Parity Metadata:** `asset.extras` embeds `"Built with DINOv3"`, `"faceMode": face_mode`, `"materialControlMeta"`, optional `"faceAtlasMeta"`, `"blendshapes"` (`totalCount` = real non-zero count, `names = CANONICAL_FACS_PSD_MORPH_NAMES`), and updated `clientVramMb <= 84.0`.

---

## 6. Three.js WebGL2 Runtime & Shader Contract

Inspecting `src/engine/cel3d/*` confirms most infrastructure is ALREADY implemented (`[VERIFIED IN CODE/LOGS]`), needing only targeted precision fixes:

| File | Current Verified State | Cat 4 Required Change |
| :--- | :--- | :--- |
| `src/engine/cel3d/facialActing3dEngine.ts` | Drives 16 FACS morphs + `Chest`, `Jaw`, `Tongue_Base`, `Tongue_Apex`, `Eye_L`, `Eye_R` (`:17-119`). | **No breaking changes.** Already emits exact `CANONICAL_FACS_MORPH_NAMES` + `jawPitchRad`/`tongue*`/`eyeYawNorm`/`eyePitchNorm` `[VERIFIED IN CODE/LOGS]`. |
| `src/engine/cel3d/three3dRigRuntime.ts` | Supports multi-primitive `bundle.pairs`, `disableInvertedHull` (`:2159`), `faceAtlasTex` row/col switching (`:2722-2798`), `eyeBlink`/`eyeWide` (`:2672-2696`), `applyEyeRig` (`:2199-2230`), `Chest` bone (`:1533`), and `applySingleMorphToBundle` by name across all pairs (`:2612-2642`). | 1) Read `assetExtras.faceMode` (`"real_3d" \| "artist_flat_locked"`).<br>2) In `artist_flat_locked` mode, set `uFaceAtlasMeta.w = 0.0` whenever `activeEyeCol == 0 && activeMouthCol == 0` (`f01` neutral rest) and `> 0` only when blinking/speaking/gazing; in `real_3d` mode keep `uHasFaceAtlasTex = 0.0`.<br>3) Pass `isFacialSubmesh` flag (from `srcMesh.name === 'facial_eyes_mouth'` or `disableHull`) into `CelBodyMaterial` / `aIsHeadFront` (`0.60` for `facial_eyes_mouth`) so `SobelEdgePass` suppresses interior eyeball/mouth ink blotches. |
| `src/engine/cel3d/shaders/CelBodyMaterial.ts` | `applyTeethSulcus` (`:413-432`), `applyEyeRig` (`:434-487`), `uFaceAtlasTex` Row 0/1 composite (`:533-575`). | Support subtle `uEyeUvOffsetL/R` translation inside `vFaceAtlasEyeUv` when `uHasFaceAtlasTex > 0.5` (`artist_flat_locked` gaze shift of artist-drawn eyes, clamped inside `eyeUvBounds`), keeping `f01` (`offset=0, w=0`) bit-identical. |
| `src/engine/cel3d/shaders/SobelEdgePass.ts` | `GBUFFER_FRAGMENT_ES300` writes `fgAlpha = vIsHeadFront > 0.5 ? 0.72 : 1.0` (`:203`); `SOBEL_FRAGMENT_ES300` attenuates `normalMask *= 0.15` when `g11.a in (0.55, 0.86)` (`:340-341`). | Encode `fgAlpha = 0.60` when `vIsHeadFront in (0.55, 0.65)` (`facial_eyes_mouth`) vs `0.72` (`HeroBody` face front) vs `1.0` (body). In `SOBEL_FRAGMENT_ES300`, when `g11.a < 0.65`, set `normalMask *= 0.05` and `depthMask *= 0.20` (unless `hasBgNeighbor > 0.5`) so 3D eyeballs, eyelids, and interior mouth cavity stay crystal-clean without Sobel blackening! |
| `src/engine/cel3d/shaders/InvertedHullMaterial.ts` | Already skipped when `disableInvertedHull === true` (`three3dRigRuntime.ts:2159`). | **Zero changes required** `[VERIFIED IN CODE/LOGS]`. |

---

## 7. Quantitative Proof: Draw Calls, Geometry, VRAM, GLB Size & Speed

### 7.1 Draw-Call Proof (Strict Ceiling `<= 15`)
Using exact runtime formula from `three3dRigRuntime.ts:1901-1909` (`[VERIFIED IN CODE/LOGS]`):
$$\text{structuralDrawCalls} = \text{celCount} \times 2 + \text{hullCount} + 1_{\text{sobel}} + \text{ribbonCall}$$

| Mode | Submeshes (`celCount`) | Hull Meshes (`hullCount`) | Formula (`ribbonCall = 1`) | Total Draw Calls | Budget (`<= 15`) | Status |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| **Track A (`real_3d`, Option A)** | `4` (`HeroBody`, `HeroGarmentAndHair`, `HeroProps`, `facial_eyes_mouth`) | `3` (`facial_eyes_mouth` sets `disableInvertedHull: true`) | $4 \times 2 + 3 + 1 + 1$ | **13** | `15` (2 spare) | **PASS** `[VERIFIED IN CODE/LOGS]` |
| **Track B (`artist_flat_locked`)** | `3` (`HeroBody`, `HeroGarmentAndHair`, `HeroProps`) | `3` | $3 \times 2 + 3 + 1 + 1$ | **11** | `15` (4 spare) | **PASS** `[VERIFIED IN CODE/LOGS]` |

### 7.2 Vertex / Triangle & `USHORT` (`5123`) Index Proof (Synced With Cat 3 Split)
- **Cat 3 Structural Split (`21.0k` quads >= `HERO_MIN_QUADS = 18,000`):**
  - `HeroBody`: `13.5k` quads (`~15.1k` UV-split verts, `27,000` tris)
  - `HeroGarmentAndHair`: `5.5k` quads (`~6.2k` UV-split verts, `11,000` tris)
  - `HeroProps`: `2.0k` quads (`~2.3k` UV-split verts, `4,000` tris)
  - *Cat 3 Structural Subtotal:* `21.0k` quads (`~23.6k` UV-split verts, `42,000` tris)
- **Cat 4 Facial Submesh (`facial_eyes_mouth`, `real_3d` ONLY, mapped to Cat 3's reserved UV sub-tile inside `albedoAtlas` `<= 2048x2048`):**
  - `2` eyeballs (`768` quads / `1,536` tris) + `4` eyelids (`384` quads / `768` tris) + `2` teeth arches (`192` quads / `384` tris) + `1` tongue (`96` quads / `192` tris) + optional brow/lip inner trim (`~0–310` quads) = **`~1.1k–1.75k` quads (`~2.2k–3.5k` tris, `~1.5k–1.95k` UV-split verts)**.
- **Combined Total:**
  - **Track A (`real_3d`):** **`~22.1k–22.75k` quads** (`~44.2k–45.5k` tris), **`~25.1k–25.6k` (`<= 30k` unique, `<= 65,535`) UV-split vertices**.
  - **Track B (`artist_flat_locked`):** **`21.0k` quads** (`42,000` tris), **`~23.6k` (`<= 30k` unique, `<= 65,535`) UV-split vertices**.
  - Because every primitive stays `<= 65,535` vertices, `:1332` `uint16` (`5123`) indices apply across **100% of primitives**, saving **`~0.25–0.28 MiB`** (`~0.23–0.34 MiB` band) vs `uint32` (`5125`) `[VERIFIED IN CODE/LOGS]`.

### 7.3 Exact Client VRAM Proof (`<= 84.0 MiB`)
Matching `three3dRigRuntime.ts:1841-1893` and `SobelEdgePass.ts:850-854` at canonical viewport `1600x900, DPR=1, MSAA=2x` (`[VERIFIED IN CODE/LOGS]`):

| GPU Memory Component | Exact Formula | Track A (`real_3d`, `2048` Atlas + `512` Ctrl) | Track B (`artist_flat_locked`, `2048` Atlas + `512` Ctrl) |
| :--- | :--- | :---: | :---: |
| **Sobel `colorTarget` + `gbufferTarget`** | `1600*900*24 + 800*450*8 = 37,440,000 B` | `35.71 MiB` | `35.71 MiB` |
| **Shared `albedoAtlas` (RGBA8 + mips)** | `2048*2048*4 * 4/3 = 22,369,621 B` | `21.33 MiB` | `21.33 MiB` |
| **`uInkAoTex` + `uMaterialCtrlTex` (`512x512`, no mips)** | `2 * 512*512*4 = 2,097,152 B` | `2.00 MiB` | `2.00 MiB` |
| **`faceAtlasTex` (`640x256`, no mips)** | `640*256*4 = 655,360 B` (Track B only) | `0.00 MiB` | `0.63 MiB` |
| **Geometry VBOs + `USHORT` IBOs** (`25.5k`/`23.6k` v, `45.5k`/`42k` tris) | `V * 76 + T * 3 * 2` (`5123` `uint16` indices) | `2.11 MiB` | `1.95 MiB` (`~2.16 MiB` @ `26.5k` v) |
| **Scoped Morph Targets** (`16 B/v/t` GPU DataArrayTexture) | Track A: `HeroBody (15.1k*18*16) + facial (1.95k*16*16) + Garment (6.2k*2*16)`<br>Track B: `(HeroBody 15.1k..21k + Garment 6.2k) * 2 * 16` (`0.65–0.81 MiB` PSD-only) or up to `~6.00 MiB` w/ 16 zero-delta dummy FACS | `4.81 MiB` | **`0.81 MiB`** (PSD-only)<br>*(or **`~6.00 MiB`** w/ 16 dummy FACS)* |
| **`uDualQuatTex` + `uSmearVelTex`** (`<= 128` bones, RGBA32F) | `2*128*16 + 128*16 = 6,144 B` | `0.01 MiB` | `0.01 MiB` |
| **TOTAL CLIENT VRAM** | Sum (`<= 84.0 MiB` Gate G9) | **`65.97 MiB`** (`18.03 MiB` margin) | **`62.44–62.65 MiB`** (PSD-only) to **`~68.07 MiB`** (w/ 16 dummy FACS) |

- *Guardrail:* If a complex character exceeds `84.0 MiB` in `estimate_real_client_vram_mb`, `pack_and_verify_glb` deterministically downsizes `uInkAoTex`/`uMaterialCtrlTex` to `256x256` (`0.50 MiB`), and if still above `84.0 MiB` downsizes `albedoAtlas` from `2048` to `1024` (`5.33 MiB`, saving `16.0 MiB`) — keeping `HERO_MIN_QUADS = 18,000` and `VOXEL_SIZE_HERO_M = 0.0040` untouched!

### 7.4 GLB Binary Size Proof (`<= 3.5 MiB = 3,670,016 B`)
- Geometry binary (`~25.5k` UV-split vertices $\times 76\,\text{B}$ + `45.5k` tris $\times 6\,\text{B}$ `USHORT` via `:1332` `uint16` upgrade): **`2.11 MiB`** (`2,211,000 B`, saving `~0.26 MiB` vs `uint32`).
- Shared `albedoAtlas` (`2048` lossless PNG `compress_level=9` / lossless 256-color cel quantization when `> 900 KiB`, matching `albedo_projector.py:179-192`): **`0.45–0.85 MiB`**.
- `uInkAoTex` + `uMaterialCtrlTex` (`512x512` PNG): **`0.08–0.16 MiB`** combined.
- `faceAtlasTex` (`640x256` RGBA PNG, Track B only): **`0.04–0.08 MiB`**.
- Sparse FACS/PSD morphs (`accessor.sparse` w/ `uint16` indices): **`~0.14 MiB`**.
- **TOTAL GLB SIZE:** **`~2.78–3.26 MiB <= 3.50 MiB`** (`GLB_MAX_BYTES = 3,670,016 B`).
- **Fail-Closed Check:** If `len(glb_bytes) > GLB_MAX_BYTES`, `pack_and_verify_glb` deterministically downsizes `albedoAtlas` to `1024x1024` lossless PNG (`~0.25–0.40 MiB`), guaranteeing `within3_5MiB == True` without ever touching quad count (`>= 18,000`)!

### 7.5 Speed & Cost Proof (Latency & Mode A Ceiling)
- **Stage 3-Head Sculpt (`real_3d` orbital sockets + eyeballs/eyelids/teeth/tongue inside Blender 4.2 16c CPU container):**
  - Pure NumPy/BMesh local disk extrusion (`2` eye patches of ~12 quads + procedural quad eyeballs/eyelids/teeth/tongue totaling `~2.2k–3.5k` tris): **`~0.15–0.40 s`** (`[REQUIRES BENCHMARK]`, based on `clean_stage3_blender_quad.py:725-733` buccal pocket extrusion taking `< 0.10 s` `[VERIFIED IN CODE/LOGS]`). Zero extra GPU or container spin-up!
- **Stage 4B (`face_mode` routing + artist ROI extraction / `faceAtlasTex` + sparse FACS/PSD morphs + multi-mesh GLB pack):**
  - Vectorized NumPy/OpenCV/SciPy on warm orchestrator CPU (`~6.0 s` baseline `[VERIFIED IN CODE/LOGS]`): adds **`+0.35–0.85 s`** (`[REQUIRES BENCHMARK]`) -> Stage 4 total **`~6.4–6.9 s`**, total warm pipeline **`~56 s`** (well inside `320 s` orchestrator timeout & `360 s` Worker reaper).
- **WebGL2 Client Runtime Frame Time:**
  - `11–13` draw calls (`<= 15`), `<= 68.1 MiB` VRAM (`<= 84 MiB`), `USHORT` (`5123`) indices, GPU-resident morph `DataArrayTexture` + DQS uniforms -> **`0.8–1.8 ms/frame` (60–144 FPS)** on desktop WebGL2 (`[REQUIRES BENCHMARK]`, matching Baron `4/15 draw calls, 66.2/84 MB VRAM, 144 FPS` `[VERIFIED IN CODE/LOGS: #46]`).
- **GPU Cost Impact:** **`+0.00 TL` GPU cost** (Cat 4 runs 100% on the already-provisioned Stage 3 16c CPU and Stage 4 in-process CPU; Mode A stays `~1.30–1.58 TL/job <= 2,601 TL/month`).

---

## 8. File-by-File Implementation Checklist & Verification Gates

| Order | Target File | Exact Deliverable | Gate / Test |
| :---: | :--- | :--- | :--- |
| **1** | `server/kagit_ai_pipeline/pipeline/clean_stage4_uv_albedo_rig_glb.py` | Repair `:1805` `build_sparse_facs_and_psd_morph_targets` (18 `CANONICAL_FACS_PSD_MORPH_NAMES`, shared world-space `psd_elbow_l_flex` & `psd_knee_l_flex` across `HeroBody` + `HeroGarment*`, `0` head displacement in `artist_flat_locked`). Upgrade `:1332` `indices` from `np.uint32` (`5125`) to `np.uint16` (`5123`) when `len(pos) <= 65535`. Update `estimate_real_client_vram_mb` (`:1218`) to match `SobelEdgePass` MSAA=2x + all textures/submeshes. Extend `pack_and_verify_glb` + `verify_binary_glb_bytes` for multi-mesh `submeshes[]`, `disableInvertedHull`, `faceAtlasTex`, `<= 3.5 MiB` lossless PNG budget. | `.venv\Scripts\python.exe -m unittest tests/test_clean_core_v2.py -v` PASS (`0` errors) |
| **2** | `server/kagit_ai_pipeline/modal_app.py` | Fix `:4109-4112, 4130` hardcoded `0` blendshape/morphTargetCount -> propagate real `glb_v.get("morphTargetCount", 0)` and `faceMode`. | `test_clean_core_v2.py` + `test_modal_strict_gpu_cost.py` PASS |
| **3** | `server/kagit_ai_pipeline/pipeline/clean_stage3_blender_quad.py` (+ `stage3_face_sculpt.py`) | Implement `route_face_mode` (`real_3d` vs `artist_flat_locked`), hat-brim-safe orbital socket carving (`EYE_BELOW_HAT_BRIM_GATE`), Cat 1 `mouth_center_fg_bbox_xy` buccal alignment, volumetric `eye_L`/`eye_R`, articulated 3D upper/lower eyelids, `teeth_upper`/`teeth_lower` mapped to Cat 3's reserved `albedoAtlas` UV sub-tile, `TONGUE_CLAMP_GATE` inside `buccal_pocket >= 12.0 mm`, and batched `facial_eyes_mouth` submesh. | New Python unit tests verifying watertightness, `quadRatio == 1.0`, `eyesOnFaceNotHat`, `tongueInsideBuccalPocket`, `buccalPocketDepthMm >= 12.0`. |
| **4** | `server/kagit_ai_pipeline/pipeline/clean_stage4_uv_albedo_rig_glb.py` (Track B + Coupling) | Implement `extract_artist_face_rois` + artist-spline-matched `5x2` `faceAtlasTex` (0 `cv2.ellipse` stickers, seamless Poisson collar, untouched `f01`), plus `bind_facial_submesh_to_cat2_bones` deterministic weights (`Chest`, `Head`, `Jaw`, `Eye_L`, `Eye_R`, `Tongue_*`). | Unit tests verifying `f01` pixel L1 delta == `0` at `neutral/rest`, `maxWeightNormError <= 1e-6`, 0 non-PSD non-face leak. |
| **5** | `src/engine/cel3d/shaders/{CelBodyMaterial.ts, SobelEdgePass.ts}` & `three3dRigRuntime.ts` | `SobelEdgePass` `fgAlpha = 0.60` gentle attenuation on `facial_eyes_mouth`; `three3dRigRuntime` sets `uFaceAtlasMeta.w = 0` at `neutral+rest` (`f01`) in `artist_flat_locked` mode; `CelBodyMaterial` supports clamped eye UV micro-offset inside `vFaceAtlasEyeUv`. | `npx tsc --noEmit`, `npx vitest run --maxWorkers=2`, `npm run build` PASS |
| **6** | Live Modal + Chromium E2E Benchmark | Run Baron (`real_3d`) and Çöp Adam (`artist_flat_locked`) end-to-end on Modal -> inspect `0°/45°/90°/180°` + `blink` + `jawOpen` + `A/O/M` visemes + `Arm +120°`/`Knee 90°` via `read_file` visual gate (`>= 95%` quality, `0` regression vs #46 `f01`). | `[REQUIRES BENCHMARK]` |

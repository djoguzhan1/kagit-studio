# 00. Disney / @hat_rigs Referans Kalitesinde 3D Karakter Rigging & WebGL2 Runtime Master Uygulama Planı (Master Implementation Plan)

**Belge Tanımı:** Nihai Master Uygulama Planı, 2.5D Kağıt Kukla Kodlarının Tamamen Devreden Çıkarılması (Decommissioning) Envanteri, Şablonsuz (Zero-Template) 3D Rig Pipeline Mimarisi, Three.js WebGL2 İstemci Motoru ve <= 3.000 TL/ay Bütçe Güvencesi  
**Belge ID:** `SPEC-RIG-DISNEY-3D-2026-PROD`  
**Sürüm:** `2.0.0-PROD`  
**Tarih:** 2026-12-13  
**Hedef Sistem:** `kagit-studio` (Production Web & Edge App)  
**Hedef Standart:** Disney / `@hat_rigs` Master Kalite Referansı (`ssstwitter.com_1797160529773.mp4`, 720×900 @ 24.0 fps)  
**Zorunlu Bütçe Tavanı:** **Toplam <= 3.000 TL / AY** (1.500 TL Sabit VPS + 550 - 920 TL Sunucusuz GPU + 185 TL Workers/Queues + 0 TL R2)  
**Temel İlke:** "Kalıp Yok" (Zero-Template / Sıfır İnsan/Hayvan Hazır Taban Meşi, %100 Dinamik Çizim İşleme)  
**Dürüst Başarım:** %78 – %85 @hat_rigs Algoritmik Parite; Three.js 3-Pass Unlit Cel & Inverted Hull Shader Kamuflesi ile %95–99 İzleyici Cel Algısı  

---

## 1. Bölüm: Yönetici Özeti ve Bağlayıcı Mimari İlkeler (Executive Summary & Non-Negotiable Architectural Principles)

### 1.1 Yönetici Özeti
Bu belge; `kagit-studio` projesini mevcut 2.5D düzlemsel kesme kağıt kukla (paper cutout), 2D ARAP (As-Rigid-As-Possible) meş deformasyonu, 2D dekal ve sahte-3D (faux-3D) altyapısından tamamen arındırarak, Disney / `@hat_rigs` seviyesinde 3D karakter üretimi, %100 quad retopoloji, 10 parmak biyomekanik artikülasyonu, su sızdırmaz 3D ağız içi (buccal pocket cavity), Dual-Quaternion Skinning (DQS) ve istemci tarafında gerçek zamanlı Three.js WebGL2 60 FPS cel animasyon motoruna geçiren kapsamlı dönüşüm planıdır.

### 1.2 Bağlayıcı Mimari İlkeler (Non-Negotiable Principles)

1. **"Kalıp Yok" (Zero-Template) Prensibi**:
   - Sistemde önceden modellenmiş, dondurulmuş veya taranmış insan (humanoid), canavar, hayvan veya nesne taban meşi (base mesh) KESİNLİKLE KULLANILMAZ.
   - Kullanıcının tuvale çizdiği varlık (çöp adam, asimetrik uzuvlu yaratık, 10 parmaklı çocuk veya pençeli canavar) sıfırdan, piksellerin morfolojik analizi, Signed Distance Field (SDF) hacim şişirme ve Medial Axis Transform (MAT) iskelet çıkarma yoluyla %100 dinamik ve insansız (zero human touch) üretilir.
   - Herhangi bir hazır 3D model giydirme (shrinkwrap/template fitting) girişimi **KRİTİK HATA (FATAL)** kabul edilir.

2. **Kesin Aylık Bütçe Tavanı (<= 3.000 TL / Ay)**:
   - Mevcut Sabit VPS Sunucusu (Hetzner 8 vCPU, 32GB RAM): **1.500 TL / ay**
   - Sunucusuz GPU Altyapısı (Modal.com / RunPod Serverless NVIDIA L4 pay-per-second): **550 – 920 TL / ay** (~$15 – $25)
   - Cloudflare Workers & Queues (Paid Worker Plan): **185 TL / ay** (~$5)
   - Cloudflare R2 Depolama (10 GB model arşivi, sıfır çıkış / zero-egress): **0 TL / ay**
   - **Toplam Gerçek Aylık Gider: 2.235 – 2.605 TL / ay**
   - **Yedek Akçe / Güvenlik Marjı: 395 – 765 TL / ay**
   - **KESİN ÜST SINIR: <= 3.000 TL / AY** (Karakter başı üretim maliyeti: **<= 1.0 TL / karakter**).

3. **Biyomekanik Kusursuzluk ve Sıfır Tolerans Başarısızlık Modları**:
   - **Yapışık Parmak / Eldiven El Yasağı ($D_{cleft} \ge 3.0\text{ mm}$)**: Bitişik parmaklar arasında nötr dinlenme pozunda en az $3.0\text{ mm}$ geometrik açıklık ve U-şekilli çift quad geçişi zorunludur.
   - **Şeker Paketi Ezilme Yasağı (Candy-Wrapper Collapse)**: Linear Blend Skinning (LBS) yerine Dual-Quaternion Skinning (DQS) ve $> 70^\circ$ bükülmelerde PSD (Pose Space Deformation) morph hedefleri işletilir.
   - **Düz Dekal Ağız Yasağı**: Ağız yüze yapıştırılmış 2D çıkartma olamaz; kafatasının içerisine doğru $25 - 35\text{ mm}$ derinleşen su sızdırmaz 3D prizmatik ağız cebi (buccal cavity), maksiller/mandibular diş arkları ve 4 segmentli dil içerir.
   - **Deformasyon Alanlarında %100 Quad**: Aktif eklem ve mimik bölgelerinde üçgen ve n-gon oranı kesinlikle %0'dır ($Q_{deform} = 1.0$).

4. **İstemci Three.js WebGL2 Çalışma Zamanı Standardı**:
   - Orta segment mobil cihazlarda (iPhone 11 / ARM Mali-G76) ve masaüstü tarayıcılarda kesintisiz **60 FPS**.
   - Karakter başına çizim çağrısı: $\le 15$ Draw Calls.
   - Karakter başına tepe bellek (VRAM): $\le 120\text{ MB}$.

---

## 2. Bölüm: Eski 2.5D Kağıt Kukla Sisteminin Eksiksiz Devreden Çıkarılması (Decommissioning Inventory)

Bu bölüm; `src/engine/`, `src/components/`, `worker/index.js`, `server/kagit_ai_pipeline/` ve `vite.config.ts` altındaki tüm 2.5D, kağıt kukla, ARAP ve sahte-3D bileşenlerini, sembollerini ve bağımlılıklarını tek tek listeler.

### 2.1 Dosya ve Sembol Bazlı Decommissioning Tablosu

| Dosya Yolu | Eski İşlevi ve Doğası | Kaldırılacak / Değiştirilecek Semboller | Hedef / Yeni Mimari Karşılığı |
|---|---|---|---|
| `src/engine/puppetEngine.ts` | 2.5D düzlemsel kukla motoru; 2D kemik transformları, parça dilimleme, z-sıralama. | `PuppetRig`, `PuppetPart`, `PuppetKeyframe`, `PartTransform`, `IDENTITY_TRANSFORM`, `wouldCreateBoneCycle`, `interpolatePuppetRigAtTime`, `renderPuppetPart`, `applyPuppetPhysics`, `slicePuppetPartFromImage` | **TAMAMEN KALDIRILACAK**. Yerine GLB tabanlı 3D iskelet motoru `src/engine/three3dRigRuntime.ts` geçecek. |
| `src/engine/arapSolver.ts` | RCM ve Skyline Cholesky kullanan 2D As-Rigid-As-Possible yerel-global meş deformasyon çözücüsü. | `PIN_PENALTY_LAMBDA`, `MAX_ARAP_SYSTEM_CACHE_ENTRIES`, `ArapCacheStats`, `solveGeodesicArapMesh`, `buildArapSystem`, `solveJenningsSkylineCholesky`, `rcmReorder` | **TAMAMEN KALDIRILACAK**. 2D ARAP meş deformasyonu yerine GPU vertex shader'da çalışan 3D DQS + 3D IK çözücüsü kullanılacak. |
| `src/engine/meshWarpEngine.ts` | 2D meş iğneleme (pinning), barisentrik bağlama, 2D hazır animasyonlar (`breathe`, `bounce`). | `MeshWarpRig`, `MeshPin`, `MeshFrameOffsets`, `MeshPresetId`, `PinTemplateId`, `createAnatomyMeshPins`, `generateMeshPresetFrames`, `getMeshStageLayout`, `solveGeodesicArapMesh` çağrıları | **TAMAMEN KALDIRILACAK**. Animasyonlar 3D iskelet eğrileri ve Three.js `AnimationMixer` ile yönetilecek. |
| `src/engine/pinLayoutUtils.ts` | 2D iğne koordinat hesaplaması, 2D üçgen barisentrik bağlama. | `analyzePinTriangleAttachments`, `regularizeMultiPinTargetsInPlace`, `resolveMeshIntrinsicMetricDims`, `sanitizePinCoord01`, `MultiPinTriangleGroup`, `PinTriangleAttachment` | **TAMAMEN KALDIRILACAK**. |
| `src/engine/conformingMeshEngine.ts` | 2D kısıtlı Delaunay (CDT) meş oluşturucu, mürekkep yarığı izolasyonu, 21 kemikli 2D iskelet, soket doku yaması. | `SKIN_BONE_COUNT` (21), `CREASE_JOINT_PAIRS`, `SkinBoneId`, `ConformingSkinnedMesh`, `buildStage1ConformingCdt`, `inpaintBehindLimbSocketsRGBA`, `SocketMiniAtlas`, `SocketSubPatch` | **TAMAMEN KALDIRILACAK**. Yerine Headless Blender tarafından üretilen manifold %100 quad GLB meşi ve MAT 3D iskeleti geçecek. |
| `src/engine/stage1CdtEngine.ts` | 2D raster silueti üzerinde 2D Delaunay üçgenlemesi ve Steiner noktası ekleme. | `buildStage1ConformingCdt`, `Stage1CdtMeshOutput`, 2D ear clipping, Steiner kenar bölme | **TAMAMEN KALDIRILACAK**. Yerine sunucusuz Headless Blender 4.x Quad Remesher geçecek. |
| `src/engine/socketInpaint.ts` | 2.5D üst üste binen uzuv yamalarının (omuz, kalça) arkasını doldurmak için 2D soket inpainting. | `inpaintBehindLimbSocketsRGBA`, `SocketMiniAtlas`, `SocketSubPatch` | **TAMAMEN KALDIRILACAK**. Gerçek 3D manifold geometrilerde eklemlerin arkası tam hacimli geometri olduğundan 2D soket yamasına ihtiyaç yoktur. |
| `src/engine/eyeLayerInpaint.ts` | 2D göz çukuru inpainting ve 2.5D göz kapağı perdesi atlası. | `buildEyeInpaintAndFaceAuxAtlas`, `FaceAuxAtlasData` | **TAMAMEN KALDIRILACAK**. Yerine parametrik 3D göz küreleri ve 3D FACS göz kapağı blendshape hedefleri geçecek. |
| `src/engine/faceDecomposition.ts` | 2D düzlemsel yüz hatları ayrıştırması ve 2.5D arketip profilleme. | `buildFacialArchetypeProfileRGBA`, `planFaceTopologyForStage1` | **TAMAMEN KALDIRILACAK**. Yerine 3D kafa yüzeyi ve su sızdırmaz 3D ağız boşluğu geometrisi geçecek. |
| `src/engine/unifiedBarrierSkinWeights.ts` | 21 kemikli 2D düzlemsel üçgenler üzerinde bariyer farkındalıklı cilt ağırlıklandırması. | `computeUnifiedBarrierSkinWeights`, `RigidAccessoryAttachment` | **TAMAMEN KALDIRILACAK**. Yerine 3D biharmonic bounded heat map / Blender otomatik ağırlıklandırma geçecek. |
| `src/engine/skeletonSkinEngine.ts` | 2D iskelet, kırpılmış tembel uzuv yamaları (`blitCroppedPartFromFullSourceRect`), 2D TwoBoneIK. | `LimbPartId`, `TwoBoneIKSolution`, `CroppedLimbPatch`, `blitCroppedPartFromFullSourceRect`, `buildRiggedCharacterPackAsync`, `sampleCroppedPartTexelXY` | **TAMAMEN KALDIRILACAK**. Yerine 3D kemik hiyerarşisi ve Three.js 3D IK çözücüleri geçecek. |
| `src/engine/dynamicZLayering.ts` | Karakter açısına (yaw) göre 2.5D uzuv z-sıralaması (kolun gövdenin önünde/arkasında çizilmesi). | `sortLimbsByYaw`, `evaluateZOrder25D` | **TAMAMEN KALDIRILACAK**. Gerçek 3D derinlik tamponu (`gl.DEPTH_TEST`) örtüşmeyi optik ve fiziksel olarak çözer. |
| `src/engine/kagit25dPipeline.ts` | 2.5D katmanlı kuklalar için ZIP arşivleme, çok düzlemli dışa/içe aktarma. | `DecomposedCharacterRig25D`, `DecomposedPart25D`, `DecomposedBackgroundSet25D`, `BackgroundPlane25D`, `CinemaLookId` | **TAMAMEN KALDIRILACAK**. Yerine standart 3D glTF/GLB paketleme boru hattı geçecek. |
| `src/engine/film25dEngine.ts` | 2.5D aktör izleri ve `viewYawDeg` açı değişimine göre 2D sprite değiştirme motoru. | `evaluateUniversalCreatureMesh`, 2.5D aktör yörüngeleri, `viewYawDeg` sprite takası | 3D Sahne Yönetmenine dönüştürülecek (`src/engine/film3dEngine.ts` / Three.js Scene Director). |
| `src/engine/worldSet25dEngine.ts` | Çok katmanlı düz kağıt kartlardan oluşan 2.5D paralaks sahne setleri. | `WorldSet25D`, `renderWorldSetLayers` | 3D stilize sahne ve Three.js 3D çevre ortamına dönüştürülecek. |
| `src/engine/turnaroundSlicer.ts` | 4 açılı (ön, 3/4, yan, arka) 2D sprite sayfası dilimleme ve sprite açısı değiştirme. | `splitMultiPoseSheetBlob`, `assignItemsToViewAngles`, `alignViewCanvasToReference` | 3D rekonstrüksiyon boru hattını besleyen 4 açılı referans paketleyiciye (`turnaroundPackager.ts`) dönüştürülecek. |
| `src/engine/viewRigBlender.ts` | Yaw açıları arasında 2D düzlemsel riglerin alfa harmanlaması (`renderMasterRigCharacter`). | `MasterRigRuntimeCache`, `renderMasterRigCharacter` | **TAMAMEN KALDIRILACAK**. Yerine Three.js 3D model eksen dönüşü geçecek. |
| `src/engine/webglSkinnedRenderer.ts` | 2D polar-shear CoR deformer kullanan özel WebGL2 (`#version 300 es`) düzlemsel renderer. | `renderConformingMeshAuto`, `VERT_GPU_SKIN_ES300_SRC`, `FRAG_MESH_ES300_SRC`, `packSceneOpticsBlock` | **TAMAMEN KALDIRILACAK**. Yerine Three.js WebGL2 çekirdeği ve özel Cel/Inverted Hull shader materyalleri geçecek. |
| `src/engine/dualQuatSkinning.ts` | 21 kemikli 2D düzlem için polar CoR skinning değerlendiricisi (adı yanıltıcıdır; 2D polar matematiktir). | `evaluatePolarCoRPoint2D`, `evaluateStage3UnifiedPoint2D`, `unwrapAngleNear` | Three.js vertex shader'ında çalışan gerçek 3D Dual-Quaternion Skinning (`threeDqsShader.ts`) ile değiştirilecek. |
| `src/engine/normalMapEngine.ts` | Düz 2D piksellerden Sobel yükseklik-normal haritası türetme. | `computeSobelNormalsRGBA` | **TAMAMEN KALDIRILACAK**. Gerçek 3D yüzey normalleri GLB geometrisinden okunacak ve `N_smooth` tamponuna aktarılacak. |
| `src/engine/cpuRasterizer.ts` | 2D düzlemsel üçgenler için yazılımsal işlemci rasterizer'ı. | `rasterizeTriangle2D` | **TAMAMEN KALDIRILACAK**. Modern cihazların tümü donanımsal WebGL2 desteklemektedir. |
| `src/engine/level1RelightingPass.ts` & `level2StylizationPass.ts` | 2.5D düzlemsel katmanlar için Kawase blur, kontak gölge ve sahte rim ışık geçişleri. | `createLevel1RelightingGraph`, `renderLevel1Pass1Actors`, `bindLevel2UboBlocks` | **TAMAMEN KALDIRILACAK**. Yerine Three.js post-processing (Sobel G-Buffer) ve 2 geçişli unlit cel materyalleri geçecek. |
| `src/components/puppet/PuppetStudio.tsx` | 2.5D kesme kağıt kukla stüdyosu (kement aracı, 2D kemik transformları, kare zaman çizelgesi). | `PuppetStudio` bileşeni, parça kesme araçları, kement aracı | **TAMAMEN KALDIRILACAK**. Yerine `Character3DStudio.tsx` (3D Karakter & Rig Stüdyosu) geçecek. |
| `src/components/puppet/MeshWarpStage.tsx` | 2D ARAP meş iğneleme sahnesi. | `MeshWarpStage` bileşeni, pin manipülasyon araçları | **TAMAMEN KALDIRILACAK**. |
| `src/components/paper/PaperCameraStudio.tsx` | Fiziksel kağıt yakalama ve ızgara dilimleyici (kağıt bebek parçaları üretimi). | `GRID_PRESETS` ile 2.5D kukla parçalama | 3D turnaround boru hattı için temiz tekil karakter çizimi yakalama aracına dönüştürülecek. |
| `src/components/desk/InstantAliveStage.tsx` | 2D ARAP ve 2D verlet ribbon ile kağıt çizimi titreterek canlandırma. | 2D ARAP çağrıları, `solveGeodesicArapMesh`, `renderConformingMeshAuto` | Three.js WebGL2 tabanlı, 3D rölanti animasyonu ve fizik simülasyonu içeren 3D Instant Alive sahnesine yükseltilecek. |
| `src/components/rig/CharacterMasterModal.tsx` | 2.5D 4 açılı sprite hizalama ve çok açılı 2D rig geçiş modalı. | 2D sprite hizalama butonları, 2D açı geçişleri | 3D Turnaround & Rig Denetim Modalı olarak yenilenecek (3D tel kafes, eklem eksenleri, fonem testi). |
| `src/store/useStudioStore.ts` | Eski 2.5D kukla ve meş rig durumunu tutan Zustand store. | `puppetExportOpen`, `setPuppetExportOpen`, `openSampleMeshPuppetDemo`, `upsertRig`, `upsertMeshRig`, `mode: 'puppet'` | `PuppetRig`/`MeshWarpRig` eylemleri silinecek; `mode: 'puppet'` modu `mode: 'rig'` veya `mode: 'character3d'` olarak adlandırılacak. |
| `src/types/studio.ts` | 2.5D kukla ve meş iğneleme tipleri. | `PuppetPart`, `PartTransform`, `PuppetKeyframe`, `PuppetRig`, `MeshPin`, `MeshWarpRig`, `MeshFrameOffsets` | Eski tipler silinecek; `Character3DModel`, `GLBModelMetadata`, `RigInspectionState` eklenecek. |
| `worker/index.js` | Cloudflare Worker 2.5D boost işleme ve eski promptlar. | `/api/boost/render` içindeki 2.5D reçete ayrıştırma, `/api/ai/direct-film` içindeki 2.5D prompt | 3D rig iş kuyruğu teslim (`/api/rig/submit`) ve durum sorgulama (`/api/rig/status`) uç noktalarına yükseltilecek. |
| `server/kagit_ai_pipeline/` | FastAPI sunucusundaki 2.5D amodal parçalayıcı ve arka plan dilimleyici. | `pipeline/character_decomposer.py`, `pipeline/background_slicer.py`, `/api/v1/decompose-character` | Eski Python scriptleri kaldırılacak; yeni 3D turnaround, SAM-2 cleft, Blender quad remesh ve MAT rigging scriptleri eklenecek. |
| `vite.config.ts` | Eski kukla ve meş parçalarını gruplayan Vite bundle konfigürasyonu. | `CHUNK_GROUPS['puppet-warp-core']`, `CHUNK_GROUPS['mesh-topology-core']`, `CHUNK_GROUPS['film-25d-core']` | Eski chunk grupları temizlenecek; `'three-webgl2-runtime'` ve `'rig-3d-character-core'` chunkları tanımlanacak. |

---

## 3. Bölüm: Uçtan Uca 3D Rigging Boru Hattı Mimarisi (End-to-End Pipeline Architecture)

```
[Kullanıcı Çizimi / Canvas] ──(PNG)──> [Cloudflare Worker] ──> [Cloudflare R2]
                                              │
                                              ▼ (Job Payload)
                                    [Cloudflare Queue]
                                              │
                                              ▼ (Trigger Webhook)
                                [Modal / RunPod Serverless GPU]
                                 (NVIDIA L4 - $0.38/saat)
                                              │
        ┌─────────────────────────────────────┼─────────────────────────────────────┐
        ▼ (1.5 sn)                            ▼ (6.0 sn)                            ▼ (4.0 sn)
  [Faz 3.1: Turnaround & SAM-2]         [Faz 3.3: Headless Blender]           [Faz 3.4: MAT İskeletleme]
  • 4 Açılı Projeksiyon (0, 45, 90, 180) • SDF Hacimsel Şişirme               • 3D Voronoi İskelet Çıkarma
  • SAM-2 Semantik Maske                • %100 Quad Remesh (Q_deform = 1.0)   • 39 Kemikli Tam El İskeleti
  • >= 3.0 mm U-Cleft Aşındırma         • 3D Buccal Pocket (Ağız Cebi)        • TMJ Çene & 4-Segment Dil
  • Sıfır Eldiven El Kalite Kapısı      • Langer Çizgisi Edge Loop Akışı      • DQS & PSD Ağırlıklandırma
        │                                     │                                     │
        └─────────────────────────────────────┼─────────────────────────────────────┘
                                              │
                                              ▼ (1.5 sn)
                                    [Faz 3.5: GLB Paketleme]
                                    • KHR_materials_unlit
                                    • N_smooth (TEXCOORD_1)
                                    • 64 FACS/PSD Blendshapes
                                              │
                                              ▼ (Upload to R2)
                                [İstemci Three.js WebGL2 Runtime]
                                 • 1D Basamak Kuantize Cel
                                 • 1.8px Inverted Hull Kontur
                                 • Sobel G-Buffer İç Çizgiler
                                 • 60 FPS Kesintisiz Oynatma
```

### Faz 3.1: Çok Açılı Turnaround Üretimi (Multi-Angle Turnaround Generation)
- **Girdi**: Kullanıcının tuvale çizdiği $720 \times 900$ (veya minimum $512 \times 512$) alfa kanallı 2D raster karakter çizimi.
- **İşlem Adımları**:
  1. Karakterin silueti, kütle merkezi ve zemin basma hattı saptanır.
  2. 4 adet kanonik ortografik açı üretilir:
     - **Ön Görünüm ($0^\circ$)**: Nötr A-duruşu; kollar $35^\circ$ yana açık, eller yelpaze gibi açık.
     - **3/4 Profil Görünümü ($45^\circ$)**: Burun çıkıntısı, çene hattı derinliği, göğüs ve sırt kavisleri.
     - **Yan Profil Görünümü ($90^\circ$)**: Omurga S-kavisi, baş-boyun eğimi, topuk-parmak ucu ayak derinliği.
     - **Arka Görünüm ($180^\circ$)**: Kürek kemiği kabartısı, omurga oluğu, bacak arka anatomisi.
  3. Yatay referans çizgileri (göz hizası, kalça eklem hattı, ayak bileği çizgisi) tüm açılarda $\pm 1\text{ px}$ toleransla kilitlenir.

### Faz 3.2: SAM-2 Semantik Segmentasyon ve Parmak Ayrımı ($k \ge 3.0\text{ mm}$ Kuralı)
- **Segment Anything Model 2 (SAM-2)**:
  - Karakter pikselleri semantik katmanlara ayrılır (`head`, `torso`, `arm_l`, `arm_r`, `hand_l`, `hand_r`, `leg_l`, `leg_r`, `foot_l`, `foot_r`).
- **Interdigital Cleft Ayrımı ($k \ge 3.0\text{ mm}$)**:
  - Karakterin el çiziminde parmaklar bitişik çizilmişse, sınır pikselleri ikili morfolojik aşındırma (binary morphological erosion) çekirdeği ile taranır.
  - Komşu parmak temas sınırları arasında en az $3.0\text{ mm}$ genişliğinde yapay kret açıklığı ($D_{cleft} \ge 3.0\text{ mm}$) açılır:
    $$D_{cleft} = \min_{i \neq j} \|\mathbf{p}_{i, commissure} - \mathbf{p}_{j, commissure}\| \ge 3.0\text{ mm}$$
  - Parmak diplerinde V-şekilli keskin birleşmeler yerine U-şekilli çift quad köprüsü kurulur.
- **Otomatikleştirilmiş "Eldiven El Yok" (Zero-Glued-Hand) Kalite Kontrol Kapısı**:
  - El maskesi üzerinde bağlı bileşen (connected component) ve eğrilik analizi çalıştırılır.
  - Eğer parmaklar arasında yapışma/kaynama (webbing / mitten hand) saptanırsa, sistem işlemi reddeder ve aşındırma yarıçapını $\Delta r = +1.5\text{ mm}$ artırarak otomatik yeniden deneme (retry) döngüsünü tetikler.

### Faz 3.3: Çok Açılı 3D Rekonstrüksiyon & Headless Blender 4.x %100 Quad Retopoloji
- **SDF Medial Surface Hacim Şişirme**:
  - Karakter silueti $\Omega$ üzerinden Signed Distance Field (SDF) hesaplanır:
    $$D(x, y) = \min_{(x', y') \in \partial \Omega} \|(x, y) - (x', y')\|$$
  - Orta yüzeyden dışa doğru hacim basılır:
    $$z(x, y) = \sqrt{\max(0, R^2(x, y) - D^2(x, y))}$$
  - $90^\circ$ yan profil derinliğiyle kalibre edilerek ham 3D hacim oluşturulur.
- **Headless Blender 4.x Python API (`blender -b -P auto_remesh.py`)**:
  - Ham SDF hacmi, başsız çalışan Blender 4.x üzerinde kusursuz manifold dörtgen kafese (quad mesh) dönüştürülür.
  - **Deformasyon Alanlarında %100 Quad Değişmezi ($Q_{deform} = 1.0$)**:
    * Yüz, dudak, göz çevresi, boyun, omuz, dirsek, bilek, parmaklar, kalça, diz ve ayak bileklerinde üçgen oranı kesinlikle %0, çokgen (n-gon) oranı kesinlikle %0'dır.
    * 3'lü ve 5'li sonlandırıcı kutuplar (poles) sadece deformasyona uğramayan kafatası tepesi gibi statik bölgelere itilir.
  - **Langer Kas Çizgileriyle Eşmerkezli Loop Akışı**:
    * **Orbicularis Oris (Dudaklar)**: Ağız stoma çizgisinden dışa doğru en az 5 kesintisiz konsantrik quad halka.
    * **Modiolus E-Kutbu**: Ağız köşelerinde tek bir 5'li kutup, stoma sınırından en az 1 quad loop dışarıda tamponlanır.
    * **Orbicularis Oculi (Gözler)**: Üst ve alt kapak arasında birebir (1:1) vertex eşleşmesi sunan en az 4 konsantrik halka (yırtılmasız kapanma).
    * **Nazolabiyal Kıvrım**: Burun kanadından çene altına kesintisiz topolojik kordon.
  - **Falanks Eklem Topolojisi**:
    * Dorsal (sırt) tarafı: 3-loop yayılma geometrisi (1 bükülme halkası + 2 gerilim halkası).
    * Volar (avuç) tarafı: 2-loop sıkışma yastığı (fat pad compression).

### Faz 3.4: Dinamik MAT N-Uzuv İskeleti ve Parametrik Su Sızdırmaz 3D Ağız Cebi
- **Medial Axis Transform (MAT) ile Dinamik İskelet Çıkarma**:
  - Meşin 3D Voronoi diyagramından iç iskelet eksenleri çıkarılır.
  - Uç ekstremitelerde 5 distal çıkıntı bulunursa otomatik olarak **39 kemikli tam el iskeleti** kurulur:
    * El başına 19 kemik: Başparmak (CMC, MCP, IP, Tip) + 4 Parmak (Metacarpal, MCP, PIP, DIP, Tip) + Bilek Kökü.
    * İki el toplamında 38 el kemiği + 2 bilek artikülasyonu.
    * Karakter 3 parmaklı veya pençeliyse kemik zinciri dinamik olarak $N$ parmağa adapte olur ("Kalıp Yok").
- **Parametrik Su Sızdırmaz 3D Ağız Cebi (Buccal Pocket Cavity)**:
  - Ağız çizgisi kafatasının içerisine doğru $25 - 35\text{ mm}$ prizmatik olarak ekstrüde edilir ve arka duvarda farenks ile su sızdırmaz (watertight) mühürlenir.
  - Parametrik maksiller (üst) ve mandibular (alt) diş arkları ve diş etleri oluşturulur.
  - Dil Geometrisi: 4 enine bükülme segmentine sahip, longitudinal median sulcus içeren, 5 kemikli Spline IK ribbon zinciriyle bükülen parametrik dil.
  - Temporomandibular Eklem (TMJ) Hareketi:
    * $0^\circ - 20^\circ$ rotasyon: Saf kondiler menteşe dönüşü.
    * $> 20^\circ$ rotasyon: Kondil başı aşağı ve öne kayar (anterior-inferior translasyon); çene doğal çizgi film esnekliğiyle öne uzanır.

### Faz 3.5: Dual-Quaternion Skinning (DQS) ve Pose Space Deformation (PSD)
- **Biharmonic Bounded Heat Map Ağırlıklandırması**:
  - Kemiklerden tepe noktalarına hacimsel ısı yayılımı ile skin ağırlıkları atanır.
  - Tepe noktası başına maksimum 4 kemik etkisi ($M \le 4$).
  - Kesin normalizasyon kuralı:
    $$\sum_{i=1}^4 w_i = 1.000000 \pm 10^{-6}$$
- **Dual Quaternion Skinning (DQS)**:
  - Dual kuaterniyon $\hat{\mathbf{q}} = \mathbf{q}_0 + \epsilon \mathbf{q}_\epsilon$ cebri ile dönüşümler birim kuaterniyon olarak enterpole edilir:
    $$\hat{\mathbf{b}} = \frac{\sum_{i=1}^4 w_i \hat{\mathbf{q}}_i}{\left\|\sum_{i=1}^4 w_i \hat{\mathbf{q}}_i\right\|}$$
  - $180^\circ$ eksenel bilek ve boyun burulmalarında dahi radyal kesit alanı kaybı sıfırdır ($\Delta r / r_0 < 0.02$). "Candy-wrapper" çöküşü matematiksel olarak imkansızdır.
- **Pose Space Deformation (PSD) Düzeltici Şekil Anahtarları**:
  - Eklem bükülme açısı $\theta > 70^\circ$ olduğunda devreye giren RBF (Radial Basis Function) tetikleyicileri ile eklem sırtında kemik çıkıntısı ve eklem altında et yastığı kabarması eklenir:
    $$\mathbf{v}_{final} = \mathbf{v}_{DQS} + \sum_k \phi_k(\theta) \cdot \Delta\mathbf{v}_k$$
- **GLB Formatında Paketleme**:
  - Geometri, iskelet, animasyon eğrileri, 64 adet FACS/PSD morph hedefi ve `TEXCOORD_1` kanalında pürüzsüzleştirilmiş normal haritası (`N_smooth`) tek bir optimize GLB dosyasında birleştirilir ve Cloudflare R2'ye yüklenir.

---

## 4. Bölüm: İstemci Three.js WebGL2 Çalışma Zamanı Mimarisi (Client Runtime Architecture)

```
[Three.js Scene Graph]
         │
         ├── Mesh: 3D Manifold Karakter (GLB)
         │     │
         │     ├── Geçiş 1: Unlit Cel Gövde Materyali
         │     │           • Quantized 1D Step Ramp (Highlight: 0.85, Mid: 0.65, Core: 0.20)
         │     │           • PBR Metalik / Pürüzlülük = 0.0 (Saf El Çizimi Emissive Renk)
         │     │
         │     └── Geçiş 2: Inverted Backface Hull (Ters Normaller Dış Kontur)
         │                 • side: THREE.BackSide (Cull Front)
         │                 • v_ext = v + N_smooth * delta
         │                 • Sabit Piksel Genişliği: k_base = 1.8 px (clamp: 0.8 - 2.4 px)
         │                 • Çizgi Rengi: #111116 (Geleneksel Çini Mürekkebi)
         │
         └── Ekran Uzayı Post-Processing (Geçiş 3)
               └── Sobel G-Buffer Kenar Filtresi
                   • Girdiler: Doğrusal Derinlik Tamponu + Dünya Normalleri Tamponu
                   • Çıktı: Dudak kapanış çizgisi, avuç içi çizgileri, kulak içi kıvrımları
```

### 4.1 DQS Vertex Shader ve 3D İki Kemikli / FABRIK IK Çözücüsü
- **Three.js DQS Vertex Shader**:
  - Standart Three.js LBS yerine GLSL `#version 300 es` vertex shader'ında dual-quaternion harmanlaması işletilir.
  - Kemik matrisleri yerine kemik başına 2 adet `vec4` (rotasyon kuaterniyonu + translasyon kuaterniyonu) aktarılır (`vec4 u_dualQuatRot[64]`, `vec4 u_dualQuatTrans[64]`).
- **3D Analitik İki Kemikli IK (Two-Bone IK)**:
  - Kollar (omuz $\to$ dirsek $\to$ bilek) ve bacaklar (kalça $\to$ diz $\to$ ayak bileği) için analitik trigonometrik IK çözümü.
  - Kutup vektörü (pole vector) ile dirsek ve diz yönelimleri kilitlenir; tekillik (singularity) durumlarında uzuv uzunluğu %98 ile sınırlandırılarak titreme (jitter) önlenir.
- **Zemin Ayak Kilitleme (Ground Foot-Locking)**:
  - Karakterin yürüme veya koşma döngülerinde duruş fazındaki (stance phase) ayak bileği ve ayak parmağı dünya $y$-koordinatına kilitlenir ($y \ge 0.000$). Ayak kayması (foot sliding) ve zeminin altına girme kesin olarak engellenir.

### 4.2 Organik Squash & Stretch ve İkincil Yay Fiziği (Secondary Physics)
- **Hacim Korumalı Squash & Stretch**:
  - Kemik ana aksı boyunca $S_y$ katsayısında uzadığında veya kısaldığında, enine kesit aksları hacim koruma formülüyle dengelenir:
    $$S_x = S_z = \frac{1}{\sqrt{S_y}}$$
  - Zıplama, yere çarpma ve şaşırma anlarında karakterin kitlesi optik olarak korunur; teneke veya sert plastik hissi sıfırlanır.
- **İkincil Yay Fiziği (Verlet Ribbon Physics)**:
  - İstemci tarafında $120\text{ Hz}$ sabit alt-adımla (substep) çalışan pozisyon tabanlı yay kısıtları (XPBD).
  - Saç telleri, kulak uçları, fular, pelerin veya kuyruk gibi serbest uzuvlara atalet, takip etme (follow-through) ve yaylanma katar.

### 4.3 Çift Geçişli Unlit Cel & Inverted Hull Shader ve Sobel G-Buffer
1. **Geçiş 1: Unlit Cel Gövde Shader'ı (1D Kuantize Basamak Rampası)**:
   - PBR özellikleri tamamen kapatılır ($0.0$).
   - Yüzey normali $\mathbf{N}$ ile ana ışık yönü $\mathbf{L}$ arasındaki skaler çarpım hesaplanır:
     $$I = \text{clamp}(\mathbf{N} \cdot \mathbf{L}, 0, 1)$$
   - Basamak fonksiyonu ile 4 renk bölgesine kuantize edilir:
     $$I_{cel} = \begin{cases}
     1.00 & I \ge 0.85 \quad (\text{Vurgu / Temel Renk}) \\
     0.65 & 0.65 \le I < 0.85 \quad (\text{Yarım Ton / Açık Gölge}) \\
     0.35 & 0.20 \le I < 0.65 \quad (\text{Orta Gölge}) \\
     0.15 & I < 0.20 \quad (\text{Derin Cel Gölgesi})
     \end{cases}$$
2. **Geçiş 2: Inverted Backface Hull (Mürekkep Dış Konturu)**:
   - İkinci render geçişi `side: THREE.BackSide` (`Cull Front`) olarak çizilir.
   - Tepe noktaları önceden hesaplanmış pürüzsüz normaller (`N_smooth`) boyunca ötelenir:
     $$\mathbf{v}_{ext} = \mathbf{v} + \mathbf{N}_{smooth} \cdot \delta$$
   - Ekran uzayı sabit piksel kenetlemesi:
     $$\delta = \text{clamp}\left(k_{base} \cdot \frac{z_{eye}}{f \cdot H_{viewport}}, \delta_{min}, \delta_{max}\right)$$
     burada $k_{base} = 1.8\text{ px}$, $\delta_{min} = 0.8\text{ px}$, $\delta_{max} = 2.4\text{ px}$, çizgi rengi $C_{ink} = \text{\#111116}$.
3. **Geçiş 3: Ekran Uzayı Sobel G-Buffer Kenar Algılama**:
   - Derinlik ve Dünya Normali tamponlarından çalışan $3 \times 3$ Sobel filtresi:
     $$\nabla N = \sqrt{(G_x * \mathbf{N})^2 + (G_y * \mathbf{N})^2}, \quad \nabla D = \sqrt{(G_x * D)^2 + (G_y * D)^2}$$
   - Inverted hull'ın yakalayamadığı kapalı dudak hattı, avuç içi katlanma çizgileri ve kulak içi kıvrımlarına el çizimi netliğinde iç kontur basar.

### 4.4 VRAM ve Performans Bütçesi
- **Hedef Donanım**: iPhone 11 (A13 Bionic) / Samsung Galaxy A52 (Mali-G76) ve masaüstü modern tarayıcılar.
- **Kare Hızı (FPS)**: Kesintisiz **60 FPS** ($16.6\text{ ms}$ kare süresi bütçesi; JavaScript işletim süresi $\le 3.5\text{ ms}$).
- **Çizim Çağrısı (Draw Calls)**: Karakter başına $\le 15$ Draw Calls.
- **VRAM Dağılımı**:
  * Karakter Quad Geometrisi + Nitelikler: $\le 12\text{ MB}$
  * Dokular (Renk Atlası + Palet + Normal Haritası): $\le 32\text{ MB}$
  * G-Buffer (Derinlik ve Normal Hedefleri @ yarı çözünürlük): $\le 16\text{ MB}$
  * Morph Target / Blendshape Tamponları: $\le 20\text{ MB}$
  * Animasyon & IK Hesaplama Tamponları: $\le 4\text{ MB}$
  * **Toplam İstemci VRAM Ayak İzi: $\le 84\text{ MB}$** (Zorunlu $\le 120\text{ MB}$ sınırının oldukça altındadır).

---

## 5. Bölüm: Bulut Altyapısı ve Maliyet Kontrolü (<= 3.000 TL / Ay)

### 5.1 Olay Güdümlü Sunucusuz (Serverless) Mimari
- **Sıfır Bekleme Maliyeti**: GPU sunucuları sürekli açık tutulmaz. Yalnızca kullanıcı tuvalde çizimi tamamlayıp "Canlandır" dediğinde saniyelik faturalandırılan sunucusuz konteyner devreye girer.
- **Cloudflare Edge Yönlendirme**:
  * Kullanıcı çizimi Cloudflare Worker'a gönderir (`/api/rig/submit`).
  * Çizim Cloudflare R2'ye yazılır (`characters/{userId}/{jobId}/raw.png`).
  * İş mesajı Cloudflare Queue'ya atılır (`character-rigging-queue`).
- **Modal.com / RunPod Serverless GPU İşlemi (NVIDIA L4 - $0.38/saat)**:
  * Soğuk Başlatma: $\le 2.8\text{ saniye}$ (önceden önbelleğe alınmış SAM-2 ve Blender 4.x imajı).
  * Karakter Başı Aktif İşlem Süresi: $15 - 20\text{ saniye}$.
  * Karakter Başı İşlem Maliyeti:
    $$c_{char} = 18\text{ sn} \times \frac{\$0.38}{3600\text{ sn}} = \$0.0019 \approx 0.075\text{ TL / karakter}$$
  * Üretilen GLB doğrudan Cloudflare R2'ye yüklenir ve istemciye WebSocket/SSE ile bildirilir.

### 5.2 Kalem Kalem Gerçek Aylık Maliyet Tablosu (Kapasite: 3.000 Karakter / Ay)

| Maliyet Kalemi | Servis / Sağlayıcı | Hesaplama Temeli ve Birim Fiyat | Aylık USD | Aylık TRY (Kur ~37.0) |
|---|---|---|---|---|
| **Temel Sunucu Altyapısı** | Hetzner Cloud / Dedicated VPS | 8 vCPU, 32GB RAM, 1 Gbps port (Web & API sunucusu) | Sabit | **1.500 TL** |
| **Sunucusuz GPU Hesaplama** | Modal.com / RunPod Serverless | NVIDIA L4 ($0.38/saat). Ayda 3.000 karakter $\times 18\text{ sn} = 15\text{ saat}$ aktif GPU = $5.70. Soğuk başlatma & yeniden denemelerle: $\approx \$15 - \$25$ | ~$15 – $25 | **550 – 920 TL** |
| **Depolama & Egress** | Cloudflare R2 | 10 GB GLB model arşivi, $0 egress (sıfır çıkış ücreti) | $0.00 | **0 TL** |
| **İş Kuyruğu & Uç Noktalar** | Cloudflare Workers & Queues | Paid Workers planı ($5/ay) + queue mesajlaşma | $5.00 | **185 TL** |
| **3D Yazılım Lisansı** | Headless Blender 4.x | GNU GPL v3 Açık Kaynak Yazılım | $0.00 | **0 TL** |
| **İstemci Render Motoru** | Three.js + WebGL 2.0 | MIT Lisanslı Açık Kaynak İstemci Motoru | $0.00 | **0 TL** |
| **TOPLAM AYLIK GİDER** | | **3.000 Karakter / Ay Kapasite** | **~$60 – $75** | **2.235 – 2.605 TL** |
| **BÜTÇE MARJI / YEDEK AKÇE** | | Trafik dalgalanmaları ve GPU ölçekleme tamponu | ~$10 – $20 | **395 – 765 TL** |
| **KESİN ÜST SINIR (BUDGET CAP)** | | **AŞILAMAZ KESİN AYLIK TAVAN** | | **<= 3.000 TL / AY** |

---

## 6. Bölüm: Kesin Veri ve API Sözleşmeleri (Data & API Contracts)

### 6.1 İş Teslim Payload'ı (`POST /api/rig/submit`)

```json
{
  "jobId": "job_rig_9f83b2a1c0d4",
  "userId": "usr_78a1b2c3",
  "timestamp": "2026-12-13T12:00:00.000Z",
  "drawing": {
    "r2RawKey": "characters/usr_78a1b2c3/job_rig_9f83b2a1c0d4/raw.png",
    "width": 720,
    "height": 900,
    "hasAlpha": true,
    "styleHint": "disney-cel"
  },
  "constraints": {
    "zeroTemplate": true,
    "enforceQuadDeform": true,
    "minCleftSeparationMm": 3.0,
    "maxBoneInfluencesPerVertex": 4,
    "targetPolyCount": 18000
  }
}
```

### 6.2 Rig Çıktı Üstveri Sözleşmesi (`model.meta.json` & GLB Extra)

```json
{
  "modelId": "char_3d_e5b4c3a2",
  "specVersion": "2.0.0-PROD",
  "meshStats": {
    "totalVertices": 18450,
    "totalFaces": 18320,
    "quadPercentage": 99.4,
    "deformZoneQuadPercentage": 100.0,
    "interdigitalCleftMm": 3.25,
    "mouthPocketDepthMm": 28.4
  },
  "skeleton": {
    "boneCount": 84,
    "handLimbCount": 2,
    "digitsPerHand": 5,
    "bonesPerHand": 19,
    "hasTmjJaw": true,
    "tongueSegments": 4
  },
  "skinning": {
    "algorithm": "DualQuaternionSkinning",
    "maxWeights": 4,
    "weightTolerance": 1e-6
  },
  "blendshapes": {
    "totalTargets": 64,
    "phonemeTargets": ["viseme_bilabial", "viseme_labiodental", "viseme_lingua_dental", "viseme_alveolar", "viseme_velar"],
    "psdFlexionTargets": ["psd_elbow_l_flex", "psd_elbow_r_flex", "psd_knee_l_flex", "psd_knee_r_flex", "psd_knuckle_flex"]
  },
  "shaderRequirements": {
    "passes": ["unlit_cel_quantized", "inverted_backface_hull", "sobel_gbuffer"],
    "recommendedBaseStrokePx": 1.8,
    "minStrokePx": 0.8,
    "maxStrokePx": 2.4,
    "inkColorHex": "#111116"
  }
}
```

### 6.3 GLB Özellik ve Nitelik Düzeni (GLB Attribute Layout)
- **Kullanılan Eklentiler**: `KHR_materials_unlit` (PBR gölgelendirmeyi devre dışı bırakır).
- **Vertex Nitelikleri**:
  * `POSITION` (`vec3`, float32): Model uzayındaki tepe noktası koordinatları.
  * `NORMAL` (`vec3`, float32): Standart yüzey normalleri.
  * `TEXCOORD_0` (`vec2`, float32): Renk paleti UV koordinatları.
  * `TEXCOORD_1` (`vec3`, float32): Inverted hull kontur genişletmesi için pürüzsüzleştirilmiş tepe normalleri ($\mathbf{N}_{smooth}$).
  * `JOINTS_0` (`vec4`, uint16): Tepe noktasına etki eden 4 kemik indeksi.
  * `WEIGHTS_0` (`vec4`, float32): Normalize edilmiş kemik ağırlıkları ($\sum W_i = 1.000000$).
  * `MORPH_TARGETS`: 64 adet yüz fonemi ve eklem düzeltici PSD morph hedefleri.

### 6.4 Three.js Shader Uniform Yapısı

```typescript
// Unlit Cel Body Uniforms
export interface CelBodyUniforms {
  uKeyLightDir: { value: THREE.Vector3 };       // Normalize ana ışık yönü
  uPaletteTex: { value: THREE.Texture | null };  // 1D veya 2D cel renk paleti
  uStepHighlight: { value: number };            // Eşik 1: 0.85
  uStepMidtone: { value: number };              // Eşik 2: 0.65
  uStepCoreShadow: { value: number };           // Eşik 3: 0.20
  uLevelHighlight: { value: number };           // 1.00
  uLevelMidtone: { value: number };             // 0.65
  uLevelSoftShadow: { value: number };          // 0.35
  uLevelCoreShadow: { value: number };          // 0.15
}

// Inverted Backface Hull Uniforms
export interface InvertedHullUniforms {
  uStrokeWidthBasePx: { value: number };  // Hedef kontur kalınlığı: 1.8 px
  uMinStrokePx: { value: number };        // Minimum kalınlık: 0.8 px
  uMaxStrokePx: { value: number };        // Maksimum kalınlık: 2.4 px
  uViewportHeight: { value: number };     // Ekran dikey çözünürlüğü (900 px)
  uFocalLength: { value: number };        // Kamera odak uzaklığı (mm)
  uInkColor: { value: THREE.Color };      // Mürekkep rengi: #111116
}
```

---

## 7. Bölüm: Risk Azaltma ve Hata Kurtarma Matrisi (Risk Mitigation & Recovery Matrix)

| Risk ID | Başarısızlık Modu | Kök Neden | Etki Derecesi | Önleme ve Otomatik Kurtarma Mekanizması |
|---|---|---|---|---|
| **RSK-01** | **Yapışık Parmak / Eldiven El (Webbing)** | 2D çizimde parmakların birbirine değmesi veya $< 3.0\text{ mm}$ aralıkla çizilmesi. | **KRİTİK HATA**: Parmaklar tek parça eldiven gibi kaynar; el artikülasyonu çöker. | **Otomatik Kret Kapısı**: Morfolojik aşındırma ile $\ge 3.0\text{ mm}$ U-cleft açılır. Eğer analiz parmak bitişikliği tespit ederse aşındırma yarıçapı $+1.5\text{ mm}$ artırılarak otomatik retry çalıştırılır. |
| **RSK-02** | **Şeker Paketi Ezilmesi (Candy-Wrapper)** | Aşırı eklem burulmalarında ($> 90^\circ$) standart Linear Blend Skinning (LBS) kullanımı. | **KRİTİK HATA**: Bilek ve parmak boğumları hacmini %90 oranında kaybederek söner. | **Zorunlu DQS + PSD**: Dual Quaternion Skinning ile $180^\circ$ burulmada kesit alanı sabit tutulur. $\theta > 70^\circ$ bükülmelerde RBF PSD hedefleriyle et yastığı kabartılır. |
| **RSK-03** | **Şablon Sızıntısı (Template Leakage)** | Karmaşık veya asimetrik çizimlerde sistemin hazır insan taban meşi giydirmeye kalkışması. | **KRİTİK HATA**: "Kalıp Yok" kuralı ihlal edilir; yaratık veya çöp adam çizimleri bozulur. | **Sıfır Şablon Kapısı (`TEST-TMPL-01`)**: Boru hattı tüm taban meşlerini reddeder; yalnızca kullanıcının SDF ve MAT verisinden sıfırdan kafes örer. |
| **RSK-04** | **GPU Konteyner Zaman Aşımı** | Serverless GPU düğümünün soğuk başlamada gecikmesi veya Blender remesh işleminin kilitlenmesi. | **YÜKSEK**: Kullanıcı arayüzünde istek zaman aşımına uğrar ($> 45\text{ s}$). | **Isınmış Havuz + Süre Sınırı**: Konteynerde SAM-2 modelleri önbellekte tutulur; Blender işlemine $30\text{ s}$ kesin limit konur; gerekirse istemcide anında aşamalı önizleme sunulur. |
| **RSK-05** | **Bütçe Tavanı Aşımı ($> 3.000\text{ TL}$)** | Aşırı kullanıcı trafiği veya kontrolsüz GPU çağrısı nedeniyle aylık bütçenin patlaması. | **KRİTİK HATA**: Bağlayıcı bütçe sınırı ihlal edilir. | **Donanımsal Devre Kesici (Circuit Breaker)**: Cloudflare Worker üzerinde aylık GPU harcaması 920 TL limitine ulaştığında GPU istekleri otomatik olarak istemci tarafı aşamalı moda yönlendirilir. |
| **RSK-06** | **Kontur Titremesi (Outline Shimmering)** | Düzensiz yüzey normalleri nedeniyle Inverted Hull dış çizgisinin kameranın hareketinde titremesi. | **ORTA**: 2D el çizimi illüzyonu bozulur; çizgi pikselli görünür. | **Pürüzsüzleştirilmiş Normal Haritası (`N_smooth`)**: Normaller yüzey alanı ağırlıklı pürüzsüzleştirilip `TEXCOORD_1`'e yazılır; stroke clamping çizgiyi $[0.8, 2.4]\text{ px}$ arasına kilitler. |
| **RSK-07** | **Düz Dekal Ağız Görünümü** | 3D ağız boşluğu açmak yerine kafa yüzeyine 2D doku boyanması. | **YÜKSEK**: Karakter kafasını çevirdiğinde ağız çıkartma gibi sırıtır; Disney hissi yok olur. | **Su Sızdırmaz 3D Ağız Cebi**: Kafa içine doğru $25 - 35\text{ mm}$ prizmatik oyuk açılır, 3D diş arkları ve 4 segmentli dil geometrisi yerleştirilir. |

---

## 8. Bölüm: Adım Adım Geliştirme Yol Haritası (Implementation Roadmap)

```
Faz 1: Eski Kodların Temizlenmesi & Altyapı Hijyeni
  ├── 1.1: 2D ARAP, CDT ve Düz Doku Motorlarının Silinmesi
  ├── 1.2: Zustand Store ve TypeScript Arayüzlerinin Temizlenmesi
  └── 1.3: Vite Bundler Chunk Yapılandırması ve Test Hijyeni
        │
Faz 2: Cloudflare & Sunucusuz GPU Altyapısının Kurulması
  ├── 2.1: Cloudflare Worker Rig Uç Noktaları ve R2 Hazırlığı
  ├── 2.2: Modal / RunPod Serverless GPU Konteyneri Dağıtımı
  └── 2.3: Headless Blender 4.x Python Quad Remesh Scriptleri
        │
Faz 3: Şablonsuz Otomatik 3D Rigging Boru Hattı
  ├── 3.1: 4 Açılı Turnaround Sentezleyici (0, 45, 90, 180)
  ├── 3.2: SAM-2 Segmentasyon & 3.0mm Cleft Ayrım Kapısı
  ├── 3.3: SDF Hacim Şişirme ve 3D Ağız Cebi Ekstrüzyonu
  ├── 3.4: Dinamik MAT İskeletleme ve 39 Kemikli El Artikülatörü
  └── 3.5: DQS Ağırlıklandırma ve PSD Morph Hedef Üretimi
        │
Faz 4: İstemci Three.js WebGL2 Çalışma Zamanı
  ├── 4.1: Three.js GLB Yükleyici ve DQS Vertex Shader
  ├── 4.2: 1D Basamak Cel ve Inverted Backface Hull Materyalleri
  ├── 4.3: Ekran Uzayı Sobel G-Buffer Kenar Geçişi
  └── 4.4: 3D İki Kemikli IK, Zemin Ayak Kilidi ve İkincil Fizik
        │
Faz 5: Kullanıcı Arayüzü & Film Entegrasyonu
  ├── 5.1: Character3DStudio (PuppetStudio Yerine)
  ├── 5.2: 3D Turnaround ve Rig Denetim Modalı
  ├── 5.3: FilmDirectorStudio 3D Aktör Entegrasyonu
  └── 5.4: Tam Regresyon ve Vitest Doğrulama Kapısı
```

### Faz 1: Eski Kodların Temizlenmesi & Altyapı Hijyeni
- **1.1 (Engine Temizliği)**:
  - `src/engine/` altındaki 2.5D ve kukla motorları silinir: `puppetEngine.ts`, `arapSolver.ts`, `meshWarpEngine.ts`, `pinLayoutUtils.ts`, `conformingMeshEngine.ts`, `stage1CdtEngine.ts`, `socketInpaint.ts`, `eyeLayerInpaint.ts`, `faceDecomposition.ts`, `unifiedBarrierSkinWeights.ts`, `dynamicZLayering.ts`, `kagit25dPipeline.ts`, `webglSkinnedRenderer.ts`, `level1RelightingPass.ts`, `level2StylizationPass.ts`, `cpuRasterizer.ts`.
- **1.2 (Store ve Tiplerin Temizliği)**:
  - `src/types/studio.ts` dosyasından `PuppetPart`, `PartTransform`, `PuppetKeyframe`, `PuppetRig`, `MeshPin`, `MeshWarpRig` kaldırılır.
  - `src/store/useStudioStore.ts` dosyasından `puppetExportOpen`, `openSampleMeshPuppetDemo`, `upsertRig`, `upsertMeshRig` silinir; `mode: 'puppet'` modu `mode: 'rig'` veya `mode: 'character3d'` yapılır.
- **1.3 (Bundle ve Test Hijyeni)**:
  - `vite.config.ts` dosyasından `'puppet-warp-core'`, `'mesh-topology-core'`, `'film-25d-core'` grupları kaldırılır; `'three-webgl2-runtime'` ve `'rig-3d-character-core'` grupları eklenir.

### Faz 2: Cloudflare & Sunucusuz GPU Altyapısının Kurulması
- **2.1 (Edge ve Kuyruk Entegrasyonu)**:
  - `worker/index.js` içerisine `/api/rig/submit` (çizim yükleme, R2'ye yazma, kuyruğa mesaj atma) ve `/api/rig/status/:jobId` uç noktaları yazılır.
  - Aylık 920 TL serverless GPU devre kesicisi kilitlenir.
- **2.2 (Serverless GPU Konteyneri)**:
  - Modal.com / RunPod üzerinde Debian slim, Python 3.11, CUDA PyTorch, SAM-2 ve Blender 4.x barındıran Docker imajı dağıtılır.
  - Saniyede $0.000105 faturalandırma ile 0'dan 5 konteynere otomatik ölçeklenme kurulur.
- **2.3 (Headless Blender Scriptleri)**:
  - `server/kagit_ai_pipeline/pipeline/headless_blender_remesh.py` geliştirilir: SDF hacmini içeri alır, %100 quad remesh yapar, $28\text{ mm}$ ağız cebi açar ve Langer hatlarına kilitler.

### Faz 3: Şablonsuz Otomatik 3D Rigging Boru Hattı
- **3.1 (Turnaround Üretimi)**:
  - `pipeline/turnaround_generator.py` ile $0^\circ, 45^\circ, 90^\circ, 180^\circ$ kanonik açılar türetilir.
- **3.2 (SAM-2 & Cleft Ayrımı)**:
  - `pipeline/sam2_separator.py` ile uzuv maskeleri ayrıştırılır; $3.0\text{ mm}$ U-cleft aşındırması ve sıfır eldiven el kalite kapısı işletilir.
- **3.3 (MAT İskeletleme & Ağız)**:
  - `pipeline/mat_skeleton_dqs.py` ile 3D Voronoi eksenlerinden dinamik iskelet, 39 kemikli el ve TMJ çene bağı kurulur.
- **3.4 (Skinning ve GLB Çıktısı)**:
  - Biharmonic bounded ısı ağırlıkları hesaplanır; $>70^\circ$ bükülmeler için PSD morph hedefleri eklenir ve self-contained GLB dışa aktarılır.

### Faz 4: İstemci Three.js WebGL2 Çalışma Zamanı
- **4.1 (Three.js Çekirdeği ve DQS Shader)**:
  - `src/engine/three3dRigRuntime.ts` geliştirilir: GLB yükler, WebGL2 Three.js sahnesini kurar ve DQS vertex shader'ını bağlar.
- **4.2 (Cel & Inverted Hull Materyalleri)**:
  - `src/engine/shaders/CelBodyMaterial.ts` (1D kuantize basamak cel) ve `src/engine/shaders/InvertedHullMaterial.ts` ($1.8\text{ px}$ sabit kontur) yazılır.
- **4.3 (Sobel G-Buffer Filtresi)**:
  - Dudak, avuç içi ve kulak içi iç çizgileri için `src/engine/shaders/SobelEdgePass.ts` post-processing geçişi yazılır.
- **4.4 (IK & İkincil Fizik)**:
  - Kollar ve bacaklar için analitik Two-Bone IK ve zemin ayak kilitleme mekanizması yazılır.
  - Saç ve aksesuarlar için Verlet ribbon yay fiziği entegre edilir.

### Faz 5: Kullanıcı Arayüzü & Film Entegrasyonu
- **5.1 (Character3DStudio)**:
  - `src/components/puppet/PuppetStudio.tsx` yerine `src/components/rig/Character3DStudio.tsx` bileşeni yerleştirilir. 3D etkileşimli model döndürme, kemik pozlama ve animasyon önizleme araçları sunulur.
- **5.2 (Turnaround Denetim Modalı)**:
  - `CharacterMasterModal.tsx` bileşeni 3D turnaround ve topoloji tel kafesini gösteren denetim merkezine dönüştürülür.
- **5.3 (Film Studio 3D Aktörleri)**:
  - `FilmDirectorStudio.tsx` 2D sprite aktörler yerine Three.js 3D karakter modellerini sahneye alacak şekilde güncellenir.
- **5.4 (Kabul ve Doğrulama)**:
  - Tüm doğrulama testleri çalıştırılır ve %100 yeşil bayrak alınır.

---

## 9. Bölüm: Doğrulama Kapıları ve Somut Test Komutları (Verification Gates & Concrete Commands)

### 9.1 Doğrulama Kapıları Matrisi (Verification Gates)

| Kapı ID | Doğrulama Kapısı | İlgili Şart / Kural | Değerlendirme Aracı | Kabul Eşiği / Başarı Kriteri |
|---|---|---|---|---|
| **GATE-01** | **Bütçe Tavanı Doğrulaması** | Toplam Aylık Gider $\le 3.000\text{ TL / ay}$ | Vitest (`TEST-COST-01`) | $2.235 - 2.605\text{ TL}$ baz harcama; kesin tavan $\le 3.000\text{ TL}$. |
| **GATE-02** | **"Kalıp Yok" Şablonsuzluk Doğrulaması** | Sıfır hazır insan/hayvan taban meşi | Vitest (`TEST-TMPL-01`) | Tüm modeller SDF ve MAT ile sıfırdan türetilir; hazır meş kullanımı $= 0$. |
| **GATE-03** | **Parmak Arası U-Cleft Açıklığı** | Parmaklarda sıfır yapışma / eldiven el | Vitest (`TEST-TMPL-02`) | Minimum kret açıklığı $D_{cleft} \ge 3.0\text{ mm}$ (10 parmak bağımsız). |
| **GATE-04** | **Deformasyonda %100 Quad Topoloji** | Aktif eklem/mimik alanlarında sıfır üçgen | Otomatik Python Meş Analizi (`TEST-TOPO-01`) | $Q_{deform} = 1.0$ (Deformasyon alanlarında tris = 0, n-gons = 0). |
| **GATE-05** | **DQS Hacim Koruma Değişmezi** | Sıfır şeker paketi ezilmesi | Vitest (`TEST-RIG-02`) | $180^\circ$ burulmada radyal kesit kaybı $< 2\%$; ağırlık toplamı $= 1.000000 \pm 10^{-6}$. |
| **GATE-06** | **3D Su Sızdırmaz Ağız Cebi** | Yüze yapışık 2D çıkartma ağız yasağı | Geometrik Manifold Analizi (`TEST-ORAL-01`) | Ağız derinliği $\ge 25\text{ mm}$, TMJ translasyonu $> 20^\circ$, 4 segmentli dil. |
| **GATE-07** | **Shader Kontur & Basamak Kuantizasyonu** | Disney 2D cel estetiği paritesi | Shader Birim Testleri (`TEST-SHAD-01`, `TEST-SHAD-02`) | $k_{base} = 1.8\text{ px}$, $\text{clamp}(0.8, 2.4)\text{ px}$, 1D basamak rampası ($0.85 / 0.65 / 0.20$). |
| **GATE-08** | **İstemci Çalışma Zamanı Performansı** | Mobilde akıcı 60 FPS | WebGL2 Profiler & Benchmark | 60 FPS, çizim çağrısı $\le 15$, tepe VRAM $\le 120\text{ MB}$. |

### 9.2 Somut Çalıştırma ve Doğrulama Komutları

```powershell
# 1. Rigging pipeline şartname ve matematiksel değişmezler doğrulama scripti
cd C:\Users\salat\Downloads\kagit-studio
node scripts/verify-rigging-pipeline.cjs

# 2. Vitest şartname ve formül test süitini çalıştırma
cd C:\Users\salat\Downloads\kagit-studio
npx vitest run src/engine/__tests__/rigging_pipeline_spec.test.ts

# 3. Tüm TypeScript ve frontend kodlarının tip denetimi
cd C:\Users\salat\Downloads\kagit-studio
npx tsc --noEmit

# 4. Vite temiz üretim paketi derleme kontrolü
cd C:\Users\salat\Downloads\kagit-studio
npm run build
```

---

*Bu belge, `kagit-studio` bünyesinde eski 2.5D kağıt kukla kodlarının tamamen devreden çıkarılması ve Disney / @hat_rigs referans kalitesinde 3D karakter rigleme & WebGL2 çalışma zamanı sisteminin hayata geçirilmesi için bağlayıcı ve yetkili Master Uygulama Planıdır.*

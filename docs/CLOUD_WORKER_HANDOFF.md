# Kagit Studio (`inktrope.com`) — Bulut İşçisi Devir Teslim & Ana Plan (`Faz 4 WIP → Faz 8`)

> **Bu belge**, yerel oturumdan (`C:\Users\salat\Downloads\kagit-studio`) bulut işçisine (multi-agent, `/teamwork` olmadan) eksiksiz devir için oluşturulmuştur.

---

## 1. Nihai Hedef (North-Star)

`kagit-studio` (`https://inktrope.com/`) uygulamasını **AI-video maliyeti olmadan** *Gumball* / profesyonel çizgi film kalitesine taşımak ve **`<= 1,500 TL/ay`** bütçeli hibrit **`/boost`** sunucu mimarisiyle **`100–500` eşzamanlı kullanıcıyı** desteklemek:

1. **Karakter-Özel Rig & Skinning (`Faz 1 — KAPANDI`):** Tek geçişli CDT (`stage1CdtEngine.ts`), F&H Dual-EDT, AOF/SAT, barrier Bone-Heat + AMD-LDLᵀ / RCM Skyline / ADMM BBW (`unifiedBarrierSkinWeights.ts`, `sparseSolver.ts`), `P=11` kalite kapısı (`rigQualityGate.ts`), `0.00 px` foot-skate.
2. **Stickersız Doğal Yüz Oyunculuğu & GPU Skinning (`Faz 2 — KAPANDI`):** `FC-13` (6 legacy Canvas2D sticker yolu emekli), `eyeLayerInpaint.ts`, `M=32` `u_faceMorphTex` (`UNIT 5`), `u_faceAuxAtlas` (`UNIT 8`), `4-Mode Mouth` (`A/B/C/D`), `A1–A10` arketip korumaları, Polar-Shear (`SQUASH_SPEC [0.65, 1.45]`), `I_iso` XPBD (`xpbdClothEngine.ts`), `dynamicZLayering.ts`.
3. **L1/L2 6-Pass GPU Graph & AI Pipeline (`Faz 3 — KAPANDI`):** `level1RelightingPass.ts` (`b2` `288 B` + `b4` `656 B`, Dual Kawase, `16` LRU horizon cache), `level2StylizationPass.ts`, MRT `RT_Vel` smear (`7` tap), `film25dEngine.ts` GPU bypass (`cw<=4096`), `drawCartoonMouth` export emekli, Python `server/kagit_ai_pipeline/**` (`19/19 OK`).
4. **Oyunculuk, Prop, Çoklu Aktör & Çevre Fiziği (`Faz 4 — 11/12 TAM, 1 EKSİK WIP`):** `timingRhythmEngine.ts`, `nonHumanoidActingMap.ts`, `actingChoreographyEngine.ts`, `environmentPhysicsEngine.ts`, `propInteractionEngine.ts`, `multiActorInteractionEngine.ts`, `dualQuatSkinning.ts` (`solveSafeTwoBoneIK`).
5. **Hibrit `/boost` Altyapı Hedefi (`<= 1,500 TL/ay`, `Faz 7–8`):**
   - **Cloudflare Workers Paid (`$5/ay`):** Workers `128 MB`, Queues `1M` ops, R2 `$0` egress, D1 `inktrope-db`, Containers `<= 350 vCPU-min/ay`, Workers AI.
   - **Hetzner CX43** (`€16.49 = 913.88 TL/ay`, Cloudflare Tunnel): `/dev/shm` 8-ses Piper, CPU ONNX `BiRefNet-lite`/`MobileSAM`, Node Stage 1–5 Rig Worker, FFmpeg concat/master + Safari `<26` mux.
   - **Modal Starter** (`$0`, `$30/ay` ücretsiz kredi / `$27.50` soft-cap, max `10` L4 GPU).
   - **RunPod Flex** (`<= $8.50/ay = 435.20 TL/ay` D1 atomic cap) + `150.92 TL/ay` R2/Queues headroom.

---

## 2. Şu Anki Tam Durum (Kesin Devralma Noktası)

| Faz | Durum | Doğrulama Özeti |
|---|---|---|
| **Faz 0** (`Gate G0`) | **%100 KAPANDI** | `45/45` dosya, `389/389` test PASS, `Tarjan SCC === 0`, `STORE_VOID_FLUSH_COUNT === 0` |
| **Faz 1** (`Squad 2: A011–A020` -> `Gate G1`) | **%100 KAPANDI** | `48/48` dosya, `404/404` test PASS (`--fileParallelism=false`), `tsc 0`, `build 0` |
| **Faz 2** (`Squad 3: A021–A030` -> `Gate G2`) | **%100 KAPANDI** | `49/49` dosya, `416/416` test PASS, `FC-13` `0` sticker, `G2-C2` sentetik sınır kanıtlandı |
| **Faz 3** (`Squad 4` -> `Gate G3`) | **%100 KAPANDI** | `51/51` dosya, `426/426` test PASS, Python `19/19 OK`, `drawCartoonMouth` emekli |
| **Faz 4** (`Squad 5` -> `Gate G4`) | **11/12 TAM, 1 EKSİK (WIP)** | `52/52` dosya, `448/448` test PASS (Madde 9 düzeltmesi yarıda durduruldu) |

### Şu Anki WIP Noktası (`Madde 9: src/engine/film25dEngine.ts`)
Yerel işçi `M1` alt katman plumbing'ini (`cpuRasterizer.ts`, `webglSkinnedRenderer.ts`, `cartoonMotionEngine.ts`, `viewRigBlender.ts`) tamamladı ve `film25dEngine.ts` içinde tam ortada durduruldu.

**Anlık `npx tsc --noEmit` çıktısı (`TSC_EXIT=2`, yalnızca 3 `TS6133`):**
- `src/engine/film25dEngine.ts(133,8): error TS6133: 'DepthBucketEntry' is declared but its value is never read.`
- `src/engine/film25dEngine.ts(1906,10): error TS6133: 'setFilmPrevEyeLeadX' is declared but its value is never read.`
- `src/engine/film25dEngine.ts(4784,10): error TS6133: 'drawColliderDepthSliceCanvas2D' is declared but its value is never read.`

**İlk Görev — Faz 4 Madde 9 Düzeltmesini Bitir:**
1. **[P1] `src/engine/film25dEngine.ts`:** `prepare25DActorPassData` içinde `opts.layerFilter?: 'all' | 'arm_back' | 'body_no_arms' | 'arm_front'` üçgen/uzuv maskesini CPU rasterizer + GPU/Canvas2D çizim yoluna tam bağla; `render25DFilmFrame` içinde `sortedBuckets` çıktısını `bucketActorRank` tek-aktör sırasına düzleştirmek yerine gerçek `arm_back` / `body_no_arms` / `arm_front` / `prop_quad` / `collider_slice` derinlik sırasında çiz (`DepthBucketEntry` ve `drawColliderDepthSliceCanvas2D` kullanılacak).
2. **[P2] `src/engine/film25dEngine.ts`:** Aktör bazlı önceki kare `eyeLeadX` değerini takip edip `setFilmPrevEyeLeadX` + `opts.prevEyeLeadX` ile `prepare25DActorPassData` stepped cache bust kilidini etkinleştir.
3. **[P3] `src/engine/film25dEngine.ts`:** `drawActorPass1Reflection` su yansımasını `'rainy-alley'`/`'concert-stage'` tüm zemininde koşulsuz çizmek yerine `isPointInPuddleMask` / yüzey pürüzlülüğü maskesine bağla (`LM-10`).
4. **[Test] `src/engine/__tests__/phase4_timing_acting_physics.test.ts`:** Çoklu aktör `hug` / `handshake` Z-interleaving (`arm_back` / `body_no_arms` / `arm_front` + `prop_quad` / `collider_slice`), `prevEyeLeadX` stepped cache bust ve `isPointInPuddleMask` regresyon testlerini ekle.

---

## 3. Kalan Yol Haritası (`Faz 5 → Faz 8`)

- **Faz 5 (`Squad 6` -> `Gate G5`):** `worldSet25dEngine` (8+ *Gumball* 2.5D set), `StyleDNA` Mode A/B, `worldVramGovernor`, `atmosphericVfxEngine`, `ParticlePoolSoA` (`<= 180/300/700`), `cameraEngine` / `cinemaCameraPhysics` (12 mod, 8 `prevTransitionTex` geçiş).
- **Faz 6 (`Squad 7` -> `Gate G6`):** 8 TR/EN Piper VITS sesi + TD-PSOLA + Klatt, `scoreEngine` (5-stem), `filmFoleyEngine` (`-16 LUFS` / `-1.5 dBTP` / `-9.5 dB` duck / `1.5–2.8 kHz` notch, `Tarjan SCC === 0`), `multiSceneDirector`, `FilmDirectorStudio` (`750 ms` pre-synth).
- **Faz 7 (`Squad 8` -> `Gate G7`):** `opfsWriterWorker` (`<= 150 MiB < 260 MiB` iOS Jetsam), `videoExportEngine`, Safari `<26` mux, `boostClient.ts` (`<= 2 MiB` Recipe-JSON, `210s` poll, multipart, `HTTP 200 { fallback: 'local-webcodecs' }`), `starterPackLoader.ts` (`/starter-pack/v1/`).
- **Faz 8 (`Squad 9 & 10` -> `Gate G8`):** CF `wrangler.jsonc` / R2 / Queues / Container / `0005` SQL (D1 `<= 12` bind), Hetzner CX43, Modal/RunPod Chromium GPU (`ANGLE/Vulkan` + `h264_nvenc` + lossless concat), `10×10` E2E, `180s` & `100–500` eşzamanlı yük testi.
- *(Not: Canlı Hetzner/Cloudflare/Modal/RunPod anahtarları yalnızca `Faz 8C` canlı altyapı bağlantısında gerekir; `Faz 4–7` tamamen yerel `tsc` + `vitest` + `build` ile doğrulanır.)*

---

## 4. Değişmez Kurallar & Çoklu Ajan Çalışma Protokolü (`/teamwork` Olmadan)

1. **Tek Repo Sınırı:** Tüm değişiklikler yalnızca `kagit-studio` reposunda yapılır. `Makas_enSon-main` ayrı bir projedir ve asla dokunulmaz.
2. **Mimari Değişmezler (Her Fazda Zorunlu):**
   - `Tarjan SCC === 0`, `selfLoops === 0` (`f2_06_bundle_scc_sw_seo.test.ts`).
   - `STORE_VOID_FLUSH_COUNT === 0` (`useStudioStore.ts` içinde `void flushActiveCanvasNow(` = `0`).
   - Yaprak (`leaf`) motor modülleri asla `useStudioStore`, `exportEngine` veya `src/components/*` import etmez.
   - Kullanıcıya dönük UI metinlerinde yasaklı teknik jargon bulunmaz.
3. **Ayrık Dosya Sahipliği (Disjoint Ownership):** Paralel çalışan her alt ajana yalnızca birbirinden ayrık dosya listesi ver; iki ajan aynı dosyaya eşzamanlı yazmasın.
4. **Standart Doğrulama Kapıları (Her Faz Sonunda Zorunlu):**
   ```bash
   npx tsc --noEmit
   npm run build
   npx vitest run src/engine/__tests__/f2_06_bundle_scc_sw_seo.test.ts
   npx vitest run --fileParallelism=false
   ```
   *(Python değişikliklerinde ek olarak `server/kagit_ai_pipeline` altında `unittest discover` ve `py_compile` çalıştır.)*
5. **Zorunlu İş Sonu İzinli A'dan Z'ye Denetim Döngüsü (Kalıcı Kurucu Kuralı — İSTİSNA YOK):**
   - Her faz/iş tamamlandığında yeni faza geçmeden önce kullanıcıdan açıkça denetim izni iste:
     *"Bu işi tamamladım; planda istenen her maddenin A'dan Z'ye kesin gerçekleştiğini doğrulamak için bağımsız denetim yapmama izin veriyor musun?"*
   - Kullanıcı izin verdiğinde kod, dosya satırları ve canlı komut çıktılarıyla sıfır-varsayımlı `TAM` / `EKSİK` / `HATALI` kanıt tablosu çıkar.
   - Tek bir `EKSİK` veya `HATALI` varsa işi kapalı sayma; önce düzeltme planı çıkar, düzelt, doğrulama kapılarını yeniden koş ve tekrar izinli denetime dön.
   - Yalnızca **`0` açık madde · `0` hata · `0` atlanan şart/test** kanıtlandığında faz **KAPANDI** sayılır ve sonraki faza geçilir.

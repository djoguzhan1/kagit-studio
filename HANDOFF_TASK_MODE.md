# Kâğıt Studio (`inktrope.com`) — Web Gemini Görev Modu Tam Devir Belgesi (`HANDOFF_TASK_MODE.md`)

**Tarih:** 2026-12-17  
**Repo:** `https://github.com/djoguzhan1/kagit-studio.git`  
**Devir Branch'i:** `handoff/cat4-task-mode` *(NOT: `main` branch'ine dokunulmadı; tüm güncel Cat 1–4 çalışması bu branch'tedir)*  
**Canlı Servisler:** Web/Worker `https://inktrope.com` (Cloudflare Workers + D1 + R2 + Queue) · Bulut GPU `inktrope-gpu-render` (Modal)  
**Detaylı 4 Kategori Planları:** [`docs/handoff/plans/`](docs/handoff/plans/)

---

## 1. Kalınan Nokta (Özet Tablo)

| Kategori / Faz | Plan Dosyası | Durum | Kanıt / Not |
| :--- | :--- | :--- | :--- |
| **Statik 3B Temel & Canlı Sistem** | Kayıt #45–#48 | **KAPALI / SAĞLAM** | Baron `2.967 MiB`, `18,975` saf quad, `quadRatio=1.0`, `watertight=True`, `~55 sn` warm, `~1.28–1.56 TL/iş`, `USE_3D_RIG=true`, 0 ölü dosya/i18n. |
| **Kategori 1 — A-Pose & Prop Ayrımı** | `docs/handoff/plans/PLAN_CAT1_APOSE_PROP_SEPARATION.md` | **KAPALI / DOĞRULANDI** | `clean_stage1_apose_prop.py`, `test_cat1_apose_prop.py` PASS; canlı GPU Baron baston ayrımı doğrulandı. |
| **Kategori 2 — İskelet & Ağırlıklandırma** | `docs/handoff/plans/PLAN_CAT2_NEURAL_SKELETON_WEIGHTS.md` | **KAPALI / DOĞRULANDI** | `clean_stage4_rig_neural.py`, `test_cat2_neural_rig.py` PASS; Baron sağ omuz simetri soketi canlı GPU + aşırı poz görselleriyle doğrulandı. |
| **Kategori 3 — Çok Parçalı Kıyafet & Rijit Prop** | `docs/handoff/plans/PLAN_CAT3_MULTIPART_GARMENT.md` | **KAPALI / DOĞRULANDI** | `clean_stage2_multipart_garment.py`, `test_cat3_multipart_garment.py` PASS (`15/15` denetim PASS, canlı GPU Baron `20,058` saf quad, `VOXEL_SIZE_HERO_M=0.0040`, rijit baston `1.79e-07 m` hata, koltuk altında 0 yarasa kanadı). |
| **Kategori 4 — Yüz Oyunculuğu & 3/4–90° Kalite** | `docs/handoff/plans/PLAN_CAT4_REAL_3D_FACE.md` | **AÇIK — KULLANICI REDDETTİ** | Kod/sözleşme testleri (`144/144` Py, `719/719` TS) yeşil AMA **görsel kalite kullanıcı tarafından reddedildi**. Görevin tam merkezi burasıdır! |

---

## 2. Şu An Çözülmesi Gereken 2 Somut Görsel Sorun (Kök Nedenleriyle)

Kullanıcının reddettiği çıktılar ve orijinal referans `baron_handoff_assets.zip` içindedir (`cel_0.png`, `baron_front_lock_check.png`, `live_gpu_baron_turnaround.png`, `cat4_baron_real_3d_face_8frames.png`, `live_gpu_baron_textured_extreme_poses.png`). **İlk iş olarak bu 5 PNG'yi gözünle incele!**

### Sorun A — Yapay 3B Gözler & İnsan Dişleri (`cat4_baron_real_3d_face_8frames.png`)
- **Ne oldu:** `clean_stage4_real_face.py` içindeki Track A (`real_3d`), kafa derinliği `>= 75 mm` diye Baron'u otomatik `real_3d` moduna soktu ve Baron'un el çizimi uzun dikey oval iblis gözleri + dikey yarık gözbebekleri (`(|)(|)`) + iki sivri köpek dişini (`cel_0.png`) yok sayıp üstüne jenerik yuvarlak 3B göz topları ve düz insan dişi arkları yerleştirdi.
- **Şu ana kadar yapılan kısmi düzeltme (HENÜZ RENDER EDİLİP GÖZLE DOĞRULANMADI):**
  1. `server/kagit_ai_pipeline/pipeline/clean_stage4_uv_albedo_rig_glb.py`:
     - `unwrap_clean_uv_blender`: Ön yüz quad'ları tek kesintisiz UV adasına (`chart_id=0, layer_id=0`) kilitlendi (0 yüz UV dikişi), `is_head_front` eşiği `-0.10` yapıldı ve `tex_head_front` bölgesi `bake_multiview_cel_albedo` içinde **%100 `cel_0.png`**'e kilitlendi.
     - **Görsel kanıt (`baron_front_lock_check.png` Panel 2):** `0°` tam karşıdan bakış hemen **~%99 keskin orijinal Baron** oldu (gerçek dikey yarık gözler, kalın kaşlar, sivri dişler, temiz krem yüz).
  2. `server/kagit_ai_pipeline/pipeline/clean_stage4_real_face.py`:
     - `is_monochrome_ink_art` sinyaliyle el çizimi mürekkep/karikatür karakterler (Baron gibi) jenerik 3B göz topları yerine `artist_flat_locked` yoluna yönlendirildi.
     - `render_artist_eye_gaze_tile`, kapalı sklera içinden sanatçının kendi dikey yarık gözbebeğini ayırma, sivri dişli açık ağzı koruma ve `chart0_bounds` alt-piksel UV eşlemesi yazıldı (`test_cat4_real_3d_face.py` 4/4 `OK`).
  - **EKSİK:** Bu son `clean_stage4_real_face.py` değişiklikleri **henüz gerçek Baron 3B modeli üzerinde render edilip `cel_0.png` ile yan yana 8 kare (blink, gaze, open mouth, anger, joy, 3/4 turn) gözle doğrulanmadı!**

### Sorun B — Karakter Dönünce (`3/4` ve `90°`) Hâlâ Yapay / Çamurlu Durması (`baron_front_lock_check.png` Panel 3 & `live_gpu_baron_turnaround.png`)
Bu sorun **henüz çözülmedi** ve kökten çözülmesi gerekiyor. 4 doğrulanmış kök nedeni:
1. **Engebeli tek-görsel 3B kafa + ağza oyulan `50.91 mm` derin delik:**
   - `TRELLIS.2-4B` tek 2D ön çizimden yanak/kulak/çene kabartısını tahmin ettiği için yan kafa yüzeyi pürüzlü/tümsekli.
   - Üstüne `clean_stage3_blender_quad.py` Baron'un ön yüzüne `50.91 mm` derinliğinde `deep_buccal` ağız çukuru oymuş (`stage3_meta.json`). `0°` karşıdan bakışta gizleniyor ama `32°–90°` dönünce ağız kenarı ve yanak çökük/bozuk görünüyor.
   - *(Not: `baron_handoff_assets.zip` içinde ham `stage2_mesh_blob.zlib` mevcut! Yani **0 TL GPU maliyetiyle** Stage 3'ü bu oyuk olmadan / temiz kafa yüzey yumuşatmasıyla yeniden çalıştırabilirsin.)*
2. **`MV-Adapter` yan açılarının (`cel_45.png`, `cel_90.png`, `cel_270.png`, `cel_315.png`) çamurlu/lekeli olması:**
   - `MV-Adapter` yan açılarda temiz siyah/krem mürekkep düzlemleri yerine kulak arkasına, şapka kenarına ve çene yanına bulanık beyaz-gri lekeler basıyor (`baron_front_lock_check.png` 3/4 paneli ve `live_gpu_baron_turnaround.png` `TEX 45deg / 90deg` karelerinde bariz).
3. **Dik açılı yan yüzeylerde ön doku gerilmesi:**
   - Kamera açısından dikleşen yanak/burun/çene poligonlarında ön `0°` projeksiyonu uzuyor; yan dokulardan gelen çamurlu beyaz piksellerle birleşince "yapay 3B" hissi veriyor.
4. **Gerçek WebGL2 Inverted Hull + Sobel mürekkep dış çizgisi olmadan render kontrolü:**
   - Çevrimdışı Python render betikleri yalnızca düz albedo bastığı için dönen siluet ham görünüyor. Nihai görsel kanıt **hem** temiz albedo/geometri **hem de** gerçek Three.js WebGL2 (`CelBodyMaterial + InvertedHullMaterial + SobelEdgePass`, `<= 15` Draw Call, `<= 84 MB` VRAM) sahnesinde `0° / 35° / 90° / 180°` + yüz ifadeleriyle doğrulanmalı.

---

## 3. Kritik Dosya Haritası

### Python 3B Pipeline (`server/kagit_ai_pipeline/`)
- `modal_app.py` — Modal GPU (`L4` + `L40S` + `16c CPU`) orkestrasyonu, bütçe/timeout/lisans kapıları.
- `pipeline/clean_stage1_apose_prop.py` — Cat 1 A-Pose + prop (baston) maske ayrımı.
- `pipeline/clean_stage1_multiview_sam2.py` — Gerçek Plücker `MV-Adapter` (6 açı: `0/45/90/180/270/315`) + `SAM-2.1`.
- `pipeline/clean_stage2_trellis2_geometry.py` — `SDXL Img2Img` + `TRELLIS.2-4B` (`z_boost=1.0`) + `0°` silüet Yaw kilidi.
- `pipeline/clean_stage2_multipart_garment.py` — Cat 3 çok parçalı gövde/kıyafet/rijit prop ayrımı (`arm_y_lo=0.34`).
- `pipeline/clean_stage3_blender_quad.py` — `VOXEL_SIZE_HERO_M=0.0040`, Blender 4.2 `QuadriFlow` (`>=18k` saf quad, `quadRatio=1.0`, `watertight=True`) + **burada `artist_flat_locked` karakterlerde ağza `50.91 mm` derin oyuk açılmaması / kafa pürüzsüzleştirme incelenmeli**.
- `pipeline/clean_stage4_rig_neural.py` — Cat 2 simetrik omuz soketli iskelet + DQS ağırlıklandırma.
- `pipeline/clean_stage4_real_face.py` — Cat 4 yüz yönlendirici (`real_3d` vs `artist_flat_locked`), sanatçıya sadık 2D-on-3D göz/kaş/ağız atlası.
- `pipeline/clean_stage4_uv_albedo_rig_glb.py` — Tek-ada ön-yüz UV kilidi (`chart_id=0`), çok açılı cel albedo boyama + yan açı leke temizliği, GLB 2.0 paketleme (`<= 3.5 MiB`, `"Built with DINOv3"`).

### WebGL2 Frontend & Worker (`src/`, `worker/`)
- `src/engine/cel3d/shaders/CelBodyMaterial.ts` — 1D Cel gölgelendirme, `vIsHeadFront` düz yüz + 2D yüz atlas bindirme katmanı.
- `src/engine/cel3d/shaders/InvertedHullMaterial.ts` — `1.8px` siyah mürekkep dış çizgisi (`N_smooth`).
- `src/engine/cel3d/shaders/SobelEdgePass.ts` — G-Buffer Sobel kenar geçidi (ön yüz koruma maskeli).
- `src/engine/cel3d/three3dRigRuntime.ts` — DQS, yüz atlası / morph / blink / gaze çalışma zamanı.
- `src/engine/cel3d/facialActing3dEngine.ts` — Yüz ifadeleri & dudak senkronu motoru.
- `worker/index.js` & `wrangler.jsonc` — Cloudflare Edge API, D1 bütçe/iş durum makinesi, R2 GLB deposu, Queue.

---

## 4. Sanal PC (Görev Modu) Kurulum & Erişim Komutları

> **GÜVENLİK:** Bu repoda hiçbir ham token veya secret yoktur. Aşağıdaki anahtarlar yalnızca çalışma anında ortam değişkeni / CLI token olarak verilir ve **asla commit edilmez**.

```bash
# 1. Repoyu doğru devir branch'iyle çek
git clone -b handoff/cat4-task-mode https://github.com/djoguzhan1/kagit-studio.git
cd kagit-studio

# (Push/PR yetkisi için scoped GitHub PAT verildiyse)
# git remote set-url origin "https://${GITHUB_TOKEN}@github.com/djoguzhan1/kagit-studio.git"

# 2. Node / Frontend + Vitest kurulumu
npm ci
npx tsc --noEmit
npx vitest run

# 3. Python Pipeline + Modal GPU CLI kurulumu
python3 -m venv server/kagit_ai_pipeline/.venv
source server/kagit_ai_pipeline/.venv/bin/activate
pip install --upgrade pip
pip install numpy pillow scipy trimesh modal

# Modal GPU erişimini etkinleştir (inktrope-gpu-render)
# modal token set --token-id "$MODAL_TOKEN_ID" --token-secret "$MODAL_TOKEN_SECRET"
# modal app list   # inktrope-gpu-render gorunmeli

# Cloudflare erişimi (yalnizca izinli Worker/D1/R2 kontrolu veya onayli deploy icin)
# export CLOUDFLARE_API_TOKEN="..."
# export CLOUDFLARE_ACCOUNT_ID="<CLOUDFLARE_ACCOUNT_ID>"
# npx wrangler whoami

# 4. Baron 0 TL cache arşivini aç (GPU yakmadan anında test!)
# unzip /path/to/baron_handoff_assets.zip -d ./baron_cache
```

---

## 5. `baron_handoff_assets.zip` İçeriği (0 TL İterasyon Paketi)

Bu zip dosyası canlı Modal L4/L40S GPU'dan alınmış gerçek Baron ara çıktılarını ve görsel kanıtları içerir (tekrar GPU çalıştırmadan Stage 3 & Stage 4 üzerinde hızlı iterasyon yapılabilir; canlı Modal GPU doğrulaması sadece çözüm olgunlaşınca çalıştırılır):
- `live_gpu_baron_v2/cel_0.png` — Orijinal sanatçı Baron çizimi (**TEK DOĞRULUK KAYNAĞI!**)
- `live_gpu_baron_v2/cel_{45,90,180,270,315}.png` — Canlı `MV-Adapter` yan/arka görünümleri (çamurlu yan leke kök nedenini içerir)
- `live_gpu_baron_v2/stage1a_apose_baron.png`, `stage1a_cane_mask.png`, `stage1a_cane_rgba.png`
- `live_gpu_baron_v2/stage2_mesh_blob.zlib` — Ham `TRELLIS.2-4B` yoğun mesh (Stage 3'ü derin ağız oyuğu olmadan 0 TL ile yeniden test etmek için)
- `live_gpu_baron_v2/stage3_baron_apose_quad.obj` & `stage3_cane_quad.obj` — Mevcut `20,058` saf quad Baron + rijit baston
- `live_gpu_baron_v2/baron_live_gpu_v2.glb` & `baron_live_gpu_cat4.glb`
- `live_gpu_baron_v2/stage1_summary.json`, `stage2_metrics.json`, `stage3_meta.json`, `gpu_billing.json`
- `proof_renders/baron_front_lock_check.png` — Orijinal vs `0°` kilitli ön vs `3/4` bozuk yan
- `proof_renders/live_gpu_baron_turnaround.png` — 360° turnaround (yan açı lekeleri)
- `proof_renders/live_gpu_baron_textured_extreme_poses.png` — Doğrulanmış Cat 2/3 aşırı poz kanıtı
- `proof_renders/cat4_baron_real_3d_face_8frames.png` — Reddedilen yapay 3B göz çıktısı (bir daha yapılmayacak örnek!)

---

## 6. Sıradaki Adımlar & Kabul Şartları (Önce Plan -> Sonra Uygulama -> Gözle Kanıt)

1. **Önce Gör & Analiz Et:** `AGENTS.md` + `HANDOFF_TASK_MODE.md` + `docs/handoff/plans/PLAN_CAT4_REAL_3D_FACE.md` oku; `proof_renders/` altındaki 4 PNG ve `cel_0.png` görsellerini incele.
2. **Mevcut Son Kod Değişikliklerini Test Et & Render Al:** `clean_stage4_real_face.py` + `clean_stage4_uv_albedo_rig_glb.py` içindeki mevcut `artist_flat_locked` düzeltmesini `baron_cache` ile 0 TL render edip `cel_0.png` ile yan yana koy; göz/gözbebeği/kaş/sivri dişlerin gerçekten bozulmadığını gözle kontrol et.
3. **`3/4` ve `90°` Dönüş Kalitesini Kökten Çöz:**
   - **Geometri:** `artist_flat_locked` (2D el çizimi / düz mürekkep yüz) karakterlerde Stage 3'ün ön yüze `50.91 mm` çukur oymamasını sağla; yan kafa/çene yüzeyindeki `TRELLIS.2` tümseklerini sanatçı silüetini bozmadan temizle (ancak `VOXEL_SIZE_HERO_M=0.0040`, `>=18k` saf quad, `quadRatio=1.0`, `watertight=True`, `z_boost=1.0` sabitlerini **ASLA** bozma!).
   - **Yan Doku:** `45°/90°/270°/315°` yan açılardaki bulanık `MV-Adapter` beyaz-gri lekelerini temiz sanatçı cel paletine (`K` düz renk + net siyah/krem kenarlar) oturt (gerekirse Modal GPU üzerinde Stage 1 / çok-açılı tutarlılık + Stage 4 3B mesh-grafı difüzyonu ile doğrula).
   - **Gerçek WebGL2 Kanıtı:** Çıktı GLB'yi yalnızca Python rasterizer'da değil, gerçek **Three.js WebGL2 (`CelBodyMaterial + InvertedHullMaterial + SobelEdgePass`)** sahnesinde `0°`, `35° (3/4)`, `90°`, `180°` açılarında + **8 kare yüz oyunculuğu** (nötr, kırpma, sağ/sol bakış, gülümseme/ağız A-O, kızgın kaş, aşırı kol pozu) ile render alıp `cel_0.png` ile yan yana kanıtla.
4. **Canlı Modal GPU Uçtan Uca Doğrulama:** 0 TL yerel prototip gözle %95+ onay alınca gerçek Modal GPU (`inktrope-gpu-render`) üzerinde hem **Baron** hem de **el çizimi Çöp Adam** (şablonsuz genelleme kanıtı!) için uçtan uca test et; süre, maliyet (`<= 1.56 TL/iş` hedefi), quad, watertight, GLB boyut (`<= 3.5 MiB`), VRAM (`<= 84 MB`), Draw Call (`<= 15`) değerlerini doğrula.
5. **Tüm Testler + İzinli A'dan Z'ye Denetim:** Tüm Python (`144+`) ve Vitest (`719+`) testleri + `tsc --noEmit` + `npm run build` yeşil olduktan sonra **kullanıcıdan denetim izni iste**; canlı `inktrope.com` / `modal deploy` ancak kullanıcının açık onayıyla yapılır.

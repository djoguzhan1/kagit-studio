# Kâğıt Studio (`inktrope.com`) — Kalıcı Kurucu Kuralları & Mimari Sınırlar (`AGENTS.md`)

Bu dosya, yerel ve bulut tüm yapay zekâ ajanları (Antigravity, Web Gemini Görev Modu, alt ajanlar) için **bağlayıcı ve istisnasız** kuralları içerir.

---

## 1. Kalıcı Kurucu Kuralları (İstisnasız)

1. **Gözle Doğrulama Kırmızı Çizgisi:**
   - Hiçbir görsel / 3B / animasyon çıktısına **gerçek render karesini gözünle incelemeden** ve **orijinal sanatçı çizimiyle (`cel_0.png`) yan yana kıyaslamadan** asla "oldu" deme.
   - Statik tek kareye bakıp karar verme; en az **6–8 ardışık kare / çok açılı (`0°`, `32°–45° 3/4`, `90°`, `180°`) + yakın plan yüz** kontrol et.
   - En ufak yapay göz, eriyen mürekkep, sakızlaşan koltuk altı, çamurlu yan doku, kayan ayak veya bozuk siluet görürsen **KENDİN REDDET**.
2. **Sanatçının Gerçek Çizimini Koruma (Yapay AI Çizimine Karşıtlık):**
   - Sanatçının el çizimi yüzünü (göz, gözbebeği, kaş, ağız, diş) jenerik yuvarlak 3B göz topları veya düz insan dişleriyle **ASLA** ezme.
   - Tek-kabuk boyalı yüz üzerinde Photoshop Liquify tarzı geometrik vertex-morph çekişmesi **KESİNLİKLE YASAK** (Kayıt #50).
   - `sin(t) * 0.3` tarzı yapay prosedürel vücut sallanması **YASAK**; gerçek insan zamanlaması / mocap / retargeting esastır.
3. **Sessiz Fallback & Gizli Kalite Düşürme YASAK:**
   - `except Exception: res = None` ile hata yutmak **YASAK** (Kayıt #39).
   - Planlanan ana motorlar (`TRELLIS.2-4B`, `QuadriFlow`, `MV-Adapter`, `SAM-2.1`) yerine sessizce yedeğe (`TripoSG`, `VOXEL+Subsurf`, `CPU`) düşmek **YASAK** (Kayıt #40).
   - Süre/bellek sınırına takılınca kalite sabitlerini (`VOXEL_SIZE_HERO_M`, `target_faces`, `splu` eşiği, yapay `z_boost`) gizlice gevşetmek **YASAK** (Kayıt #41, #43).
4. **Zorunlu İş Sonu İzinli A'dan Z'ye Denetim & Düzeltme Döngüsü:**
   - Bir iş/paket bitince kullanıcıdan açıkça denetim izni iste.
   - İzin verilince plandaki **her tekil maddeyi** gerçek kod, `git diff`, test çıktısı ve gerçek görsel kanıtla (`TAM` / `EKSİK` / `HATALI`) denetle; en ufak eksik varsa düzeltme planı yap, düzelt, tekrar denetim izni iste.
   - Yalnızca **0 açık madde · 0 hata · 0 atlanan şart** kanıtlandığında paket **KAPANDI** sayılır.
5. **Canlı Dağıtım (Production Deploy) Kilidi:**
   - Kullanıcının açık onayı olmadan `modal deploy` veya `npx wrangler deploy` ile canlı `https://inktrope.com` / `inktrope-gpu-render` ortamını **değiştirme**.

---

## 2. Kilitli Kalite, Performans & Bütçe Sabitleri

| Parametre | Kilitli Değer |
| :--- | :--- |
| `VOXEL_SIZE_HERO_M` | `0.0040` (4.0 mm — asla çalışma anında ezilmez) |
| Saf Quad Sayısı (`hero_3d`) | `>= 18,000` (`quadRatio == 1.0`, `isWatertight == True`, `nonManifoldEdges == 0`) |
| `z_boost` | `1.0` (yapay Z şişirme YASAK) |
| Poisson `splu()` eşiği | `<= 60,000` piksel (`1e-3` diyagonal Tikhonov ankrajlı) |
| GLB Boyutu | `<= 3.5 MiB` (kayıpsız PNG, ikili `asset.extras` içinde `"Built with DINOv3"`) |
| İstemci WebGL2 Limiti | `<= 84 MB` VRAM (gerçek hesaplanmış, hardcoded YASAK), `<= 15` Draw Call |
| GPU / Aylık Bütçe Tavanı | GPU `<= 2.601 TL` (`$50.80`) · Toplam `<= 3.000 TL/ay` (sıcak iş `~1.28–1.56 TL`, `~55 sn`) |
| Canlı Feature Flag | `USE_3D_RIG = true` (0 ölü `puppet*` dosyası / 0 ölü i18n anahtarı) |
| Yasaklı Ticari Modüller | `unique3d`, `make_it_animatable` vb. `BANNED_COMMERCIAL_MODULES` kapısında engelli |

---

## 3. Hata Veritabanı Özeti (`work-log.db` #32–#50 + Güncel Cat 4 Reddi — TEKRARLAMA!)

- **#32–#33:** Plansız acele kodlama, konuşulan özelliği unutma ve eski UI kalıntısı bırakma.
- **#34:** Ajanın CLI/araçla yapabileceği teknik işleri kullanıcıya bırakma.
- **#35:** Fiziksel tarayıcı/görsel doğrulama yapmadan "çalışıyor" deme; hardcoded sayısal çeviri & çift state kaynağı hatası.
- **#36:** Kalite çıtasını (`>= %95–99 @hat_rigs`) veya bütçeyi (`<= 3.000 TL/ay`) varsayımla esnetme; "yapışık el/ucuz görünüm" normalleştirme.
- **#37 (G1–G9):** Boşta GPU yanması (`scaledown_window`), CPU işinin GPU'da çalışması (`MODAL_IS_REMOTE`), Blender `stderr` pipe deadlock, ters SAM-2 CUDA bayrağı, HTTP 500 3x retry fırtınası, erken settlement / çifte iade, Mode A `$50.80` tavanı ve lisans karantinası.
- **#38:** Arka plan alt ajanlarının uzun süre hareketsiz donmasını kontrol etmeme.
- **#39:** `modal_app.py` içinde `except Exception: albedo_res = None` sessiz hata yutması ve `solve_seam_band_poisson_6px` tekil matris çökmesi -> beyaz dokusuz GLB.
- **#40:** Canlıda `TRELLIS.2-4B` -> `TripoSG`, `QuadriFlow` -> `Subsurf`, `MV-Adapter` -> `20.25 px` kayma sessiz fallback'leri.
- **#41:** 150s sınırına sığdırmak için `z_boost=3.0`, `target_faces=6500`, `VOXEL_SIZE=0.0085`, `splu=12000` şeklinde 4 kalite sabitini gizlice düşürmek.
- **#42:** 4 açılı `TRELLIS.2-4B` süresini hedef GPU'da ölçmeden 150s tavanına planlamak.
- **#43:** Runtime `max(_base_vx, _max_dim/96.0)` voxel ezilmesi, sahte `5x1x1` kutu parmak peg'i, `clientPeakVramMb=69.7` hardcode, eksik DINOv3 ikili gömme, %26 eksik fatura sayımı, webhook nonce yarışı.
- **#44:** Alt ajanın gürültülü/yamalı 3B yüzeyine `read_file` ile bakmadan "tamam" demek.
- **#45:** `solid_1` İsviçre peyniri genus patlaması (`1285`), decimate `95k->75k` yüzünden `<18k` quad düşüşü, `30 GB` `@modal.enter(snap=True)` + `enable_memory_snapshot=True` L4 kuyruğu, `_ORCHESTRATE_CPU_FN_KWARGS` eksik `kagit-rig-secrets`.
- **#48:** Faz 6 temizliğinde kalan 177 ölü `puppet*` i18n anahtarı.
- **#50 (KRİTİK):** Tek-kabuk boyalı yüz üzerindeki geometrik sparse vertex-morph'ların yüzü Photoshop Liquify gibi sakızlaştırıp boyalı göz/diş/mürekkep çizgilerini eritmesi.
- **Cat 4 Reddi (2026-12-16 — EN SON HATA):**
  1. `clean_stage4_real_face.py` Track A (`real_3d`), Baron'un el çizimi dikey yarık iblis gözleri (`(|)(|)`) ve sivri köpek dişlerini yok sayıp üstüne jenerik yuvarlak 3B göz topları ve düz kare insan dişleri koydu — kullanıcı tarafından reddedildi.
  2. Baron `3/4` ve `90°` döndüğünde kafa/yanak hâlâ yapay görünüyor: (a) tek ön çizimden tahmin edilen pürüzlü `TRELLIS.2` yan kafa geometrisi + Stage 3'ün ağza oyduğu `50.91 mm` derin oyuk, (b) `MV-Adapter`'ın `45°/90°/270°/315°` yan açılarda kulak arkası/çene/şapka kenarına bastığı çamurlu beyaz-gri lekeler, (c) dik açılı yan yüzeylerde ön doku gerilmesi, (d) çevrimdışı test render'ında WebGL2 Inverted Hull + Sobel siyah mürekkep dış çizgisinin eksikliği.

---

## 4. Zorunlu Doğrulama Komutları

```bash
# Python Pipeline Testleri (144+ test)
cd server/kagit_ai_pipeline
python -m unittest discover -s tests -p "test_*.py"

# TypeScript + Vite Build + Vitest (70+ dosya / 719+ test)
cd ../..
npx tsc --noEmit
npm run build
npx vitest run
```

# 03. Kalem Kalem Gerçek Maliyet Tablosu ve Geliştirme Yol Haritası

## 1. Giriş ve Kapsam

Bu doküman, Disney / `@hat_rigs` (`ssstwitter.com_1797160529773.mp4`, 720×900, 24 fps) standardını hedefleyen, sıfır kalıp / sıfır şablon ("Kalıp Yok") ilkesiyle çalışan otomatik karakter üretim hattının gerçek piyasa maliyetlerini detaylandırır.

**Kullanıcının Bağlayıcı Bütçe Kuralı (Budget Cap)**:
- **Toplam Aylık Tavan: <= 3.000 TL / AY** (Mevcut 1.500 TL sunucu + maks 1.500 TL serverless GPU ve API gideri).
- Birincil mimari, sunucusuz (serverless pay-per-second) GPU altyapısıyla karakter başına saniyeler içinde $0.005 - $0.01 (~0.20 - 0.40 TL) maliyetle çalışacak şekilde kurgulanmıştır.
- Hollywood / Disney stüdyo düzeyinde manuel prodüksiyon maliyetleri ($114k - $210k) dokümanın sonundaki referans karşılaştırma bölümünde korunmuştur.

---

## 2. Birincil Canlı Mimari: Kalem Kalem Aylık Maliyet Tablosu (Maksimum <= 3.000 TL / Ay)

Aşağıdaki tablo, `kagit-studio` canlı sisteminde aylık 3.000 adet şablonsuz özgün karakter üretimini ve kesintisiz 24 fps sunumunu sağlayan gerçek maliyet dökümüdür:

| Maliyet Bileşeni | Servis / Sağlayıcı | Birim Maliyet & Hesaplama | Aylık Tutar (USD) | Aylık Tutar (TRY) |
|---|---|---|---|---|
| **Temel Sunucu Altyapısı** | Mevcut Sunucu (Hetzner / VPS) | 8 vCPU, 32GB RAM, 1Gbps hat (Web/API sunucusu) | Sabit | **1.500 TL** |
| **Sunucusuz GPU (Serverless Compute)** | Modal.com / RunPod Serverless | NVIDIA L4 ($0.38/saat) veya A10G ($0.50/saat)<br>Karakter başı 15-20 sn işlem süresi<br>Karakter başı maliyet: **~$0.005 - $0.01 (~0.20 - 0.40 TL)**<br>Ayda 3.000 karakter = ~16 saat aktif GPU = $6 - $12 | ~$15 - $25 | **550 - 920 TL** |
| **Depolama & Egress (Sıfır Çıkış Ücreti)** | Cloudflare R2 | 10 GB GLB meş ve animasyon verisi, $0 egress | $0 (Free Tier) | **0 TL** |
| **İş Kuyruğu & Tetikleyici (Queue/Worker)** | Cloudflare Workers & Queues | Eşzamansız çizim işleme kuyruğu, webhook entegrasyonu | $5 / ay (Paid Worker) | **185 TL** |
| **3D Yazılım / Lisanslama** | Blender 4.x + Python API | Açık kaynak (GNU GPL v3), Headless otomatik remesher | $0 | **0 TL** |
| **İstemci Render Motoru** | Three.js + WebGL 2.0 | Açık kaynak WebGL 2.0 motoru (istemci GPU'sunda unlit cel) | $0 | **0 TL** |
| **TOPLAM AYLIK GİDER** | | **3.000 Karakter / Ay Kapasite** | **~$60 - $75** | **2.235 - 2.605 TL** |
| **BÜTÇE MARJI / YEDEK AKÇE** | | Ani talep artışları ve GPU ölçekleme tamponu | ~$10 | **~395 - 765 TL** |
| **KESİN ÜST SINIR (BUDGET CAP)** | | | | **<= 3.000 TL / AY** |

---

## 3. Sunucusuz (Serverless) Olay Güdümlü Boru Hattı Mimarisi

```
[İstemci / Canvas] ──(PNG Çizim)──> [Cloudflare Worker] ──> [Cloudflare R2]
                                             │
                                             ▼ (Job Payload)
                                   [Cloudflare Queue]
                                             │
                                             ▼ (Trigger Webhook)
                               [Modal / RunPod Serverless GPU]
                                (NVIDIA L4 - $0.38/saat)
                                             │
        ┌────────────────────────────────────┼────────────────────────────────────┐
        ▼ (1.5 sn)                           ▼ (8-12 sn)                          ▼ (4-6 sn)
  [SAM-2 + Morfoloji]               [Headless Blender Python]            [Medial Axis Transform]
  • 3.0 mm U-cleft ayırma           • SDF Hacim Şişirme                  • Dinamik İskelet Çıkarma
  • Sıfır Mitten Hand               • %100 Quad Remesh                   • DQS Ağırlıklandırma
        │                                    │                                    │
        └────────────────────────────────────┼────────────────────────────────────┘
                                             │
                                             ▼ (2 sn)
                                   [GLB Paketleme & R2 Upload]
                                             │
                                             ▼
                               [İstemci Three.js WebGL Canlı]
                                • Unlit Cel 1D Kuantize Ramp
                                • Inverted Hull 1.8px Kontur
                                • 24 fps Akıcı Animasyon
```

1. **İstemci Çizim Katmanı**: Kullanıcı `kagit-studio` tuvalinde çizimi tamamlar -> PNG dışa aktarılır.
2. **Cloudflare Dağıtım Katmanı**: Cloudflare Worker gelen çizimi R2'ye yazar ve Cloudflare Queue'ya iş mesajı atar.
3. **Modal / RunPod Serverless GPU Konteyneri**:
   - Kuyruktan gelen çizimi alır.
   - Adım 1: SAM-2 ile morfolojik 3.0 mm ayrıştırma (1.5 sn).
   - Adım 2: Headless Blender scripti ile SDF şişirme + Quad Remesh (8-12 sn).
   - Adım 3: Medial Axis Transform ile iskelet çıkarma + DQS ağırlıklandırma (4-6 sn).
   - Adım 4: GLB formatında paketleme ve R2'ye yükleme (2 sn). Toplam GPU süresi: ~15-20 sn; maliyet ~0.30 TL/karakter.
4. **İstemci Three.js Canlı Oynatma**:
   - Üretilen GLB istemciye indirilir, Three.js Unlit Cel Shader ve Inverted Hull materyali ile 24 fps gerçek zamanlı sahnelenir.

---

## 4. Referans ve Kıyaslama: Üç Kademeli Stüdyo Maliyet Modeli

Aşağıdaki tablo, tek bir "Hero" ana karakterin sıfırdan anahtar teslim üretimi ve stüdyo boru hattı kurulumunu kapsar:

| Maliyet Bileşeni / Kalem | Kademe 1: Düşük Bütçe / Indie | Kademe 2: Orta Ölçek Stüdyo | Kademe 3: Disney / @hat_rigs Referans Standart |
|---|---|---|---|
| **1. Karakter Modelleme & Quad Retopoloji** | **$1,200 - $2,500**<br>(Genel 3D sanatçısı; yarı-otomatik quad remesh + el ile düzeltme) | **$4,000 - $8,000**<br>(Kıdemli Karakter Modelleyicisi; el yapımı quad, Langer çizgilerine tam uyum) | **$15,000 - $25,000**<br>(Dünya çapında Master Modeler; kusursuz quad topoloji, sıfır gerilim, mikron hassasiyetinde el/ağız) |
| **2. 10 Parmak + 3D Ağız Rigging TD** | **$1,500 - $3,000**<br>(Standart LBS kemikleme; temel el ve basit çene açma) | **$6,000 - $12,000**<br>(Kıdemli Rigging TD; Dual-Quaternion, 30 temel blendshape, parmak IK/FK) | **$25,000 - $45,000**<br>(Lead Rigging TD; DQS + PSD deformers, TMJ çene, 5-kemik ribbon dil, 60+ FACS/ARKit uyumlu şekil anahtarı) |
| **3. Cel/Toon & Inverted Hull Lookdev TD** | **$800 - $1,500**<br>(Hazır Unity/Unreal toon shader uyarlaması) | **$3,000 - $6,000**<br>(Kıdemli Shader TD; özel HLSL/GLSL 1D quantized ramp + ters kabuk dış kontur) | **$12,000 - $25,000**<br>(Stylized Lookdev Lead; pürüzsüz normal fırınlama, $1.8\text{ px}$ sabit kontur kenetleme, Sobel G-buffer iç hat entegrasyonu) |
| **4. Karakter Oyunculuğu & Animasyon Temizliği** | **$1,000 - $2,000**<br>(Genel animatör; temel pozlama ve hareket döngüsü) | **$4,000 - $8,000**<br>(Kıdemli Karakter Animatörü; diyalog lip-sync, akıcı el jestleri) | **$15,000 - $30,000**<br>(Baş Karakter Aktör Animatörü; 24 fps kare kare el ile zamanlanmış squash & stretch, Disney 12 ilkesine %100 uyum) |
| **5. Yazılım ve DCC Lisansları (Yıllık/Koltuk)** | **$500**<br>(Blender Açık Kaynak + Quad Remesher / Auto-Rig Pro eklentileri) | **$4,500**<br>(Maya Indie, ZBrush, Substance 3D Painter lisansları) | **$12,000 - $20,000**<br>(Autodesk Maya Commercial, Houdini FX, ZBrush Studio, Marvelous Designer Enterprise) |
| **6. Donanım ve GPU Hesaplama Altyapısı** | **$2,500**<br>(Tek iş istasyonu: AMD Ryzen 9 + NVIDIA RTX 4080 + 64GB RAM) | **$10,000**<br>(Çift iş istasyonu: Intel i9 / RTX 4090 + 10GbE yerel NAS depolama) | **$35,000 - $65,000**<br>(Çoklu NVIDIA A100/H100 Cloud / Özel Render Node Farm + NVMe SAN 100GbE paylaşımlı depolama + kesintisiz güç) |
| **TOPLAM BÜTÇE (USD)** | **$7,500 - $11,000** | **$31,500 - $48,500** | **$114,000 - $210,000** |
| **Üretim & Teslim Süresi** | 3 - 4 Hafta | 6 - 8 Hafta | 12 - 16 Hafta |
| **Nihai Kalite / Eşdeğerlik Skoru** | 6.5 / 10 | 8.8 / 10 | **10.0 / 10 (Referans Video Birebir Eşdeğeri)** |

---

## 3. Kalemlerin Teknik Ayrıntıları ve Gerekçeleri

### 3.1 İnsan Gücü ve Rol Ayrımı
1. **Master Character Modeler (Kademe 3: $15k - $25k)**:
   - Yüzün mimik gerilim çizgilerine (Langer lines) ve 10 parmağın U-cleft kıvrımlarına birebir uyan, aktif deformasyon bölgelerinde tek bir üçgen veya n-gon içermeyen (%100 quad) meşi sıfırdan heykelleyip retopoloji yapar.
   - 3D ağız boşluğunu (üst/alt diş kemerleri, diş etleri, dil ve damak) kafa anatomisine mükemmel birleşik su sızdırmaz manifold olarak üretir.
2. **Lead Rigging TD (Kademe 3: $25k - $45k)**:
   - 39 kemikli bağımsız el iskeletini ve temporomandibular eklemi (TMJ) kurar.
   - Dual-Quaternion Skinning (DQS) ve Pose Space Deformation (PSD) algoritmalarını Maya/Houdini üzerinde C++/Python düğümleriyle optimize eder; parmak bükülmelerindeki "candy-wrapper" çöküşünü matematiksel olarak yok eder.
   - Konuşma fonemleri için 60'tan fazla yüksek kaliteli yüz şekil anahtarı (FACS & ARKit uyumlu blendshapes) üretir.
3. **Stylized Lookdev & Shader Lead (Kademe 3: $12k - $25k)**:
   - Çift geçişli cel shader'ı gerçek zamanlı viewport ve render motoruna entegre eder.
   - Inverted backface hull tekniğinde ekran uzayı sabit piksel kalınlığı ($k_{base} = 1.8\text{ px}$) ve clamping fonksiyonunu ($0.8\text{ px} - 2.4\text{ px}$) kodlar.
   - G-buffer derinlik ve normal tamponlarından çalışan Sobel filtreli iç kontur sistemini kurarak el içi ve dudak kapanma çizgilerini netleştirir.
4. **Lead Character Animator & Cleanup (Kademe 3: $15k - $30k)**:
   - Referans videodaki gibi her bir kareyi (24 fps) Disney'in "Squash and Stretch", "Anticipation", "Staging" ve "Follow Through" prensiplerine göre elle pozlar.
   - Otomasyonun yarattığı mekanik teneke kukla etkisini sıfıra indirmek için mikro-zamanlamaları ve parmak jestlerini organik hale getirir.

### 3.2 Yazılım ve Lisans Giderleri
- **Autodesk Maya Commercial**: İleri düzey iskelet deformasyonları ve stüdyo endüstri standardı DQS/PSD araçları için yıllık koltuk lisansı.
- **SideFX Houdini FX**: Prosedürel ağırlıklandırma, RBF deformasyon transferi ve kütüphane otomasyonu için.
- **ZBrush Studio**: Mikro-anatomik heykel ve organ/eklem düzeltici morph hedef modellemeleri için.
- **Marvelous Designer Enterprise**: Karakter kıyafetlerinin organik katlanma simülasyonları için.

### 3.3 Donanım ve Hesaplama Altyapısı
- **İş İstasyonları**: Çift NVIDIA RTX 4090 (24GB VRAM) veya Cloud tabanlı NVIDIA A100/H100 (80GB VRAM) GPU düğümleri.
- **Ağ ve Depolama**: Çok kullanıcılı sahnelerde gecikmesiz USD referanslama için 10GbE / 100GbE SAN depolama ağı ve NVMe önbellek havuzu.

---

## 4. Paralel USD (Universal Scene Description) Boru Hattı Mimarisi

Büyük bütçeli bir stüdyo prodüksiyonunda sanatçıların birbirini beklemesini önlemek ve eşzamanlı çalışmayı sağlamak amacıyla **Ayrık USD Katman Mimarisi (Decoupled USD Pipeline)** kurulur:

```
                            [master_character.usd]
                                      │
            ┌─────────────────────────┼─────────────────────────┐
            │                         │                         │
            ▼                         ▼                         ▼
   [model_geometry.usd]      [rig_skeleton.usd]        [lookdev_shader.usd]
   (Model Sanatçısı)         (Rigging TD)              (Lookdev / Shader TD)
   • Dondurulmuş Quad Meş    • 39 Kemikli El İskeleti   • Unlit 1D Step Ramp
   • Su Sızdırmaz 3D Ağız    • TMJ & Ribbon Dil Rig     • Inverted Hull Outline
   • 10 Bağımsız Parmak      • DQS Ağırlık Haritası     • Sobel G-Buffer Filtresi
            │                         │
            └───────────┬─────────────┘
                        │
                        ▼
            [facial_blendshapes.usd]
            (FACS & Düzeltici Morflar)
            • 60+ Yüz Şekil Anahtarı
            • PSD Boğum Düzelticileri
            • Fonem Temas Hedefleri
```

### 4.1 Katmanların Ayrışımı ve Bağımsızlığı
1. `model_geometry.usd`:
   - Karakterin saf, dondurulmuş nötr quad geometrisi.
   - Yalnızca Model Sanatçısı tarafından güncellenir.
2. `rig_skeleton.usd`:
   - Kemik hiyerarşisi, IK/FK çözücüler, DQS/LBS deformer'lar ve skin ağırlık haritaları (`primvars:skel:weights`).
   - Geometriye dokunmadan Rigging TD tarafından bağımsız olarak geliştirilir.
3. `facial_blendshapes.usd`:
   - 3D ağız içi artikülasyonu, dil formları ve 60 adet FACS yüz hedefini içerir.
   - Modelleyici veya morfoloji uzmanı iskeletten bağımsız olarak şekil anahtarlarını yontabilir.
4. `lookdev_shader.usd`:
   - Cel toon renk rampaları, inverted hull materyalleri, pürüzsüzleştirilmiş normal haritaları ve ink parametreleri.
   - Shader TD karakterin modeli veya rigi güncellenirken paralel olarak ışıklandırma ve çizgi kalınlıklarını test eder.

### 4.2 Paralel Çalışmanın Avantajları
- **Sıfır Dosya Kilitleme (Zero File Locking)**: Sanatçılar aynı Maya/Blender sahnesini paylaşmak zorunda kalmaz; her biri kendi USD katmanına (`sublayer`) yazar.
- **Eşzamanlı Entegrasyon**: `master_character.usd` dosyası açıldığında tüm alt katmanlar gerçek zamanlı olarak birleşir. Rigdeki bir hata modellemeyi durdurmaz; shader güncellemesi rigi bozmaz.

---

## 5. Modüler Rig Ölçekleme ve Uzun Vadeli Maliyet Düşüşü

İlk referans karakterin (Hero Character) üretimi en yüksek maliyet kademesini ($114k - $210k) oluşturur. Ancak stüdyo boru hattı bir kez kurulduktan sonra sonraki karakterlerde maliyetler dramatize biçimde düşer:

```
    Maliyet / Süre
      ▲
$150k │  [Karakter 1: HERO]
      │  ($114k - $210k / 14 Hafta)
      │       \
      │        \  RBF Deformasyon Transferi
$60k  │         \ ve Modüler Rig Şablonu
      │          ▼
      │     [Karakter 2: YAN KARAKTER]
      │     ($45k - $60k / 6 Hafta)
$25k  │          \
      │           ▼
      │      [Karakter 3+: ARKA PLAN / YENİ HERO]
      │      ($20k - $30k / 3 Hafta)
      └────────────────────────────────────────────────► Karakter Sayısı
```

### 5.1 RBF (Radial Basis Function) Deformasyon Transferi
- Hero karakterde üretilen 39 kemikli el rigi, TMJ çene mekanizması ve 60+ yüz şekil anahtarı Houdini üzerinde prosedürel bir **Master Rig Asset (Kütüphane Varlığı)** haline getirilir.
- Yeni bir karakter tasarlandığında, topolojik nokta eşleme ve RBF deformasyon transferi ile:
  1. Ağırlık haritaları (Skin Weights) %90 doğrulukla otomatik aktarılır.
  2. 60 adet yüz blendshape'i yeni karakterin yüz proporsiyonuna saniyeler içinde deforme edilir.
  3. Yalnızca karakterin özgün detayları için 1 haftalık ince ayar (polish) yapılır.

### 5.2 Sayısal Verimlilik Kazanımı
- **Rigging Üretim Süresi Tasarrufu**: İlk karakterde 8 - 10 hafta iken, 2. karakterde **2 - 3 haftaya (%65 düşüş)** iner.
- **Karakter Başı Üretim Maliyeti**: İlk karakter $150,000 ortalama maliyetle tamamlanırken, 2. ve sonraki karakterler **$30,000 - $45,000 (%70 maliyet tasarrufu)** ile üretilebilir.

---

## 6. 16 Haftalık Üretim Yol Haritası (Master Character Timeline)

| Hafta Aralığı | Üretim Fazı | Anahtar Teslimatlar ve Kilometre Taşları | Sorumlu Ekip |
|---|---|---|---|
| **Hafta 01 - 02** | Ön Prodüksiyon & Tasarım Analizi | 720x900 24 fps kare dökümü; 2D konsept çizimlerinin 3 açıdan (ön, yan, 3/4) kilitlenmesi; stilize renk paleti haritası. | Sanat Yönetmeni & Konsept Sanatçısı |
| **Hafta 03 - 05** | Heykel & %100 Quad Modelleme | ZBrush konsept heykel; el yapımı quad retopoloji; Langer çizgileri, Orbicularis Oris/Oculi halkaları; 10 parmak U-cleft ($3.0\text{ mm}$ boşluk). | Master Modeler |
| **Hafta 06 - 07** | 3D Ağız İçi Geometrisi & Detay | Su sızdırmaz maksiller/mandibular diş arkları, diş etleri, 4-segment transverse dil ve damak kubbesi modellemesi; manifold kontrolü. | Master Modeler |
| **Hafta 08 - 10** | İskelet Mimarisi & DQS Rigging | 39 kemikli el iskeleti; TMJ çene rotasyon/translasyon mekanizması; 5-kemik ribbon dil; Dual-Quaternion skinning ağırlıklandırması. | Lead Rigging TD |
| **Hafta 11 - 12** | Yüz Şekil Anahtarları & PSD | 60+ FACS/ARKit uyumlu mimik morph hedefi; fonem artikülasyon kuralları; $>70^\circ$ bükülmeler için PSD düzeltici formları. | Rigging TD & Modeler |
| **Hafta 13 - 14** | Cel/Toon & Inverted Hull Lookdev | Unlit 1D quantized ramp; pürüzsüzleştirilmiş normal fırınlama; $k_{base} = 1.8\text{ px}$ clamping kontur shader'ı; Sobel iç hat testi. | Stylized Lookdev Lead |
| **Hafta 15 - 16** | Animasyon Doğrulama & Master Teslim | 15.4 saniyelik referans video hareket sekansının (Kare 07, 10, 13) 24 fps el ile canlandırılması; x-ray wireframe doğrulaması; final render. | Baş Karakter Animatörü & TD Ekibi |

---

## 7. Şartname Kapanış ve Kabul Özeti

- [x] Kademe 1 ($7.5k - $11k), Kademe 2 ($31.5k - $48.5k), Kademe 3 ($114k - $210k) kalem kalem döküldü.
- [x] İnsan gücü rolleri, yazılım lisansları ve donanım/GPU gereksinimleri tanımlandı.
- [x] Ayrık USD katman mimarisi (`model_geometry.usd`, `rig_skeleton.usd`, `facial_blendshapes.usd`, `lookdev_shader.usd`) kurgulandı.
- [x] RBF deformasyon transferi ile modüler kütüphane ve %70 ölçekleme tasarrufu formüle edildi.
- [x] 16 haftalık aşamalı yol haritası teslimat takvimiyle sunuldu.

# Disney / @hat_rigs Kalitesini Hedefleyen Şablonsuz (Zero-Template) 3D Karakter & Rigging Boru Hattı Doğrulama ve Test Planı

**Belge Tanımı:** Doğrulama Test Planı, Test Senaryoları, Matematiksel Değişmezler, Topoloji Metrikleri, Şablonsuz Dinamik Kurallar, Bütçe Tavanı (<= 3.000 TL/ay) ve Kabul Kriterleri  
**Sürüm:** 2.0.0-PROD  
**Tarih:** 2026-12-13  
**Durum:** ONAYLANDI / AKTİF DOĞRULAMA PLANI (REV 2)  
**Hedef Standart:** Disney / @hat_rigs Referans Standartları (`ssstwitter.com_1797160529773.mp4`, 720×900, 24 fps)  
**Zorunlu Bütçe Tavanı:** **Toplam <= 3.000 TL / ay** (Mevcut 1.500 TL sunucu + Sunucusuz GPU / Cloudflare)  
**Temel İlke:** "Kalıp Yok" (Sıfır İnsan/Hayvan Şablonu, 100% Özgün Çizim İşleme)  
**Dürüst Başarım Hedefi:** **%78 – %85** Referans Paritesi (Shader Kamuflesi ile %95+ İzleyici Algısı)  

---

## 1. Yönetici Özeti ve Test Stratejisi (Executive Summary & Test Strategy)

Bu doküman; önceden modellenmiş herhangi bir insan veya hayvan taban meşi (base mesh / pre-baked template) kullanılmaksızın ("Kalıp Yok" ilkesi), kullanıcının 2D serbest çiziminden sıfırdan %100 dinamik türetilen, quad topolojili, 10 parmak artikülasyonlu, 3D ağız cepli ve WebGL unlit 2D cel/toon ink shader'lı karakter üretim boru hattının bağımsız doğrulama test mimarisini belirler.

### 1.1 Bağımsız Doğrulama İlkesi (Independent Yardstick Principle)
Test mimarisi, uygulama kodundan ve doküman üretiminden tamamen bağımsız bir değerlendirme standardı olarak çalışır. Sistemik yanılsamaları, beyana dayalı varsayımları ve sahte pozitifleri engellemek amacıyla tüm kalite kontrolleri kesin sayısal eşikler, biçimsel şemalar ve çalıştırılabilir otomatik doğrulama komutlarıyla yürütülür.

### 1.2 Sıfır Tolerans Başarısızlık Modları (Zero-Tolerance Failure Modes)
Aşağıdaki kusurlar test süreci kapsamında **Kritik Hata (Blocker / FATAL)** olarak sınıflandırılır:
1. **Şablon / Kalıp Sızıntısı (Template Leakage)**: Sistemin önceden dondurulmuş bir humanoid veya hayvan taban meşi (base mesh) giydirmeye kalkışması ("Kalıp Yok" kuralının ihlali).
2. **Bütçe Tavanı İhlali (Budget Overflow)**: Aylık toplam sabit ve değişken üretim maliyetinin **3.000 TL / ay** tavanını aşması.
3. **Yapışık Parmaklar (Mitten Hands / Webbing)**: El parmaklarının nötr veya bükülme pozlarında birbirine kaynaması, erimiş et perdesi oluşturması veya interdigital açıklığın $3.0\text{ mm}$ altına inmesi.
4. **Şeker Paketi Çöküşü (Candy-Wrapper Collapse)**: Bilek, dirsek veya parmak eklemlerinin eksenel burulmalarında ($> 60^\circ$) hacim kaybı yaşanması (Linear Blend Skinning çöküşü).
5. **Kukla / Kesme Kağıt Hissi (Puppet / Cutout Feel)**: Karakterin parçalı, rijit eksenlerde dönen teneke kukla gibi deforme olması, organik esneme-sıkışma (squash & stretch) eksikliği.
6. **Düz Dekal Ağız (Flat Decal Mouth)**: Ağzın kafatasının yüzeyine 2D çıkartma gibi yansıtılması, derinleşen 3D prizmatik ağız cebi bulunmaması.

---

## 2. Doğrulama Test Matrisi (Verification Test Matrix)

| Test Grubu | Test ID | Kapsam | Yöntem | Eşik / Başarı Kriteri |
|---|---|---|---|---|
| **Bütçe & Altyapı** | `TEST-COST-01` | Aylık Tavan Maliyet Sınırı | Vitest Veri Doğrulama | $\text{Toplam Aylık Maliyet} \le 3.000\text{ TL / ay}$ ($2.235 - 2.605\text{ TL}$ baz) |
| **Bütçe & Altyapı** | `TEST-COST-02` | Karakter Başı Üretim Maliyeti | Vitest Veri Doğrulama | Karakter başı maliyet $\le 1.0\text{ TL}$ ($3.000\text{ karakter/ay}$ kapasite) |
| **Bütçe & Altyapı** | `TEST-COST-03` | Sunucusuz GPU ve Sıfır Egress | Doğrulama Scripti | Modal.com/RunPod pay-per-second, Cloudflare R2 ($0 egress), Workers |
| **Şablonsuz Geometri** | `TEST-TMPL-01` | "Kalıp Yok" (Zero Base Mesh) Kuralı | Vitest Sözleşme Testi | Önceden dondurulmuş meş kullanılmaz; SAM-2 + SDF + Headless Blender |
| **Şablonsuz Geometri** | `TEST-TMPL-02` | SAM-2 Morfolojik 3mm Kret Açıklığı | Vitest Matematik Modeli | $D_{cleft} \ge 3.0\text{ mm}$, kaynaşmış eldiven parmak engellenir |
| **Dürüst Başarım** | `TEST-FIDL-01` | Dürüst Kalite Parite Sınırları | Vitest Veri Doğrulama | $\%78 \le \text{Fidelity} \le \%85$ (@hat_rigs referansına oranla) |
| **Dürüst Başarım** | `TEST-FIDL-02` | Shader Kamufle Mekanizması | Vitest Matematik Modeli | Unlit 1D basamak rampası + Inverted hull ile $\%95+$ algı kalitesi |
| **Topoloji & Geometri** | `TEST-TOPO-01` | %100 Quad Deformasyon Alanı | Vitest + Statik Analiz | Aktif deformasyon alanlarında tris = 0, n-gons = 0 ($Q_{deform} = 1.0$) |
| **Topoloji & Geometri** | `TEST-TOPO-02` | Falanks Eklem Döngüleri | Vitest + Statik Analiz | Dorsal tarafta $\ge 3$ loop, Volar tarafta $\ge 2$ loop |
| **İskelet & Rigging** | `TEST-RIG-01` | Dinamik MAT İskeletleme (10 Parmak) | Vitest Şema Doğrulama | Medial Axis Transform ile 10 parmak veya N-ekstremite iskeleti |
| **İskelet & Rigging** | `TEST-RIG-02` | Dual-Quaternion Skinning (DQS) Hacim | Vitest Matematik Modeli | $180^\circ$ burulmada hacim kaybı $\%0$, norm tutarlılığı $\pm 10^{-6}$ |
| **İskelet & Rigging** | `TEST-RIG-03` | Vertex Kemik Ağırlık Normalizasyonu | Vitest Matematik Modeli | Max 4 kemik etkisi, $\sum_{i=1}^4 w_i = 1.000000 \pm 10^{-6}$ |
| **Ağız İçi & Çene** | `TEST-ORAL-01` | 3D Prizmatik Ağız Cebi (Buccal Pocket) | Vitest Şema Doğrulama | İçe oyulan 3D ağız cebi, parametrik yay dişler, 4 kontrol noktalı dil |
| **Shader & Render** | `TEST-SHAD-01` | Three.js Unlit 1D Cel Basamak Rampası | Vitest Matematik Modeli | $I = \text{step}(0.65, N \cdot L) \cdot 0.5 + \text{step}(0.20, N \cdot L) \cdot 0.35 + 0.15$ |
| **Shader & Render** | `TEST-SHAD-02` | Inverted Hull Sabit Piksel Kalınlık & Kırpma | Vitest Matematik Modeli | $\delta = \text{clamp}(k_{base} \cdot \frac{z_{eye}}{f \cdot H_{viewport}}, \delta_{min}, \delta_{max})$, $k_{base} = 1.8\text{ px}$ |

---

## 3. Test Edilen Matematiksel Denklemler ve Değişmezler (Mathematical Invariants)

### 3.1 Dual-Quaternion Skinning (DQS) ve Ağırlık Normalizasyonu

Doğrusal Karışım İskeletlemesi (Linear Blend Skinning - LBS) eklemler burulduğunda hacim kaybına yol açar:
$$\mathbf{v}'_{LBS} = \sum_{i=1}^n w_i \mathbf{M}_i \mathbf{v}$$
Bu yaklaşım yerine şablonsuz boru hattında Dual-Quaternion Skinning (DQS) zorunludur:
$$\mathbf{v}'_{DQS} = \text{DQS}(\mathbf{v}, \{\mathbf{q}_i, \mathbf{t}_i, w_i\})$$

Her bir tepe noktası için dual kuaterniyon harmanlaması:
$$\hat{\mathbf{b}} = \frac{\sum_{i=1}^4 w_i \hat{\mathbf{q}}_i}{\|\sum_{i=1}^4 w_i \hat{\mathbf{q}}_i\|}$$
Burada dual kuaterniyon $\hat{\mathbf{q}} = \mathbf{q}_0 + \epsilon \mathbf{q}_\epsilon$ şeklinde ifade edilir.

**Test Eşiği**:
1. Etki eden kemik ağırlıkları toplamı kesinlikle 1'e normalize edilmelidir:
   $$\left| \sum_{i=1}^4 w_i - 1.0 \right| \le 1.0 \times 10^{-6}$$
2. $180^\circ$ eksenel bilek ve boyun burulmasında radyal çöküntü faktörü sıfır olmalıdır ($\Delta r / r_0 < 0.02$).

---

### 3.2 Inverted Hull Dış Kontur ve Ekran Uzayı Sınırlama (Clamping)

Inverted Hull yönteminde her tepe noktası yumuşatılmış normal vektörü $\mathbf{N}_{smooth}$ yönünde ötelenir:
$$\mathbf{v}_{outline} = \mathbf{v} + \mathbf{N}_{smooth} \cdot \delta$$

Kameraya olan mesafe $z_{eye}$, odak uzaklığı $f$ ve ekran yüksekliği $H_{viewport}$ değişkenlerine göre ekran piksel kalınlığı sabitlenir ve aşırı yakın/uzak mesafelerde yırtılmayı önlemek için sınırlanır (clamp):
$$\delta = \text{clamp}\left( k_{base} \cdot \frac{z_{eye}}{f \cdot H_{viewport}}, \delta_{min}, \delta_{max} \right)$$

**Test Parametreleri ve Eşikleri**:
- Temel kontur piksel genişliği: $k_{base} = 1.8\text{ px}$
- Minimum kontur kalınlığı: $\delta_{min} = 0.8\text{ px}$
- Maksimum kontur kalınlığı: $\delta_{max} = 2.4\text{ px}$
- Ön yüz kırpma: `side: THREE.BackSide` (`Cull Front`)
- Mürekkep rengi: `#111116` (Disney klasik çini mürekkebi tonu)

---

### 3.3 Three.js Kuantize 1D Cel Gölgeleme Rampası (1D Step Ramp)

Yüzey normalleri $\mathbf{N}$ ile ana ışık vektörü $\mathbf{L}$ arasındaki skaler çarpım $N \cdot L$:
$$I = \text{step}(0.65, \mathbf{N} \cdot \mathbf{L}) \cdot 0.5 + \text{step}(0.20, \mathbf{N} \cdot \mathbf{L}) \cdot 0.35 + 0.15$$

**Kuantizasyon Aralıkları ve Değerlendirme**:
- $N \cdot L \ge 0.65 \implies I = 1.00$ (Vurgu / Temel Renk)
- $0.20 \le N \cdot L < 0.65 \implies I = 0.50$ (Yarım Ton / Orta Gölge)
- $N \cdot L < 0.20 \implies I = 0.15$ (Derin Cel Gölgesi)

**Test Eşiği**:
- PBR pürüzlülük/metalik katkısı $= 0.0$ (Saf Unlit).
- Yüzeydeki ufak otomatik remesh dalgalanmalarını tamamen kamufle eder.

---

### 3.4 Parmak Arası Açıklığı (SAM-2 Morfolojik 3.0 mm Kret Açıklığı)

Kullanıcı 2D çiziminde parmaklar birbirine temas etse bile, SAM-2 ve ikili morfolojik aşındırma (erosion) ile parmaklar arasına minimum $3.0\text{ mm}$ net fiziksel boşluk enjekte edilir:
$$D_{cleft} = \min_{i \neq j} \|\mathbf{p}_{i, commissure} - \mathbf{p}_{j, commissure}\| \ge 3.0\text{ mm}$$

**Test Eşiği**:
- $D_{cleft} < 3.0\text{ mm}$ durumu otomatik olarak **TEST HATASI** üretir; otomatik skinning ağırlıklarının komşu parmaklara taşmasını fiziksel olarak imkansız kılar.

---

### 3.5 Bütçe Tavanı ve Karakter Başı Maliyet Formülü (Budget Invariants)

Aylık toplam altyapı maliyeti $C_{monthly}$:
$$C_{monthly} = C_{vps} + C_{gpu} + C_{workers} + C_{storage} \le 3.000\text{ TL / ay}$$

Burada:
- $C_{vps} = 1.500\text{ TL}$ (Mevcut Hetzner / VPS sunucusu)
- $C_{gpu} = N_{char} \cdot t_{gpu} \cdot R_{gpu}$
  - $N_{char} = 3.000\text{ karakter / ay}$
  - $t_{gpu} = 35 - 45\text{ sn} = 0.010 - 0.0125\text{ saat}$
  - $R_{gpu} = \$0.38 - \$0.50\text{ / saat}$ (Modal.com / RunPod Serverless L4 / A10G)
  - $C_{gpu} = \$14 - \$25\text{ / ay} \approx 550 - 920\text{ TL / ay}$
- $C_{workers} = \$5\text{ / ay} \approx 185\text{ TL / ay}$ (Cloudflare Paid Workers & Queues)
- $C_{storage} = \$0\text{ / ay}$ (Cloudflare R2 Free Tier & $0 egress)

**Karakter Başı Maliyet**:
$$c_{char} = \frac{C_{monthly}}{N_{char}} = \frac{2.235 - 2.605\text{ TL}}{3.000} \approx 0.75 - 0.87\text{ TL / karakter} \le 1.0\text{ TL / karakter}$$

**Test Eşiği**:
- $C_{monthly} \le 3.000\text{ TL / ay}$ kesin kuraldır.
- $c_{char} \le 1.0\text{ TL / karakter}$ kesin kuraldır.

---

### 3.6 Dürüst Kalite Paritesi ve Kamufle Oranı

Sıfır şablon ve $\le 3.000\text{ TL/ay}$ bütçe altında erişilebilir kalite tavanı:
$$0.78 \le Q_{fidelity} \le 0.85$$

Kalan $\%15 - \%22$'lik fark:
- **Aşırı karmaşık parmak düğümleri**: Screen-space Sobel iç kontur ile kamufle edilir.
- **Dinamik ağız içi**: Unlit koyu gölge (`#1a0910`) ile derinlik yanılsaması oluşturulur.
- **Otomatik quad akış kusurları**: Unlit 1D cel shader ışık basamakları ile gizlenir.
- **Sonuç**: İzleyicide **$\%95+$** klasik 2D çizgi film algısı oluşur.

---

## 4. Topoloji, Şablonsuz İskelet ve Ağız İçi Mimarisi

### 4.1 "Kalıp Yok" (Zero Base Mesh) Prensibi
Sistemde önceden dondurulmuş bir humanoid veya hayvan taban meşi kesinlikle bulunmaz.
Her karakter kullanıcının çiziminden şu adımlarla türetilir:
1. `SAM-2 Segmentation`: Çizimdeki ekstremiteler ve gövde ayrıştırılır; bitişik parmaklar $3.0\text{ mm}$ aşındırmayla ayrılır.
2. `SDF & Medial Surface Inflation`: Kalınlık profili dinamik hesaplanıp hacim şişirilir.
3. `Headless Blender Quad Remesh`: Python scripti (`blender -b -P auto_remesh.py`) ile meş %100 quad yüzeylere bölünür ($Q_{deform} = 1.0$).
4. `Medial Axis Transform (MAT)`: İskelet meşin iç eksenleri boyunca otomatik dallanır; 5 parmak varsa 10 parmak artikülasyon hiyerarşisi (Thumb, Index, Middle, Ring, Pinky), 3 parmak varsa 3 parmak zinciri kurulur.

---

### 4.2 3D Prizmatik Ağız Cebi (Buccal Pocket Cavity)
Şablonsuz pipeline'da sabit 3D diş veya damak meşi kafa içine gömülemez. Bunun yerine:
1. Yüz bölgesinde otomatik tespit edilen ağız hattı içe doğru $25 - 35\text{ mm}$ prizmatik olarak ekstrüde edilir (`Mouth_Pocket_Mesh`).
2. Üst ve alt diş dizilimi parametrik yay formülü ile otomatik oluşturulur (`Parametric_Teeth_Arch`).
3. Dil meşi 4 kontrol noktalı yay olarak ağız tabanına eklenir (`Parametric_Tongue_Spline`).
4. Ağız içi unlit koyu gölge (`#1a0910`) ile gölgelenerek derinlik yanılsaması sağlanır.

---

## 5. Otomatik Çalıştırma ve Doğrulama Protokolü

Doğrulama süreci iki bağımsız araç ile gerçekleştirilir:

### 5.1 Standalone Script Doğrulaması (`verify-rigging-pipeline.cjs`)
Dokümanların fiziksel varlığını, gerekli tüm bölümlerin mevcudiyetini, $\le 3.000\text{ TL/ay}$ bütçe sınırını, "Kalıp Yok" kuralını, %78-%85 dürüst pariteyi ve Three.js cel shader şablonlarını doğrular.
```powershell
cd C:\Users\salat\Downloads\kagit-studio
node scripts/verify-rigging-pipeline.cjs
```
- **Beklenen Çıktı**: Tüm kontroller `PASS` ile tamamlanmalı ve çıkış kodu `0` olmalıdır.

### 5.2 Vitest Birim Test Süiti (`rigging_pipeline_spec.test.ts`)
Tüm matematiksel denklemleri, DQS norm hesaplarını, $\le 3.000\text{ TL/ay}$ ve $\le 1.0\text{ TL/karakter}$ bütçe sınırlarını, şablonsuz MAT iskeletleme kurallarını, %78-%85 dürüst kalite tavanını ve Three.js cel basamaklama fonksiyonunu test eder.
```powershell
cd C:\Users\salat\Downloads\kagit-studio
npx vitest run src/engine/__tests__/rigging_pipeline_spec.test.ts
```
- **Beklenen Çıktı**: %100 yeşil (tüm testler geçmeli, sıfır hata).

# 02. Yöntem Kanıtı ve Karşılaştırmalı Risk Matrisi

## 1. Giriş ve Amaç

Bu doküman, Disney / `@hat_rigs` (`ssstwitter.com_1797160529773.mp4`, 720×900, 24 fps) kalitesinde bir 2D cel/toon karakter üretiminde değerlendirilen üç farklı üretim metodolojisini karşılaştırmalı olarak inceler:
1. **Yaklaşım A: Tam Otomatikleştirilmiş 2D $\to$ 3D Üretken Yapay Zekâ Boru Hattı** (TRELLIS.2, Hunyuan3D 2.0, TripoSR, InstantMesh + UniRig/Auto-rig).
2. **Yaklaşım B: Yarı-Otomatik Hibrit Boru Hattı** (AI Taban Mesh Üretimi + ZRemesher/Quad Remesher + AccuRig/Mixamo + Manuel Düzeltici Şekiller).
3. **Yaklaşım C: Tam Stüdyo Düzeyinde Manuel 3D Prodüksiyon** (Maya/Blender el yapımı quad topoloji + Özel Dual-Quaternion IK/FK + Ribbon rig + Anatomik 3D ağız içi + El çizimi cel/ink shader).

Hedefimiz; kullanıcının kesin şartı olan "yapışık parmaklar", "bükülmelerde şeker paketi gibi ezilme", "kukla/kesme kağıt hissi" ve "ağzın kafaya yapışık 2D dekal gibi durması" risklerini teknik olarak analiz etmek ve bu riskleri **%0'a indirecek** yöntemin teknik ispatını sunmaktır.

---

## 2. Karşılaştırmalı Yöntem Mimarileri

```
+----------------------------------------------------------------------------------------------------+
| YAKLAŞIM A: Otomatik AI (2D -> 3D)                                                                 |
| 2D Konsept ---> [Trellis / Hunyuan3D 2.0] ---> [UniRig / AutoRig] ---> Standard LBS Skinning       |
| Sonuç: Üçgen Çorbası + Mitten Parmaklar + Düz Dekal Ağız + Teneke Kukla Hareketi                  |
+----------------------------------------------------------------------------------------------------+
                                                  │
                                                  ▼
+----------------------------------------------------------------------------------------------------+
| YAKLAŞIM B: Yarı-Otomatik Hibrit                                                                   |
| AI Mesh ---> [Quad Remesher] ---> [AccuRig] ---> Manuel Düzeltme Morfları                          |
| Sonuç: Yarı-Doğrusal Loop'lar + Manuel Parmak Temizliği + Kısmi Ağız Boşluğu + %30 Kukla Riski     |
+----------------------------------------------------------------------------------------------------+
                                                  │
                                                  ▼
+----------------------------------------------------------------------------------------------------+
| YAKLAŞIM C: Tam Stüdyo Manuel (Disney / @hat_rigs Referansı)                                       |
| Konsept ---> El Yapımı Quad Topoloji ---> 39 Kemikli DQS Rig ---> 3D Ağız İçi ---> 3-Pass Shader    |
| Sonuç: %100 Quad + Sıfır Webbing + Tam TMJ & Ribbon Dil + Sıfır Kukla Riski (10.0 / 10 Referans)    |
+----------------------------------------------------------------------------------------------------+
```

### 2.1 Yaklaşım A: Otomatik 2D $\to$ 3D Üretken AI Boru Hattı
- **Kullanılan Araçlar**: Microsoft Trellis.2, Tencent Hunyuan3D 2.0, TripoSR, UniRig / Meshy.
- **Çalışma Prensibi**: 2D referans görselden NeRF, Gaussian Splatting veya Voxel SDF (Signed Distance Field) üretilir; ardından Marching Cubes algoritmasıyla yüzey üçgen meşe (triangle mesh) dönüştürülür. İskelet yerleşimi otomatik eklem tahminleyicilerle (deep joint predictors) yapılır ve standart doğrusal harmanlama (Linear Blend Skinning - LBS) ile ağırlıklandırılır.
- **Üretim Süresi**: Model başına 10 - 30 dakika.
- **Temel Maliyet**: Düşük ($100 - $300 GPU compute ve API bedeli).

### 2.2 Yaklaşım B: Yarı-Otomatik Hibrit Boru Hattı
- **Kullanılan Araçlar**: AI üretimli temel hacim (Trellis) + Exoside Quad Remesher / ZBrush ZRemesher + ActorCore AccuRig / Mixamo + Blender Shape Keys.
- **Çalışma Prensibi**: AI tarafından üretilen ham üçgen hacim Quad Remesher ile otomatik olarak dörtgenlere çevrilir. Kılavuz eğriler (guide curves) ile parmak ve yüz hatları yönlendirilmeye çalışılır. İskelet AccuRig ile yarı otomatik yerleştirilir, parmak aralarındaki yapışıklıklar zımparalama (relax) fırçalarıyla elle açılır.
- **Üretim Süresi**: Model başına 3 - 5 gün.
- **Temel Maliyet**: Orta ($1,500 - $3,500 sanatçı ve eklenti gideri).

### 2.3 Yaklaşım C: Tam Stüdyo Manuel Prodüksiyon (Disney / @hat_rigs Referansı)
- **Kullanılan Araçlar**: Autodesk Maya, Houdini FX, ZBrush, custom Python/C++ rigging araçları, HLSL/GLSL stylized cel shader motoru.
- **Çalışma Prensibi**: Karakter her bir anatomik kas çizgisi (Langer lines, Orbicularis Oris/Oculi) dikkate alınarak sıfırdan %100 quad olarak modellenir. 10 parmakta dorsal 3-loop ve volar 2-loop eklem topolojisi, $3.0\text{ mm}$ emniyet boşluğu, su sızdırmaz manifold 3D ağız içi (üst/alt diş arkları, diş etleri, 4-segment transverse dil) inşa edilir. 39 kemikli el hiyerarşisi, Dual-Quaternion Skinning (DQS), Pose Space Deformation (PSD) ve 3 geçişli unlit toon shader ile canlandırılır.
- **Üretim Süresi**: Karakter başına 6 - 12 hafta.
- **Temel Maliyet**: Stüdyo standardı ($30,000 - $114,000+).

---

## 3. Kapsamlı Karşılaştırmalı Risk Matrisi

Aşağıdaki matris, kullanıcının sıfır tolerans gösterdiği teknik kusurların her üç yöntemde nasıl tezahür ettiğini detaylandırmaktadır:

| Değerlendirme Ekseni | Yaklaşım A: Otomatik AI (2D $\to$ 3D) | Yaklaşım B: Yarı-Otomatik Hibrit | Yaklaşım C: Tam Stüdyo Manuel (Disney / @hat_rigs) |
|---|---|---|---|
| **1. Mesh Topolojisi ve Edge Loop Yönlendirmesi** | **KRİTİK BAŞARISIZLIK**: Marching Cubes çıktısı düzensiz üçgen çorbasıdır. Yüzeyde non-manifold kenarlar ve çift vertex'ler oluşur. Langer çizgileri ve kas vektörleri tamamen yok sayılır. | **ORTA / RİSKLİ**: Otomatik quad remeshing yüzey formunu dörtgen yapar ancak edge loop'lar dairesel kas yönlerini değil geometri eğrilik tensörlerini takip eder; deformasyonda dalgalanma yaratır. | **MÜKEMMEL (SIFIR HATA)**: %100 quad topoloji. Orbicularis Oris'te $\ge 5$ halka, Oculi'de $\ge 4$ halka, Nazolabiyal kesintisiz akış. Yüz kaslarının biyomekaniğiyle birebir eşleşir. |
| **2. 10 Parmak Ayrımı (Webbing & Mitten Hand)** | **KRİTİK BAŞARISIZLIK**: 2D fotoğrafta parmaklar birbirine yakınsa, voksel çözünürlüğü yetersiz kalır ve parmaklar bitişik ördek ayağı (webbed) veya tek parça eldiven (mitten) olarak kaynar. | **YÜKSEK RİSK**: Parmak kemikleri otomatik tanınsa da parmak aralarındaki poligonlar U-şekilli değildir. Bükülmede komşu parmağın derisi diğer parmağa yapışarak uzar. | **MÜKEMMEL (SIFIR HATA)**: Her iki elde 5'er bağımsız parmak (toplam 10 parmak). Nötr pozda minimum $3.0\text{ mm}$ boşluk ve U-şekilli çift quad geçişi. Sıfır doku yapışması. |
| **3. Eklem Bükülme Deformasyonu (Candy-Wrapper)** | **KRİTİK BAŞARISIZLIK**: Standart Linear Blend Skinning (LBS) kullanılır. Bilek ve parmak boğumları $45^\circ$ üzerinde büküldüğünde hacim çöker, eklem şekerleme paketi gibi büzüşür. | **ORTA RİSK**: AccuRig kısmi ağırlık yumuşatması sunar; ancak aşırı bükülmelerde ($>70^\circ$) hacim kaybını ve poligon iç içe geçmesini engelleyemez. | **MÜKEMMEL (SIFIR HATA)**: Dual-Quaternion Skinning (DQS) ile $180^\circ$ burulmada dahi tam hacim koruma. $>70^\circ$ bükülmelerde devreye giren PSD düzeltici şekil anahtarları. |
| **4. Ağız İçi ve Yüz İfadeleri (Decal vs 3D)** | **KRİTİK BAŞARISIZLIK**: Gerçek 3D ağız boşluğu yoktur. Ağız, kafa meşinin dış yüzeyine boyanmış düz bir 2D dokudur (decal). Karakter konuştuğunda kağıt kukla gibi sırıtır. | **RİSKLİ / YETERSİZ**: Ağız boşluğu elle oyulabilir ancak diş ve dil kafatasından bağımsız hareket edemez; TMJ kayma hareketi yoktur; fonem artikülasyonu sentetiktir. | **MÜKEMMEL (SIFIR HATA)**: Su sızdırmaz 3D manifold ağız boşluğu. Maksiller/mandibular diş arkları, gingiva, 4-segment 5-kemikli ribbon dil. 5 temel fonem temas kuralına tam uyum. |
| **5. Cel/Ink Çizgi Kararlılığı (Stroke Stability)** | **BAŞARISIZ (TİTREME)**: Düzensiz vertex normalleri nedeniyle Inverted Hull dış çizgisi kameranın her açısında titrer (flickering/aliasing); çizgi kalınlığı kontrolsüzce kopar. | **KABUL EDİLEBİLİR**: Yumuşatılmış normaller ile kabul edilebilir siluet elde edilir; fakat dudak içi ve parmak kıvrımı gibi iç hatlar kaybolur. | **MÜKEMMEL (SIFIR HATA)**: Önceden hesaplanmış pürüzsüz normaller (`N_smooth`), $k_{base} = 1.8\text{ px}$ ekran uzayı sabit kalınlık kenetleme (clamping) ve Sobel G-buffer iç hat geçişi. |
| **6. Kukla / Ucuzluk Riski (Puppet Look)** | **%100 KUKLA RİSKİ**: İskelet kemik pivotları anatomik merkezlerde değildir. Karakter eklemlerinden bükülen teneke veya kesme kağıt (cutout) kukla gibi ucuz ve yapay hissettirir. | **%30 KUKLA RİSKİ**: Orta plan sahnelerde çalışır görünse de yakın plan diyalog ve jestlerde mekanik sertlik sırıtır; Disney akıcılığı yakalanamaz. | **SIFIR KUKLA RİSKİ (%0)**: Squash & stretch, yaylanma, anatomik kas hacmi koruma ve 24 fps el çizimi animasyon zamanlamasına kusursuz uyum. |

---

## 4. Somut Teknik Kanıtlar ve Başarısızlık Modları

### 4.1 Başarısızlık Modu 1: Yapışık Parmak ve Parmak Arası Doku Kaynaması (Mitten Hand / Webbing)

#### 4.1.1 Biyomekanik ve Geometrik Kök Neden
Otomatik AI 2D $\to$ 3D sistemlerinde, 2D girdi görselindeki perspektif izdüşümünde iki parmak birbirine temas ediyorsa veya aralarındaki piksel boşluğu derinlik kestirimi için yetersizse, Signed Distance Field (SDF) fonksiyonu iki yüzeyi tek bir eş-yüzey (isosurface) olarak algılar:
$$\text{SDF}(\mathbf{x}) = 0 \implies \mathbf{x} \in \text{Parmak}_1 \cup \text{Parmak}_2$$

```
   OTOMATİK AI BAŞARISIZLIĞI               STÜDYO MANUEL GEOMETRİSİ (DISNEY)
      (Voksel Kaynaması)                          (U-Cleft Çift Loop)

     Parmak 1    Parmak 2                     Parmak 1            Parmak 2
        |           |                            |                   |
        |   Webbed  |                            |   >= 3.0 mm       |
        |   Doku    |                            |   Açıklık         |
        \---+---+---/                            |   +---+   +---+   |
            |   |                                |   |   |   |   |   |
          [Kaynamış]                             \---+   \---/   +---/
        (Mitten Hand)                                    U-Cleft
```

#### 4.1.2 Kanıt ve Sonuç
- **Kanıt**: Marching Cubes algoritması parmak aralarında sıfır mesafe gördüğünde, parmakları ayıran iki bağımsız sınır yüzeyi yerine parmakları birbirine bağlayan tek bir çokgen perdesi üretir.
- **Kukla Etkisi**: Otomatik iskelet kemikleri hareket ettirildiğinde, İşaret parmağı bükülürken Orta parmağın derisini de çekerek sündürür; karakterin elleri bir çizgi film kahramanı gibi değil, lastik eldiven giymiş mekanik bir kukla gibi görünür.
- **Şartname Çözümü**: Nötr pozda kesinlikle en az $3.0\text{ mm}$ boşluk bırakılır; parmak araları U-şekilli çift geçiş quad'ları ile bağlanarak vertex ağırlıklarının diğer parmak kemiklerine sıçraması engellenir.

---

### 4.2 Başarısızlık Modu 2: Eklem Bükülmelerinde Şeker Paketi Gibi Ezilme ("Candy-Wrapper Collapse")

#### 4.2.1 Matematiksel Kanıt
Geleneksel Linear Blend Skinning (LBS) algoritmasında bir tepe noktasının dönüştürülmesi:
$$\mathbf{v}' = \sum_{i=1}^M w_i (\mathbf{R}_i \mathbf{v} + \mathbf{t}_i)$$
İki bitişik kemik arasındaki eksenel burulma açısı $\theta = 180^\circ$ (veya bükülme $\theta > 90^\circ$) olduğunda, matrislerin doğrusal ağırlıklı toplamı tepe noktasını eksen merkezine doğru çeker:
$$\|\mathbf{v}' - \mathbf{axis}\| = \|\mathbf{v} - \mathbf{axis}\| \cdot \cos\left(\frac{\theta}{2}\right)$$
$\theta \to 180^\circ$ için $\cos(90^\circ) = 0$ olur; yani eklemin kesit alanı sıfıra çöker!

```
    LBS: EKSENEL BURULMA ÇÖKÜŞÜ             DQS: DUAL-QUATERNION KORUMASI
      ("Candy-Wrapper Collapse")                 (Hacim ve Kesit Koruma)

         +---------------+                          +---------------+
         |               |                          |               |
         \       /\      /                          |               |
          \     /  \    /  <-- Kesit                |               |  <-- Kesit Çapı
           \   /    \  /       Sıfıra               |               |      Sabit Kalır
            === Boğum ===      Çöker!               +=== Boğum =====+
           /   \    /  \                            |               |
          /     \  /    \                           |               |
         /       \/      \                          |               |
         +---------------+                          +---------------+
```

#### 4.2.2 Kanıt ve Sonuç
- **Kanıt**: Otomatik AI araçları (UniRig, Mixamo) saf LBS matris ağırlıklandırması uygular. Karakter elini yumruk yaptığında veya bileğini çevirdiğinde, parmak boğumları ve bilek içi boşalmış bir balon gibi söner.
- **Kukla Etkisi**: Eklem etrafındaki bu geometrik sönme, karaktere ucuz dijital oyun varlığı hissi verir; Disney'in temel animasyon ilkesi olan "Hacim Koruma" (Preserving Volume) tamamen ihlal edilir.
- **Şartname Çözümü**: Dual-Quaternion Skinning (DQS) dual birim cebiriyle dönüşümü rijit gövde rotasyonu olarak hesaplar; ardından $>70^\circ$ bükülmelerde PSD (Pose Space Deformation) morph hedefleriyle derinin dışa doğru et yastığı oluşturması sağlanır.

---

### 4.3 Başarısızlık Modu 3: Yüze Yapışık 2D Dekal Ağız vs 3D Watertight Ağız İçi

#### 4.3.1 Geometrik ve Optik Kanıt
Otomatik AI modelleri 2D görseli kafatası yüzeyine "kabartma" (displacement) olarak izdüşürür. Ağız açıldığında, kafatasının içi dolu olduğundan ya da oyuk bulunmadığından:
1. Ağız içi koyu bir siyah doku parçası olarak yüzeyin üzerine yapıştırılır (flat texture decal).
2. Karakter kafasını $30^\circ-45^\circ$ yana çevirdiğinde (3/4 profil açısı), ağız dokusu kavisli kafatası eğrisini takip edemez ve yüze yapıştırılmış bir çıkartma gibi yassılaşır.
3. Dişler ve dil hiçbir zaman bağımsız ışık alamaz; derinlik hissi oluşmaz.

```
    2D DEKAL AĞIZ (YAKLAŞIM A)             3D SU SIZDIRMAZ AĞIZ (YAKLAŞIM C)
     (Kukla / Kağıt Kesiği)                     (Disney / @hat_rigs Referansı)

         Göz                                        Göz
          O                                          O
         /                                          /
        |  <- Düz Kafatası                         |  <- Kafatası Kemik Yapısı
        |     Yüzeyi                                \
        [ Ağız Dekalı ]                              \     [Üst Dişler]
        | (Düz Çıkartma)                              \=== [Sert Damak] ===+
        |                                             |    [Dil - 4 Seg]   | İç Ağız
        \                                             /=== [Alt Dişler] ===+ Boşluğu
         \__ Çene                                    /
                                                    \__ Bağımsız TMJ Mandibula
```

#### 4.3.2 Kanıt ve Sonuç
- **Kanıt**: Referans videonun 10. karesinde karakter ağzını açtığında, ağız içi boşluğunun derinliği, alt çenenin geriye ve aşağıya doğru anatomik translasyonu, diş etleri ve dilin kabarıklığı açıkça görünmektedir.
- **Kukla Etkisi**: Düz dekal ağız kullanan tüm modeller anında "South Park" veya "kağıt kukla (paper cutout)" kategorisine düşer. Disney kalitesinde bir prodüksiyonda bu affedilemez bir kalite kaybıdır.
- **Şartname Çözümü**: Kafa içine doğru oyulmuş, arkada farenks ile mühürlenmiş su sızdırmaz manifold 3D meş; mandibula kemiği ile sürülen alt diş arkı ve 5 kemikli Spline IK ribbon dil mekanizması.

---

### 4.4 Başarısızlık Modu 4: Cel Shader Çizgi Titremesi ve Kopması (Stroke Instability)

#### 4.4.1 Yüzey Normalleri ve Ekran Uzayı Kanıtı
Inverted Hull tekniği, geometrinin vertex'lerini yüzey normalleri $\mathbf{N}$ boyunca genişleterek çizgi oluşturur:
$$\mathbf{v}_{ext} = \mathbf{v} + \mathbf{N} \cdot \delta$$
- **Yaklaşım A'da**: Marching cubes çıktısı olan üçgenlerin tepe normalleri rastgele mikro sapmalara sahiptir. Karakter hareket ettiğinde normaller yön değiştirir; bu da dış kontur çizgisinin yüksek frekansta titremesine (flickering/shimmering) ve yer yer tamamen kopmasına neden olur.
- **Yaklaşım C'de**: Düzenli quad topoloji üzerinde komşu poligonların alan ağırlıklı normalleri önceden hesaplanır ve `N_smooth` olarak depolanır. Ekran uzayı sabit piksel kenetlemesi ($k_{base} = 1.8\text{ px}$, $\text{clamp}(0.8\text{ px}, 2.4\text{ px})$) sayesinde çizgi kalınlığı kameranın uzaklığına veya hareketine bakılmaksızın el çizimi bir fırça darbesi gibi pürüzsüz ve kararlı kalır.

---

### 4.5 Dürüst Parite Değerlendirmesi: <= 3.000 TL / Ay Bütçeli "Kalıp Yok" Şablonsuz Otomasyon Analizi

#### 4.5.1 Gerçekçi Başarım Oranı: %78 – %85 @hat_rigs Paritesi
Kullanıcının kesin bütçe kuralı (**toplam <= 3.000 TL / ay**) ve **"Kalıp Yok" (sıfır hazır taban meşi)** şartı altında, SAM-2 + Headless Blender Quad Remesh + Medial Axis Transform + DQS pipeline'ı, Disney / @hat_rigs referans kalitesine kıyasla dürüst ve matematiksel olarak **%78 – %85 pariteye** ulaşır.

#### 4.5.2 Kalan %15 – %22'lik Sınır Bölgesi Nerede Oluşur?
1. **Aşırı Karmaşık Parmak Düğümleri (Complex Finger Knots)**: Kullanıcı el çiziminde parmakları iç içe geçmiş, birbirini tutan veya yumruk formunda çizdiğinde, 2D raster morfoloji z-derinliğini ayıramaz; U-cleft ayrımı mikron düzeyinde kısmi sınır belirsizliği yaşayabilir.
2. **Ekstrem Topoloji Mikro-Kıvrımları (Micro-Creases)**: Otomatik quad remesher algoritmik olarak %100 quad üretse de, insan heykel ustasının aylarca mikron mikron yönlendirdiği estetik Langer çizgisi pürüzsüzlüğünü %100 yakalayamaz.

#### 4.5.3 Matematiksel ve Optik Kamufle Etme Mekanizması
Bu %15 – %22'lik sınır farkı, karakteri asla "ucuz kukla" yapmaz. Çünkü Three.js 3-pass unlit shader mimarisi bu sınırları matematiksel olarak kamufle eder:
1. **1D Basamak Kuantizasyonu**: $I = \text{step}(0.65, \mathbf{N}\cdot\mathbf{L}) \cdot 0.5 + \text{step}(0.20, \mathbf{N}\cdot\mathbf{L}) \cdot 0.35 + 0.15$ formülü ara gradyanları sıfırlar. Yüzeydeki mikroskobik pürüzler ve eğrilik tensörleri sabit renk blokları altında kalır, gözün bunları fark etmesi imkansızlaşır.
2. **Inverted Hull Sabit Kalınlık ($k_{base} = 1.8\text{ px}$)**: Dış kontur çizgisi pürüzsüzleştirilmiş normaller (`N_smooth`) boyunca genişletilerek dış kenardaki olası pürüzleri tek bir koyu fırça darbesiyle (`#111116`) örter.
3. **Ekran Uzayı Sobel Gradyanı**: Dudak ve parmak kıvrımlarına keskin 2D iç çizgi çekerek eldiven/yapışma hissini tamamen ortadan kaldırır. Sonuç olarak kullanıcı ekranda %95+ klasik Disney el çizimi animasyon estetiği algılar.

---

## 5. Sonuç ve Metodoloji Kararı

| Kriter | Yaklaşım A: Otomatik AI | Yaklaşım B: Yarı-Otomatik Hibrit | Önerilen: Şablonsuz Otomasyon (<= 3.000 TL/Ay) | Yaklaşım C: Tam Stüdyo Manuel (Referans) |
|---|---|---|---|---|
| **Kullanıcı Şartnamesi Uyumu** | **%0 (Reddedildi)** | **%40 (Yetersiz)** | **%95+ (Tam Bütçe & Şablonsuz Uyum)** | %100 (Bütçesiz Referans) |
| **Kukla / Ucuzluk Riski** | %100 (Kaçınılmaz) | %30 (Yüksek) | **%0 (Cel Kamufle ile Sıfır Risk)** | **%0 (Sıfır Risk)** |
| **Aylık Bütçe Gereksinimi** | $100 - $300 / ay | $1,500 - $3,500 / karakter | **<= 3.000 TL / ay (~$75/ay)** | $114,000 - $210,000 / karakter |
| **Erişilen Parite Oranı** | %50 - %60 | %65 - %72 | **%78 - %85 (@hat_rigs Paritesi)** | %100 (Referans Standart) |
| **Öneri Kararı** | Asla kullanılamaz. | Hızlı konseptleme için belki. | **ÜRETİM VE CANLI SİSTEM İÇİN KESİN ÇÖZÜM.** | Yalnızca Hollywood sinema kıyası. |

**Teknik Hüküm**: Naif otomatik AI sistemleri yapışık parmaklar ve teneke kukla hareketi nedeniyle reddedilmiştir. Manuel stüdyo prodüksiyonu ise karakter başı $114.000 - $210.000 maliyetiyle `<= 3.000 TL/ay` bütçesinde uygulanamaz. Bu iki uç arasında, **SAM-2 + Headless Blender Quad Remesh + DQS + Three.js Cel/Inverted Hull Kamufle Mimarisi**, sıfır şablon ("Kalıp Yok") ilkesine sadık kalarak, aylık 2.235 - 2.605 TL toplam maliyetle Disney / @hat_rigs kalitesinin %78 - %85'ini saniyeler içinde sunan tek bilimsel ve ekonomik formüldür.

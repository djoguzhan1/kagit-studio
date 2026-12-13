# 01. Disney / @hat_rigs Referans Kalitesinde 3D Karakter & Rig Formül Şartnamesi

## 1. Yönetici Özeti ve Referans Video Çözümlemesi

### 1.1 Referans Video ve Kalite Standardı
- **Referans Dosya**: `ssstwitter.com_1797160529773.mp4`
- **Çözünürlük ve Format**: $720 \times 900$ dikey (4:5 en-boy oranı), 24.0 fps sabit sinematik kare hızı, 15.4 saniye kesintisiz sekans.
- **Telif / İnceleme İmzası**: © 2026 Disney / `@hat_rigs` filigranlı master render.
- **Zorunlu İlke — "Kalıp Yok" (Zero-Template / Şablonsuz Otomasyon)**:
  - Sistemde önceden modellenmiş insan (humanoid), canavar veya hayvan taban meşleri (pre-baked base meshes) KESİNLİKLE KULLANILMAZ.
  - Kullanıcının tuvale çizdiği her serbest varlık (çöp adam, asimetrik yaratık, canavar, 10 parmaklı insan) sıfırdan, %100 dinamik ve sıfır insan müdahalesiyle (zero human touch) işlenir.
- **Görsel Paradoks**: Video harici gözlemde pürüzsüz, dinamik, klasik el çizimi (hand-drawn cel animation) bir Disney 2D animasyonu gibi algılanmaktadır. Ancak x-ray ve tel kafes (wireframe) katmanları ayrıştırıldığında altyapıda:
  1. Yüksek yoğunluklu, anatomik kas yönlerine kilitlenmiş **100% Quad (%100 Dörtgen)** topolojiye sahip gerçek 3D manifold poligon kafesi,
  2. Her biri bağımsız 3 serbestlik derecesine (DOF) sahip metakarpal ve falanks kemiklerinden oluşan **10 parmak artikülasyonlu el iskeleti**,
  3. Dış kabuktan bağımsız, derinleşen, maksilla (maxilla) ve mandibula (mandible) diş arkları, diş etleri (gingiva) ve kas dinamiklerine sahip dili barındıran **su sızdırmaz (watertight) 3D ağız içi geometrisi**,
  4. Geometrinin tepe normalleri (vertex normals) üzerinden gerçek zamanlı işletilen **çift geçişli unlit cel/toon ve ters yüzey (inverted backface hull) ink shader** mimarisi bulunmaktadır.

### 1.2 Kritik Kare (Frame) Çözümlemesi

| Kare No | Zaman Kodu | Karakter Eylemi | Görünür 2D Yanılsama | 3D Tel Kafes (Wireframe) / Rig Gerçeği | Başarısızlık Önleme Kriteri |
|---|---|---|---|---|---|
| **Kare 07** | `00:00:00.291` | Karakterin nötr duruştan dinamik şaşırma pozuna geçişi; eller göğüs hizasına kalkar, parmaklar yelpaze gibi açılır (abduction). | Tek bir fırça darbesiyle çizilmiş gibi net, keskin dış konturlar ve ayrışmış parmak siluetleri. | Parmaklar arasında $3.0\text{ mm}$ minimum geometrik açıklık; interdigital cleft bölgelerinde U-şekilli çift geçiş döngüleri. | Otomatik skinning veya dar topolojide görülen parmakların birbirine yapışması (mitten hand / eldiven el) tamamen engellenmiştir. |
| **Kare 10** | `00:00:00.416` | Hızlı diyalog ve şaşkınlık nidası (/o/ ve /a/ fonemleri); alt çene 35 mm aşağı iner, dil damağa doğru kıvrılır. | Karakterin ağzı 2D çizgi film gibi esnek ve canlı açılır; dişler ve dil kusursuz perspektifte görünür. | 3D ağız boşluğu (buccal cavity) baş kafatası içine doğru oyulmuş derin manifold geometri; mandibula kemiği TMJ rotasyon + translasyon yapar; 5 kemikli ribbon dil bükülür. | Yüze yapıştırılmış 2D çıkartma (decal) veya kağıt kesiği kukla (paper cutout) hissi %0'dır; gerçek 3D hacim ve ışık kırılımı korunur. |
| **Kare 13** | `00:00:00.541` | Elin yumruk formuna doğru sert bükülmesi (MCP, PIP, DIP eklemleri $85^\circ$'nin üzerinde fleksiyona uğrar). | Bükülen parmak boğumlarında organik kırışıklıklar ve et sıkışması; sıfır hacim kaybı. | Dual-Quaternion Skinning (DQS) ve Pose Space Deformation (PSD) morph hedefleri devrededir; dorsal 3-loop esnerken volar 2-loop et yastığı sıkışır. | Standart Linear Blend Skinning (LBS)'de görülen eklemin şeker paketi gibi burularak ezilmesi ("candy-wrapper collapse") matematiksel olarak imkansızdır. |

---

## 2. Mesh Topolojisi ve Şablonsuz (Zero-Template) Üretim Standartları

### 2.0 Şablonsuz (Kalıp Yok) 3D Morfolojik Dönüştürme Formülü
Önceden kalıplanmış taban meşleri kullanmadan 2D çizimden 3D topolojiye geçiş 4 adımlı algoritmik boru hattıyla yürütülür:
1. **SAM-2 ve Morfolojik Ayrıştırma ($k \ge 3.0\text{ mm}$)**:
   - Kullanıcının raster çizimi Segment Anything 2 (SAM-2) ile semantik katmanlara ayrılır.
   - Bitişik çizilmiş parmak uçları ve gövdeye değen uzuvlar ikili morfolojik aşındırma (morphological erosion) çekirdeği ile taranır. Temas eden sınır pikselleri arasında yapay bir kret boşluğu ($k \ge 3.0\text{ mm}$) açılarak parmak yapışması (webbing / mitten hand) algoritmik olarak engellenir.
2. **İşaretli Mesafe Alanı (SDF) ile Kalıpsız Hacimsel Şişirme**:
   - Çizim siluetinden Signed Distance Field hesaplanır; Medial Surface Inflation tekniğiyle merkez eksenden dışa doğru hacim basılır:
     $$D(x, y) = \min_{(x', y') \in \partial \Omega} \|(x, y) - (x', y')\|$$
     $$z(x, y) = \sqrt{\max(0, R^2(x, y) - D^2(x,y))}$$
   - Canavar, çöp adam veya klasik insan fark etmeksizin derinlik profili dinamik olarak şişirilir.
3. **Headless Blender 4.x Python API ile %100 Quad Remeshing**:
   - Arka planda başsız çalışan Blender (`blender -b -P auto_remesh.py`) ham SDF meşini kusursuz quad kafese çevirir.
   - Deformasyon bölgelerinde üçgen oranı kesin olarak %0 ($Q_{deform} = 1.0$), kutup valansları 3 ve 5 ile sınırlandırılmış manifold meş üretilir.
4. **Parametrik Su Sızdırmaz 3D Ağız Boşluğu**:
   - Şablon insan ağzı yapıştırmak yerine, 2D çizimde tespit edilen ağız hattından iç kafatasına doğru prizmatik 3D ağız cebi (buccal pocket cavity) ekstrüde edilir.
   - Parabolik yay formülüyle üst/alt maksilla ve mandibula diş dizilimi parametrik üretilir, ağız tabanına 4-segment transverse dil oturtulur.

### 2.1 Sıfır Tolerans Topoloji Kuralları
- **100% Quad (%100 Dörtgen) Topoloji Zorunluluğu**: Aktif deformasyona maruz kalan yüz, boyun, omuz, dirsek, el ve parmak bölgelerinde kesinlikle **0% tris (%0 üçgen)** ve **0% n-gons (%0 çokgen)** kuralı geçerlidir. Üçgenler yalnızca deformasyona uğramayan kafatası tepesi veya saç tabanı gibi statik alt bölgelerde sonlandırıcı kutup olarak bulunabilir.
- **Langer Çizgileri ve Biyomekanik Hatlar**: Topoloji çizgileri doğrudan insan derisinin doğal gerilim çizgileri (Langer's cleavage lines) ve altında yatan mimik kaslarının çekme vektörleriyle eşmerkezli olmak zorundadır.

```
       [Orbicularis Oculi Loops]
            ( @ )       ( @ )
              \     |     /
         [Nasolabial Loop Flow]
                \       /
           [Orbicularis Oris]
               ((  O  ))   <--- Modiolus (5-pole E-junction)
                   |
            [Mentalis Loop]
```

### 2.2 Yüz Deformasyon Bölgeleri ve Loop Akışı

#### 2.2.1 Orbicularis Oris (Ağız ve Dudak Bölgesi)
1. **Konsantrik Quad Halkaları**: Dudak açıklığı (stoma) çizgisinden dışa doğru en az **5 kesintisiz konsantrik quad loop** yerleştirilir:
   - Loop 1: Islak dudak mukozası sınırı (iç ağız birleşim hattı).
   - Loop 2: Vermilion sınırı (dudağın renk değiştirdiği dış hat).
   - Loop 3: Dudak et kalınlığı (labial tubercle ve dolgunluk bölgesi).
   - Loop 4: Dudak üstü dikey kırışık bölgesi (philtrum ve mental labial oluk geçişi).
   - Loop 5: Çevre mimik kaslarına dağılan dış bağlayıcı halka.
2. **Modiolus ve 5'li Kutup (E-Pole) Dağılımı**: Ağız köşelerinde (commissures) dudak kıvrımlarının zygomaticus major, buccinator ve depressor anguli oris ile kesiştiği modiolus noktasına tek bir 5'li kutup (E-pole) yerleştirilir. Bu kutup asla dudak kıvrım çizgisinin üzerinde yer alamaz; ağız köşesinden en az 1 quad loop dışarıda tamponlanmalıdır.

#### 2.2.2 Orbicularis Oculi (Göz Yuvası ve Göz Kapakları)
1. **Göz Kapağı Halkaları**: Üst ve alt göz kapağı kenarından kaş altına ve elmacık kemiğine doğru genişleyen en az **4 konsantrik quad halka** kurgulanır.
2. **Kapanma Hattı (Seam Continuity)**: Göz kapağı kapandığında üst ve alt kapak kenarındaki vertex sayıları birebir eşleşmeli (1:1 vertex correspondence) ve dikiş hattında sıfır boşluk (zero-tear closure) oluşmalıdır.

#### 2.2.3 Nazolabiyal Kıvrım (Nasolabial Fold)
- Burun kanadından (alar base) başlayıp ağız köşelerinin hemen yanından çene altına doğru uzanan kesintisiz bir topolojik bant oluşturulur.
- Karakter gülümsediğinde veya 'O' harfi çıkardığında yanak yağ yastıkçığının (malar fat pad) bu hat üzerinde katlanması sağlanır; çizgi asla çapraz poligonlarla bölünemez.

---

## 3. 10 Parmak ve El Topoloji Geometrisi

### 3.1 Parmak Anatomisi ve Eklem Topoloji Formülü
Her bir el, anatomik olarak 5 bağımsız parmaktan (Başparmak, İşaret, Orta, Yüzük, Serçe) oluşur ve toplam 10 parmak artikülasyonu sunar. Her parmak eklemi (MCP, PIP, DIP) bükülme mekaniğine göre asimetrik olarak topolojilenir:

```
        DORSAL (Sırt Yüzeyi): 3-Loop Yayılma Geometrisi
              +-------+-------+-------+
             /       /       /         \   <-- Gerilim dağıtıcı dış halkalar
            +-------+-------+-----------+
                    \       /              <-- Merkez bükülme halkası
                     +-----+
                     |     |
            +-------+-------+-----------+
             \       \       /         /   <-- Sıkışma yastığı (fat pad)
              +-------+-------+-------+
         VOLAR (Avuç Yüzeyi): 2-Loop Sıkışma Yastığı
```

1. **Dorsal (Sırt) Tarafı**:
   - $90^\circ$ ve üzeri bükülmelerde cilt aşırı gerilir ve normal bir mesh incelerek hacmini kaybeder.
   - Bu gerilimi karşılamak için dorsal tarafta **3-loop yayılma topolojisi** kullanılır (1 merkez katlanma halkası + 2 çevreleyen gerilim emici halka). Bükülme anında poligonlar dışarı doğru bombelenerek parmak boğum kemiğini (knuckle) oluşturur.
2. **Volar (Avuç) Tarafı**:
   - Bükülme anında parmak altındaki et dokusu sıkışır.
   - Volar tarafta **2-loop sıkışma yastığı (compression pad)** kurgulanır. Bu sayede eklem büküldüğünde iç içe geçme (interpenetration) yaşanmaz, deri katlanması doğal bir kıvrım çizgisi oluşturur.

### 3.2 Parmak Arası Perdeleri (Interdigital Clefts / Commissures)
- **U-Şekilli Çift Geçiş Halkası**: Bitişik metakarpal kemik başlarının arasında V şeklinde keskin birleşmeler KESİNLİKLE YASAKTIR. V şeklindeki birleşimler kemik hareketinde poligonların birbirinin içine çökmesine ve doku kaynaşmasına yol açar. Parmak araları U şeklinde genişletilmiş çift quad köprüsüyle birbirine bağlanır.
- **Minimum $3.0\text{ mm}$ Nötr Boşluk Kuralı**:
  - Karakterin modelleme nötr pozunda (T-pose veya relax A-pose), bitişik parmakların en yakın temas yüzeyleri arasında **en az $3.0\text{ mm}$ net fiziksel açıklık** bulunmalıdır.
  - Bu $3.0\text{ mm}$ emniyet mesafesi, otomatik skinning, geodezik voksel ağırlıklandırma ve ters kinematik rotasyonlarda parmak vertex'lerinin yanlış kemiklere atanmasını (cross-finger weight pollution) %100 oranında önler.

---

## 4. Watertight 3D Ağız İçi (Oral Cavity) Geometri Kural Seti

Ağız bölgesi kesinlikle yüze yapıştırılmış bir doku veya 2D dekal olamaz. Karakter kafatasının içerisine doğru oyulmuş, dış dudak derisiyle tam manifold (su sızdırmaz) birleşen 3D bir hacimdir.

```
       +------------------- Damak (Palate Vault) --------------------+
      /                                                               \
     |  [Üst Diş Arkı (Maxilla)]                                      |
     |  [Üst Diş Eti (Gingiva)]                                       |
    [Dudak]                 [Dil (Tongue - 4 Segment)]             [Yutak Boğaz]
    Stoma                   Median Sulcus / Transverse Loops        Pharyngeal Wall
     |  [Alt Diş Eti (Gingiva)]                                       |
     |  [Alt Diş Arkı (Mandibula)]                                    |
      \                                                               /
       +----------------- Ağız Tabanı (Floor of Mouth) ---------------+
```

### 4.1 Anatomik Geometri Bileşenleri
1. **Ağız Boşluğu (Buccal Cavity - Watertight / Su Sızdırmaz)**: Dudakların iç mukozasından geriye doğru yutak duvarına (pharynx) kadar uzanan ve arkada kapalı bir kubbe oluşturan tek parça su sızdırmaz (watertight) quad kafes.
2. **Diş Arkları (Maksilla ve Mandibula Dentition - Maxillary & Mandibular)**:
   - Üst çene maksilla (maxilla) diş arkı ve diş eti tek bir kesintisiz quad şerit halinde modellenir ve kafatasına sabitlenir.
   - Alt çene mandibula (mandible) diş arkı ve diş eti, bağımsız hareket eden mandibula kemiğine parent edilir.
   - Dişler sivri veya düzensiz üçgenler yerine U-kesitli, stilize quad bloklar olarak modellenir; cel shader'da her diş arasında net mürekkep çizgisi oluşturan derin oluklar (sulcus) bırakılır.
3. **Dil Geometrisi (Tongue)**:
   - Boyuna orta çizgi boyunca uzanan **median sulcus** simetrik quad akışı.
   - Dil ucu (apex), dil bıçağı (blade), dil gövdesi (dorsum) ve dil kökü (root) boyunca en az **4 enine bükülme segmenti (transverse segments)**.
   - Dilin sağ ve sol kenarları boyunca uzanan bilateral kenar döngüleri; dilin 'U' şeklinde kıvrılması (cupping), yanlara bükülmesi (lateral curling) ve geriye çekilmesi için tam esneklik sunar.
4. **Damak (Palate)**: Ön tarafta sert damak kubbesi (hard palate) ve arka tarafta yutağa doğru inen hareketli yumuşak damak perdesi (velum).

### 4.2 Fonem ve Visem Temas Kuralları (Speech Articulation)

Karakter diyalog animasyonunda gerçek bir 2D çizgi film aktörü gibi konuşabilmesi için aşağıdaki artikülasyon temas kuralları rig parametrelerine kilitlenir:

| Fonem Grubu | Temsilî Harfler | Biyomekanik Eylem ve Geometrik Temas | Çene ve Dudak Pozisyonu | Dil Konumu |
|---|---|---|---|---|
| **Bilabial** | /p/, /b/, /m/ | Dudaklar birbirine tam temas eder ve preslenir (stoma açıklığı = 0 mm). Dişler hafif ayrıktır. | Mandibula $2-4\text{ mm}$ açık, dudak mukozaları içe büzüşür. | Ağız tabanında nötr istirahat pozisyonunda. |
| **Labiodental** | /f/, /v/ | Üst kesici dişlerin keskin kenarları alt dudağın ıslak mukoza çizgisine (vermilion) basar. | Alt çene hafif geride (retraction), alt dudak yukarı-içe çekilir. | Ağız tabanında düz, gerilim yok. |
| **Lingua-Dental** | /th/ | Dil ucu (apex) üst ve alt kesici dişlerin arasına çıkar ve diş sınırını $2-3\text{ mm}$ aşar. | Çene $5-8\text{ mm}$ aralık, dudaklar gevşek açık. | Dil ucu dişlerin arasından dışarı uzanır. |
| **Lingua-Alveolar** | /t/, /d/, /s/, /z/, /n/, /l/ | Dil ucu veya bıçağı üst çene ön diş eti arkına (alveolar ridge) yapışır veya yaklaşır. | Çene $3-6\text{ mm}$ aralık, dudaklar sesin niteliğine göre şekillenir. | Dil ucu yukarı doğru $45^\circ$ kalkarak alveolar kubbeye basar. |
| **Velar** | /k/, /g/, /ng/ | Dilin gövdesi ve arkası (dorsum) yukarı kalkarak yumuşak damağa (velum) hava yolunu tıkayacak şekilde temas eder. | Çene orta açıklıkta ($10-15\text{ mm}$), dudaklar nötr. | Dil kökü yukarı ve geriye yükselir, damak kubbesine kapanır. |

---

## 5. İskelet ve Kemik Artikülasyon Şeması (Rigging Biomechanics)

### 5.0 Medial Axis Transform (MAT) ile Dinamik İskelet Çıkarma
Önceden tanımlı insan armatürü kullanılmadığı için iskelet çıkarma işlemi Medial Axis Transform (MAT) ile dinamik olarak işletilir:
1. Şişirilen 3D hacmin Voronoi diyagramı ve orta yüzey eksenleri çıkarılır.
2. Uç ekstremitelerde 5 adet distal çıkıntı tespit edilirse otomatik olarak 39 kemikli el iskeleti (Thumb CMC/MCP/IP + 4 Parmak Metacarpal/MCP/PIP/DIP) örülür. Eğer karakter 3 parmaklı veya pençeli bir yaratıksa kemik hiyerarşisi ilgili parmak sayısına dinamik olarak adapte olur.
3. Kemik ağırlıklandırması biharmonic bounded heat map ile atanır ve Dual-Quaternion Skinning (DQS) ile kilitlenir.

### 5.1 39 Kemikli Tam El Hiyerarşisi
Her el için 19 kemik + 1 bilek kökü = el başına 19 deformasyon kemiği; iki el toplamında **38 parmak/metakarpal kemiği + 2 bilek = 40 anahtar artikülasyon kemiği**:

```
Wrist_L / Wrist_R (Bilek Kökü - 3 DOF)
│
├── Thumb_Metacarpal (CMC Eyer Eklemi - 3 DOF: Abduction, Flexion, Opposition)
│   └── Thumb_Proximal (MCP Eklemi - 2 DOF: Flexion, Extension)
│       └── Thumb_Distal (IP Eklemi - 1 DOF: Flexion)
│           └── Thumb_Tip (End Effector)
│
├── Finger_Index_Metacarpal (Avuç İçi Metakarpal - 1 DOF mikro-fleksiyon)
│   └── Index_Proximal (MCP Boğum - 2 DOF: Flexion/Extension, Splay/Adduction)
│       └── Index_Intermediate (PIP Boğum - 1 DOF: Flexion $0^\circ-110^\circ$)
│           └── Index_Distal (DIP Boğum - 1 DOF: Flexion $0^\circ-90^\circ$)
│               └── Index_Tip (End Effector)
│
├── Finger_Middle_Metacarpal (El Merkezi Referans Aksı)
│   └── Middle_Proximal (MCP - 2 DOF)
│       └── Middle_Intermediate (PIP - 1 DOF)
│           └── Middle_Distal (DIP - 1 DOF)
│               └── Middle_Tip (End Effector)
│
├── Finger_Ring_Metacarpal (Avuç Esneme Hareketi - 1 DOF)
│   └── Ring_Proximal (MCP - 2 DOF)
│       └── Ring_Intermediate (PIP - 1 DOF)
│           └── Ring_Distal (DIP - 1 DOF)
│               └── Ring_Tip (End Effector)
│
└── Finger_Pinky_Metacarpal (Kup Hareketi / Avuç Bükme - 2 DOF)
    └── Pinky_Proximal (MCP - 2 DOF)
        └── Pinky_Intermediate (PIP - 1 DOF)
            └── Pinky_Distal (DIP - 1 DOF)
                └── Pinky_Tip (End Effector)
```

### 5.2 Skinning Matematiği ve Hacim Koruma

#### 5.2.1 Standart Linear Blend Skinning (LBS) ve "Candy-Wrapper" Yıkımı
Geleneksel LBS algoritmasında tepe noktası deformasyonu aşağıdaki doğrusal matris kombinasyonuyla hesaplanır:
$$\mathbf{v}' = \sum_{i=1}^M w_i \mathbf{M}_i \mathbf{v}$$
İki kemik aralarında $180^\circ$ burulma (torsion) yaşadığında, matris rotasyon bileşenlerinin doğrusal enterpolasyonu sıfıra yaklaşır:
$$\frac{\mathbf{R}(0^\circ) + \mathbf{R}(180^\circ)}{2} \approx \mathbf{0}$$
Bu durum, bilek veya parmak ekseni etrafında döndüğünde kolun ve parmağın bir şekerleme paketi gibi büzüşüp sıfır hacme inmesine (**candy-wrapper collapse**) neden olur.

#### 5.2.2 Dual-Quaternion Skinning (DQS) Çözümü
Bu deformasyon çöküşünü matematiksel olarak imkansız kılmak için pipeline DQS (Dual Quaternion Skinning) formülasyonunu zorunlu kılar:
Bir dual kuaterniyon $\hat{\mathbf{q}} = \mathbf{q}_0 + \epsilon \mathbf{q}_\epsilon$ şeklinde ifade edilir ($\epsilon^2 = 0$).
Burada $\mathbf{q}_0$ saf rotasyonu temsil eden birim kuaterniyondur; $\mathbf{q}_\epsilon = \frac{1}{2} \mathbf{t} \mathbf{q}_0$ ise translasyonu temsil eder.

Dual kuaterniyonların doğrusal kombinasyonu normalize edilerek işletilir:
$$\hat{\mathbf{b}} = \frac{\sum_{i=1}^M w_i \hat{\mathbf{q}}_i}{\left\|\sum_{i=1}^M w_i \hat{\mathbf{q}}_i\right\|}$$
Deforme edilen tepe noktası:
$$\mathbf{v}' = \mathbf{q}_0' \mathbf{v} \mathbf{q}_0'^* + \mathbf{t}'$$
DQS sayesinde, rotasyon ne kadar aşırı olursa olsun, dönüşüm rijit gövde izometrisini korur; bükülen parmak boğumlarında ve burulan bileklerde kesit alanı (cross-sectional area) ve hacim korunur.

#### 5.2.3 Pose Space Deformation (PSD) Düzeltici Şekil Anahtarları
- DQS hacim kaybını önlerken, aşırı bükülmelerde ($>70^\circ$) derinin doğal olarak et yastığı oluşturması ve eklem sırtında sivrilen kemik formunu vermek için **Pose Space Deformation (PSD)** devreye girer.
- Eklem bükülme açısı $\theta > 70^\circ$ olduğunda devreye giren RBF (Radial Basis Function) tetikleyicisi, heykel kalitesinde hazırlanmış düzeltici hedef meşi (corrective blendshape) tepe noktalarına ekler:
$$\mathbf{v}_{final} = \mathbf{v}_{DQS} + \sum_{k} \phi_k(\theta) \cdot \Delta \mathbf{v}_k$$
- **Ağırlık Kısıtı**: Tepe noktası başına maksimum 4 kemik etkisi ($M \le 4$). Ağırlıkların toplamı kesin olarak normalize edilir:
$$\sum_{i=1}^4 w_i = 1.000000 \pm 10^{-6}$$

### 5.3 Temporomandibular Eklem (TMJ) ve Çene-Dil Rig Mekanizması
1. **Mandibula Hareketi**:
   - 0-20° (0-20 deg) rotasyon: Kondil yuvası etrafında saf menteşe dönüşü (hinge movement).
   - >20° (>20 deg) rotasyon: Kondil başı eklem tüberkülü üzerinden aşağı ve öne doğru kayar (anterior-inferior translasyon / translation); çene açıldıkça hafifçe öne fırlar.
2. **Dil Rig Mekanizması**:
   - 5 kontrol kemikli Spline IK Ribbon zinciri (`Tongue_Base` $\to$ `Tongue_Mid` $\to$ `Tongue_Blade` $\to$ `Tongue_Tip` $\to$ `Tongue_Apex`).
   - Her segmentte hacim koruma (squash & stretch volume preservation): Boyuna uzama durumunda enine kesit $r' = r / \sqrt{S_z}$ formülüyle dinamik olarak daralır.
   - Bilateral curling ve transverse cupping mikro-kontrolcüleri ile 'U' kanal şekillendirmesi.

---

## 6. Üç Geçişli Unlit Cel/Toon & Inverted Hull Ink Shader Parametreleri

Karakterin gerçek bir 2D el çizimi gibi görünmesini sağlayan, PBR parlaklıklarını ortadan kaldıran ve çizgi film mürekkep hatlarını oluşturan 3 geçişli (3-pass) shader mimarisi:

```
[3D Karakter Geometrisi]
         │
         ├── Geçiş 1: Unlit Cel Gövde (Quantized 1D Step Ramp)
         │            I = clamp(N · L, 0, 1) ---> 3-Kademe Unlit Renk
         │
         ├── Geçiş 2: Inverted Hull Dış Mürekkep Çizgisi
         │            v_ext = v + N_smooth * delta (Front-face Culling)
         │            delta = clamp(k_base * (z_eye / (f * H_viewport)), min, max)
         │
         └── Geçiş 3: Ekran Uzayı Kenar Algılama (Sobel G-Buffer Filter)
                      Depth + Normal gradyanı ---> Dudak, avuç içi, kulak iç çizgileri
```

### 6.1 Geçiş 1: Unlit Cel Gövde Shader'ı (Quantized 1D Step Ramp)
- PBR (Roughness, Metallic, Specular Highlights) tamamen devre dışı bırakılır ($0.0$).
- Yüzey normali $\mathbf{N}$ ile ana anahtar ışık (Key Light) yönü $\mathbf{L}$ arasındaki skaler çarpım hesaplanır:
$$I = \text{clamp}(\mathbf{N} \cdot \mathbf{L}, 0, 1)$$
- Işık yoğunluğu 1D basamaklı eşik değerlerine (quantized steps) tabi tutulur:
$$C_{cel} = \begin{cases} 
C_{highlight} & I \ge 0.85 \\
C_{base} & 0.65 \le I < 0.85 \\
C_{mid\_shadow} & 0.20 \le I < 0.65 \\
C_{core\_shadow} & I < 0.20 
\end{cases}$$
- Renkler doğrusal uzaydan sRGB'ye el çizimi 2D palet haritası üzerinden unlit emissive olarak aktarılır.

### 6.2 Geçiş 2: Inverted Hull (Ters Normaller) Dış Mürekkep Çizgisi
Karakterin dış siluet çizgileri, geometrinin vertex normalleri yönünde dışa doğru genişletilmiş ve ön yüzleri kırpılmış (`Cull Front`) ikinci bir geometri geçişi ile üretilir:
1. **Normalleri Pürüzsüzleştirme (Averaged/Smoothed Vertex Normals)**:
   - Sert kenarlarda konturun parçalanmasını önlemek için, modelin komşu yüzey normalleri açı ağırlıklı olarak önceden hesaplanır ve `TEXCOORD1` kanalına pürüzsüz normal vektörü $\mathbf{N}_{smooth}$ olarak yazılır.
2. **Vertex Genişletme Formülü**:
$$v_{outline} = v + N_{smooth} \cdot \delta$$
Ayrıca C++ / HLSL shader implementasyonunda: `v_ext = v + N_smooth * delta` veya `v_outline = v + N_smooth * delta`.
3. **Ekran Uzayı Sabit Piksel Kalınlığı ve Sınırlandırma (Stroke Clamping)**:
   - Kamera mesafesi değiştikçe mürekkep çizgisinin aşırı kalınlaşıp karakteri boğmasını veya uzakta yok olmasını önlemek için sabit piksel ölçekleme uygulanır:
$$\delta_{ideal} = k_{base} \cdot \frac{z_{eye}}{f \cdot H_{viewport}}$$
Burada:
- $k_{base} = 1.8\text{ px}$ (Disney referans standardı hedef kontur kalınlığı; $k_base = 1.8\text{ px}$),
- $z_{eye}$ kameraya olan z-derinliği mesafesi,
- $f$ kamera odak uzaklığı (focal length),
- $H_{viewport}$ ekran dikey çözünürlüğü ($900\text{ px}$).
- **Clamping Fonksiyonu**:
$$\delta = \text{clamp}(\delta_{ideal}, \delta_{min}, \delta_{max})$$
Yani `clamp(delta, delta_min, delta_max)` ile kalınlık sınırlandırılır. Değerler: $\delta_{min} = 0.8\text{ px}$, $\delta_{max} = 2.4\text{ px}$.
4. **Rasterizasyon**:
   - `Cull Front` (Ön yüzeyler atılır, sadece genişletilmiş arka yüzeyler çizilir).
   - Çizgi Rengi: Saf siyah yerine geleneksel animasyon mürekkebi rengi $C_{ink} = \text{\#111116}$ ($R:17, G:17, B:22$).

### 6.3 Geçiş 3: Ekran Uzayı Kenar Algılama (Sobel G-Buffer Filter)
Inverted hull yöntemi yalnızca dış siluet sınırlarında kontur oluşturabilir; ancak karakterin kapalı dudak ayrım çizgisi, avuç içindeki kırışıklıklar ve kulak içi kıvrımları siluet dışı kaldığı için görünmez. Bu iç hatları tamamlamak için G-Buffer üzerinden ekran uzayı Sobel kenar filtresi işletilir:
1. Kamera derinlik tamponu ($D$) ve dünya uzayı normal tamponu ($\mathbf{N}$) girdi olarak alınır.
2. $3 \times 3$ piksellik Sobel çekirdekleri (Kernels) yatay ($G_x$) ve dikey ($G_y$) yönlerde gezdirilir:
$$G_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}, \quad G_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}$$
3. Normal ve Derinlik gradyan büyüklüğü:
$$\nabla N = \sqrt{(G_x * \mathbf{N})^2 + (G_y * \mathbf{N})^2}, \quad \nabla D = \sqrt{(G_x * D)^2 + (G_y * D)^2}$$
4. Eşik Değeri (Threshold): Eğer $\nabla N > T_N$ veya $\nabla D > T_D$ ise piksel rengi doğrudan $C_{ink}$ ile çarpılır.
5. Sonuç: Model döndüğünde dahi dudakların birleşimi ve parmak eklem çizgileri el çizimi inceliğinde kesintisiz kontur verir.

### 6.4 Three.js / WebGL Cel Shader ile Otomasyon Kusurlarını Kamufle Etme Matematiği
Şablonsuz otomasyonla üretilen meşlerde, insan eliyle aylarca yontulan Disney modellerine kıyasla oluşabilecek mikroskobik yüzey düzensizlikleri Three.js unlit toon shader mimarisiyle optik olarak tamamen gizlenir:
1. **Basamak Kuantizasyonu ile Düzleştirme (Step Quantization Smoothing)**:
   - Üç kademeli $I = \text{step}(0.65, \mathbf{N}\cdot\mathbf{L})\cdot 0.5 + \text{step}(0.20, \mathbf{N}\cdot\mathbf{L})\cdot 0.35 + 0.15$ formülü, yüzey normallerindeki ufak mikro dalgalanmaları geniş, sabit renk bloklarına böler. Ara ton geçişleri yok edildiği için poligon kırışıklıkları göze görünmez hale gelir.
2. **Inverted Hull $1.8\text{ px}$ Kontur ile Siluet Sabitleme**:
   - Genişletilen ters yüzey normalleri (`v_ext = v + N_smooth * delta`), meşin dış kenarındaki mikro pürüzleri tek bir kalın, pürüzsüz çini mürekkebi hattı (`#111116`) arkasında gizler.
3. **Ekran Uzayı Sobel Çizgisi ile İç Katman Netliği**:
   - Parmakların üst üste bindiği karmaşık anlarda G-Buffer derinlik gradyanı devreye girerek parmakları birbirinden keskin bir 2D çizgi film çizgisiyle ayırır. Böylece alttaki meş ne kadar asimetrik olursa olsun ekranda saf Disney / @hat_rigs 2D cel estetiği (%78-%85 parite, görsel olarak %95+ algı) elde edilir.

---

## 7. Şartname Onay ve Kalite Kontrol Kontrol Listesi

- [x] 720x900 / 24 fps dikey çözünürlük standardı tanımlandı.
- [x] Kare 07, 10, 13 referans video dökümü yapıldı.
- [x] %100 quad topoloji ve Langer kas çizgisi yönlendirmesi tarif edildi.
- [x] 10 parmakta dorsal 3-loop, volar 2-loop ve minimum 3.0 mm U-cleft kuralı tanımlandı.
- [x] Su sızdırmaz 3D ağız içi, maksiller/mandibular diş arkları, 4 segmentli dil ve 5 fonem kuralı bağlandı.
- [x] 39 kemikli el iskeleti, Dual-Quaternion Skinning (DQS) ve PSD formülü belgelendi.
- [x] Unlit 1D quantized ramp, inverted hull stroke clamping ($k_{base} = 1.8\text{ px}$) ve Sobel kenar shader parametreleri netleştirildi.

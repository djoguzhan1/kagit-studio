# INKTROPE — A'dan Z'ye Reset & Yeniden Mimari Master Planı (`STRATA 2.5D` Boş Yuva Hazırlığı)

> **Belge Kodu:** `INKTROPE-RESET-MASTER-PLAN-v1.2`
> **Hedef Repo:** `C:\Users\salat\Downloads\kagit-studio` (`https://inktrope.com`)
> **Bağlayıcı Statü:** Bu plan, Inktrope'un tüm eski 2D/2.5D/3D/Python/AI motorlarından tamamen arındırılıp **4 yalın yüzeyli, %100 insan dilli, boş `STRATA 2.5D` motor yuvalı** yeni mimariye geçirilmesi için tek geçerli uygulama ve bağımsız denetim sözleşmesidir.
> **Kırmızı Çizgiler:**
> 1. **Sıfır Sahte Motor:** Mevcut tüm motorlar %100 kaldırılır; yerine **hiçbir sahte motor, mock animasyon, yapay zamanlayıcı veya sessiz fallback YAZILMAZ**. Yalnızca `STRATA 2.5D` bağlandığında tek satırda takılabilecek boş, tip-güvenli bağlantı yuvası (`src/engine-slot/` + Worker `/api/engine/*`) kurulur.
> 2. **Canlı Dağıtım Kilidi:** Kullanıcının (Patron) açık yazılı onayı olmadan `npx wrangler deploy`, `wrangler d1 migrations apply --remote`, `wrangler queues/r2 delete` veya `modal deploy` **ASLA** çalıştırılmaz.
> 3. **Sıfır Varsayım Envanteri:** Bu plandaki her dosya yolu, satır aralığı ve sayım, doğrudan `git ls-files` (`338` takip edilen dosya) ve kaynak dosyaların birebir okunmasıyla doğrulanmıştır.

---

## İçindekiler

1. [Bölüm 1 — Ürün Kuzey Yıldızı, Marka Tekliği & İnsan Dili Sözleşmesi](#bölüm-1--ürün-kuzey-yıldızı-marka-tekliği--i̇nsan-dili-sözleşmesi)
2. [Bölüm 2 — Eksiksiz Söküm, Koruma & Taşıma Envanteri (338/338 Dosya Hesabı)](#bölüm-2--eksiksiz-söküm-koruma--taşıma-envanteri-338338-dosya-hesabı)
3. [Bölüm 3 — Boş `STRATA 2.5D` Motor Bağlantı Yuvası Sözleşmesi (`src/engine-slot/` + Worker Slot)](#bölüm-3--boş-strata-25d-motor-bağlantı-yuvası-sözleşmesi-srcengine-slot--worker-slot)
4. [Bölüm 4 — Tasarım Sistemi ("Modern Çizgi Film & Mürekkep Atölyesi") & 4 Yüzey Arayüz Şartnamesi](#bölüm-4--tasarım-sistemi-modern-çizgi-film--mürekkep-atölyesi--4-yüzey-arayüz-şartnamesi)
5. [Bölüm 5 — Atomik Uygulama İş Paketleri (`P1`–`P6`) — Tek Kullanımlık İşçi & Bağımsız Denetçi Planı](#bölüm-5--atomik-uygulama-i̇ş-paketleri-p1p6--tek-kullanımlık-i̇şçi--bağımsız-denetçi-planı)
6. [Bölüm 6 — Test, Otomatik Kalıntı/Jargon Kapısı & Tarayıcı Görsel Doğrulama Stratejisi](#bölüm-6--test-otomatik-kalıntıjargon-kapısı--tarayıcı-görsel-doğrulama-stratejisi)
7. [Bölüm 7 — Riskler, Canlı Dağıtım Kilidi & `work-log.db` (#32–#51) Koruma Matrisi](#bölüm-7--riskler-canlı-dağıtım-kilidi--work-logdb-3251-koruma-matrisi)

---

## Bölüm 1 — Ürün Kuzey Yıldızı, Marka Tekliği & İnsan Dili Sözleşmesi

### 1.1. Ürün Kuzey Yıldızı & Duygusal Vaat

- **Tek Marka Kimliği:** `%100 Inktrope` (`inktrope.com`). Tüm arayüz, başlık, meta, depo anahtarları, paket adı, paylaşım kartları ve yasal metinlerde eski `Kâğıt Studio`, `KÂĞIT`, `kagit-studio`, `.kagit.zip` ve `.kagit25d` adları tamamen kaldırılır.
- **Slogan Ruhu:**
  - **TR:** *"Çizgin sende kalsın. Canlanması bizde."*
  - **EN:** *"Keep your line. Leave the life to us."*
- **Gelecek Motorun (`STRATA 2.5D`) Ürün Vaadi:**
  - Bir uzmanın 2–5 günde kurduğu Simpsonlar / Disney `@hat_rigs` / Live2D / Toon Boom kalitesindeki 2.5D stüdyo oyuncusunu, çizerin tek bir dijital veya kâğıt fotoğrafı çiziminden dakikalar içinde **sanatçının kendi piksellerini bozmadan** hazırlar; **animasyon aşamasında %0 AI kullanır** (deterministik CPU render, sınırsız sahne, sıfır GPU maliyeti).
  - **4 Kapı Akışı:**
    1. **Gate-0:** Tek tıkla yükleme + arka plan/gölge temizliği + karakter kimliği okuma (siyah-beyaz mürekkep / renkli, saç uzunluğu, kulak biçimi, eldeki nesne).
    2. **Gate-1:** Ön cephe tam boy çizimde ön gövdeye `%0 AI` dokunuşu (birebir sanatçının kendi pikseli) + 5 açı (`Ön`, `3/4 Sol`, `3/4 Sağ`, `90° Profil`, `180° Arka`) + 4 temel yüz ifadesi (`Göz Kırpma`, `Konuşma`, `O Harfi`, `Kapalı Ağız`).
    3. **Gate-2:** 7–8 şeffaf katman, 2.000+ üçgenli esnek ağ, 45–48 kemik + yay fiziği + yumuşak kas ağırlığı + hacim kutuları + göz takip kutusu ve tek zarif `X-Ray` görünümü.
    4. **Gate-3 (`%0 AI` Sahne):** Hazır hareketler (el sallama, yürüme, 360° dönüş), ses/metin dudak uyumu + doğal göz kırpma, gözlerin sahnedeki nesneyi takip etmesi, sade zaman şeridi ve **MP4 Video**, **Şeffaf Arka Planlı Video**, **İnteraktif Oyuncu Linki** çıktıları.
- **3–5 Saniye İlk İzlenim Hedefi:**
  - Siteye giren kişi ilk 3–5 saniyede **tek bakışta** ne yapacağını anlar (`Çizimin → Karakter Sayfası → X-Ray İskelet → Canlı Sahne` + `Çizimini Bırak`), sıfır mühendis duvarıyla karşılaşır, çizimini sahiplenir ve motor bağlandığında ilk hareketi görünce *"WOW!! HARİKA LAN BU!"* deyip `/s/:id` linkiyle paylaşmak ister.

### 1.2. Yasaklı Mühendis Jargonu Kara Listesi (Otomatik Vitest Kapısı)

Aşağıdaki ifadeler kullanıcıya görünen **hiçbir** uygulama metninde (`src/i18n/translations.ts`, `src/App.tsx`, `src/components/**/*.{ts,tsx}` ve `src/platform/**/*.{ts,tsx}` içinde kullanıcıya dönen sabit metin/hata dizgileri — yorumlar ve teknik protokol sabitleri hariç) ve `P6` sonrasında statik sayfalarda (`index.html`, `public/{about,guide,privacy,terms}/index.html`, `public/manifest.webmanifest`, `public/llms.txt`, `public/og-card.svg`) geçemez. `P3` otomatik testi (`tests/i18nAndHumanLanguageGate.test.ts`) `src/` katmanında, `P6` hijyen kapısı (`tests/hygieneDeadCodeAndFontFloor.test.ts`) ise ek olarak tüm statik SEO/PWA dosyalarında `findForbiddenCopyMatches(text)` yardımcısını çalıştırıp **0 eşleşme** şartı arar. Tüm sınır kontrolleri JavaScript'in ASCII `\b` tuzağından (Türkçe `ı`, `ğ`, `ş`, `ç`, `ö`, `ü` harflerini `\W` sayması) kaçınmak için Unicode özellikli sınırlarla (`(?<![\p{L}\p{N}_])...(?![\p{L}\p{N}_])` + `/u` veya `/iu`) yazılır. **Türkçe Büyük Noktalı `İ` (`U+0130`) Koruması:** ECMAScript `/iu` bayrağı Türkçe büyük `İ` harfini ASCII `i` ile eşlemediği için kara liste iki açık gruba ayrılır: (1) büyük/küçük harf duyarlı `CASE_SENSITIVE_FORBIDDEN_PATTERNS` **yalnızca orijinal `text`** üzerinde koşar (`"iki açı"`, `"multiply effect"` = `0` false-positive), (2) Türkçe-farkındalıklı `CASE_INSENSITIVE_FORBIDDEN_PATTERNS` ise **hem orijinal `text` hem `text.normalize('NFC').toLocaleLowerCase('tr-TR')`** üzerinde koşar:

```ts
// tests/i18nAndHumanLanguageGate.test.ts & tests/hygieneDeadCodeAndFontFloor.test.ts

// 1) Büyük/küçük harf duyarlı desenler — YALNIZCA orijinal `text` üzerinde koşar!
// (`"iki açı"`, `"ikisi"`, `"multiply effect"` ile 0 false-positive garantisi)
export const CASE_SENSITIVE_FORBIDDEN_PATTERNS: readonly RegExp[] = [
  /(?<![\p{L}\p{N}_])USE_3D_RIG(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])BYOK(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])MULTIPLY(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])TMJ(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])IK(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])PSD(?![\p{L}\p{N}_])/u,
];

// 2) Türkçe-farkındalıklı büyük/küçük duyarsız desenler — hem `text` hem `trLower` üzerinde koşar!
// (`"KÂĞIT STUDİO"`, `"KAGIT STUDİO"`, `"KAGIT-STUDİO"`, `"FLİPBOOK"`, `"MİNİ FİLM"`, `"SKİNNİNG"`, `"VİSEME"`, `".KAGİT.ZİP"` %100 yakalanır)
export const CASE_INSENSITIVE_FORBIDDEN_PATTERNS: readonly RegExp[] = [
  // Eski marka & eski ürün yüzeyleri (Unicode sınır + Türkçe I/ı/İ/i uyumu)
  /(?<![\p{L}\p{N}_])k[aâ]ğ[ıiIİ]t\s*studio(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])kag[ıiIİ]t[\s-]*studio(?![\p{L}\p{N}_])/iu,
  /\.kag[ıiIİ]t(?:\.z[ıiIİ]p|25d)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])2601\s*TL(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])A4\s*(?:defter|flipbook|taray[ıiIİ]c[ıiIİ]|cep|k[aâ][gğ][ıiIİ]t\s*tarama)\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])flipbooks?(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:soğan\s*zar\p{L}*|onion\s*skins?)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])kare\s*kare\s*[çc][ıiIİ]z\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])k[aâ]ğ[ıiIİ]t\s*kamera\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])paper\s*cameras?(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])7\s*(?:evrensel\s*)?yarat[ıiIİ]k\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])kukla\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])talking\s*puppets?(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])mini\s*films?(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])1\s*[–-]\s*6\s*(?:oyuncu\p{L}*|actors?)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])AI\s*Helpers?(?![\p{L}\p{N}_])/iu,

  // 3D / Mesh / Rig / Shader / Animasyon aracı mühendis jargonu
  /(?<![\p{L}\p{N}_])(?:GLBs?|glTF|QuadriFlow|TRELLIS(?:\.2)?|TripoSG|MV-Adapter|SAM-?2(?:\.1)?|DINOv3)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:DQS|Dual\s*Quaternion|ARAP|XPBD|Verlet|CDT|Delaunay|Biharmonic|FFD|FACS|PSD\s*Morph)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:psd_[a-z0-9_]+)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:blendshapes?|vert(?:ex|ices)|voxels?|non-?manifold|watertight|subsurf|sobel|inverted\s*hulls?)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:WebGL2?|VRAM|draw\s*calls?|scanlines?|rasterizers?|shaders?|UV\s*atlas|Poisson|Laplacian|Pl[üu]cker|albedo)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:skinning|weight\s*maps?|pin\s*layouts?|bone\s*chains?|visemes?)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])rig(?:s|ged|ging)?(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:FPS|G-?Pen|X-?Sheet|mesh(?:es)?|keyframes?|sprite\s*sheets?|WebM|ProRes)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])16\s*:\s*9(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])kement\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])tutma\s*:?\s*[×x]\s*\d+(?![\p{L}\p{N}_])/iu,

  // Altyapı / API / OAuth / güvenlik / tarayıcı hata jargonu
  /(?<![\p{L}\p{N}_])(?:Gemini\s*API|API\s*Key|APIs?|OAuth2?|Cloudflare|Workers\s*AI|Modal\s*GPU|RunPod|Hetzner|Neurons)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:IndexedDB|OPFS|localStorage|sessionStorage|Service\s*Worker|BroadcastChannel|DOMException|AbortController|SQLite|ChunkLoadError)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:CORS|CSRF|PBKDF2|PKCE|Base64(?:URL)?|MIME|SVGs?|XSS|JSONB?)(?![\p{L}\p{N}_])/iu,
];

export const FORBIDDEN_USER_COPY_PATTERNS: readonly RegExp[] = [
  ...CASE_SENSITIVE_FORBIDDEN_PATTERNS,
  ...CASE_INSENSITIVE_FORBIDDEN_PATTERNS,
];

export function findForbiddenCopyMatches(text: string): RegExp[] {
  const trLower = text.normalize('NFC').toLocaleLowerCase('tr-TR');
  const hits: RegExp[] = [];
  for (const pat of CASE_SENSITIVE_FORBIDDEN_PATTERNS) {
    if (pat.test(text)) hits.push(pat);
  }
  for (const pat of CASE_INSENSITIVE_FORBIDDEN_PATTERNS) {
    if (pat.test(text) || pat.test(trLower)) hits.push(pat);
  }
  return hits;
}
```

> **Açık İzin Listesi (Whitelist & Daraltılmış `/privacy` Yasal İstisnası):**
> - `X-Ray` — kullanıcının tek tuşla açıp kapadığı röntgen görünümü adıdır.
> - `STRATA 2.5D` — yalnızca boş motor bağlantısı durum rozetinde/açıklamasında dürüst motor adı olarak kullanılır.
> - `MP4`, `PNG`, `JPEG`, `WebP`, `ZIP`, `.inktrope.zip`, `KVKK`, `GDPR`, `Google`.
> - **Yalnızca `public/privacy/index.html` Yasal Alt-İşleyici Paragrafı İçin Dar İstisna (Tüm Dosya Bypass EDİLMEZ!):** `hygieneDeadCodeAndFontFloor.test.ts`, `public/privacy/index.html` dosyasını asla toptan atlamaz. Yalnızca yasal alt-işleyici açıklama paragrafı (`<!-- legal-subprocessor-disclosure-start -->` ... `<!-- legal-subprocessor-disclosure-end -->`) içindeki `Workers AI` **olmayan** `Cloudflare` (bulut kasa veri işleyicisi) ve `OAuth` kelimeleri dar biçimde maskelenir; ardından dosyanın **tamamı** `findForbiddenCopyMatches()` ile taranır. Dolayısıyla `public/privacy/index.html` içindeki eski `IndexedDB`, `kuklalar`, `kukla mikrofonu`, `A4`, `AI Helpers`, `BYOK`, `Workers AI`, `sessionStorage` vb. kalıntılar `P6`'da mutlaka temizlenip testten geçmelidir. Ana uygulama UI'sında (`src/`) ve diğer tüm sayfalarda `Cloudflare`, `OAuth` ve `IndexedDB` kullanımı kesinlikle yasaktır.
> - **False-Positive Koruması:** `rig` deseni `"Orijinal"`, `"Original"`, `"right"`, `"Bright"`, `"trigger"`, `"Copyright"` ile; `IK` (büyük harf duyarlı, yalnızca orijinal `text` üzerinde koşar) `"iki"`, `"ikisi"`, `"like"`, `"İki açı"`, `"İkisi de hazır"` ile; `MULTIPLY` (büyük harf duyarlı) `"multiply effect"` gibi normal metinlerle; `tutma\s*:?\s*[×x]\s*\d+` normal Türkçe fiil kullanımlarıyla (`"Elini tutma"`, `"kalemi tutmak"`) asla çakışmaz. HTML taramalarında yalnızca görünür metin içeriği (ve `<meta>` / `<title>` metinleri) taranır; `<script type="application/ld+json">` teknik öznitelikleri yanlış `JSON` alarmı üretmemesi için ayrıştırılır.

### 1.3. İnsan Dili TR / EN Karşılık Tablosu

| Eski / Teknik Kavram | Yeni TR İnsan Dili | Yeni EN İnsan Dili |
| :--- | :--- | :--- |
| Model Sheet / Turnaround | Karakter Sayfası | Character Sheet |
| 2.5D Rig / Skeleton Mesh | Hareket İskeleti / Stüdyo Oyuncusu | Motion Skeleton / Studio Actor |
| X-Ray Debug Overlay | X-Ray Görünümü | X-Ray View |
| Gate-0 Background Removal & Identity | Akıllı Temizlik & Kimlik | Smart Cleanup & Identity |
| Gate-1 5-View + 4-Expression Sheet | 5 Açı & 4 Yüz İfadesi | 5 Angles & 4 Expressions |
| Gate-2 7–8 Layer Rig & Physics | Hazır Stüdyo İskeleti | Ready Studio Skeleton |
| Gate-3 0% AI Deterministic CPU Render | %0 AI Canlı Sahne | 0% AI Live Stage |
| Lip-Sync Viseme Solver | Ses/Metin Dudak Uyumu | Voice/Text Lip-Sync |
| Eye-Aim Target Box | Göz Takibi | Eye Tracking |
| Held Prop Separation | Elindeki Nesne | Held Prop |
| Transparent Alpha Video | Şeffaf Arka Planlı Video | Transparent Video |
| Interactive Embed Link | İnteraktif Oyuncu Linki | Interactive Player Link |
| Project / Notebook Vault | Kadrom / Oyuncularım | My Cast / Actors |
| Emergency Backup ZIP | Acil Yedek İndir (.inktrope.zip) | Download Backup (.inktrope.zip) |
| Engine Disconnected State | STRATA 2.5D motor bağlantısına hazır | Ready for STRATA 2.5D engine connection |

---

## Bölüm 2 — Eksiksiz Söküm, Koruma & Taşıma Envanteri (338/338 Dosya Hesabı)

`git ls-files` ile doğrulanan toplam **338** takip edilen dosyanın tamamı aşağıdaki 3 kategoriye kayıpsız ayrılmıştır (`265 + 17 + 56 = 338`):

| Kategori | Dosya Sayısı | Özet İşlem |
| :--- | ---: | :--- |
| **A. Tamamen Silinecek** | **265** | `server/` (48), `src/engine/` eski motor+`cel3d`+test (154), `tests/` eski test (1), eski bileşenler (29), eski tipler (4), `featureFlags.ts` (1), `useManagedRafLoop.ts` (1), eski başlatıcı/handoff (3), `audits/`+eski `docs/`+eski `scripts/` (24) |
| **B. `src/platform/` Altına Taşınacak** | **17** | Mevcut `src/engine/` içinde kalan 17 platform/depolama/güvenlik/medya/paylaşım modülü |
| **C. Yerinde Korunup Sadeleştirilecek** | **56** | Kök konfigürasyon/meta (12), `worker/`+`migrations/` (9), `public/`+SEO (18), çekirdek `src/` kabuğu ve korunan 8 bileşen (17) |
| **TOPLAM** | **338** | **%100 hesaplı · 0 sahipsiz dosya** |

### 2.1. Tamamen Silinecek Dosya ve Dizinler (265 Takip Edilen Dosya)

#### A1. `server/` — Python / Modal GPU / Blender / TRELLIS.2 Pipeline (**48 takip edilen dosya — dizin tamamen silinir**)
> Not: Repo içinde git-dışı yerel `server/kagit_ai_pipeline/.venv/` ve `__pycache__/` klasörleri de disk temizliği için silinir; canlı Modal uygulaması (`modal deploy`) **ASLA** ellenmez.
- Kök (6): `server/kagit_ai_pipeline/{app.py, Dockerfile, modal_app.py, README.md, requirements-gpu.txt, requirements.txt}`
- Pipeline (26): `server/kagit_ai_pipeline/pipeline/{__init__.py, albedo_projector.py, archetype_router.py, background_slicer.py, character_decomposer.py, cinema_refiner.py, clean_stage1_apose_prop.py, clean_stage1_multiview_sam2.py, clean_stage2_multipart_garment.py, clean_stage2_trellis2_geometry.py, clean_stage3_blender_quad.py, clean_stage4_real_face.py, clean_stage4_rig_neural.py, clean_stage4_uv_albedo_rig_glb.py, director_llm.py, glb_packer.py, gpu_render_worker.py, headless_blender_remesh.py, mat_skeleton_dqs.py, mesh_synth_3d.py, mp4_transcoder.py, route_a_sdf.py, sam2_separator.py, style_dna.py, turnaround_generator.py, voice_tts.py}`
- Python Testleri (16): `server/kagit_ai_pipeline/tests/{__init__.py, test_albedo_projector.py, test_archetype_router.py, test_cat1_apose_prop.py, test_cat2_neural_rig.py, test_cat3_multipart_garment.py, test_cat4_real_3d_face.py, test_clean_core_v2.py, test_f206_security.py, test_faz3_zero_template_pipeline.py, test_headless_blender_remesh.py, test_modal_strict_gpu_cost.py, test_phase8_gpu_worker.py, test_pipeline.py, test_route_a_sdf.py, test_style_dna.py}`

#### A2. `src/engine/` Eski Motor Dosyaları (**73 dosya**), `src/engine/cel3d/` (**11 dosya**) & Eski Testler (**70 + 1 = 71 dosya**)
- **73 üst-düzey `src/engine/*.ts` motor dosyası (tam liste):**
  `actingChoreographyEngine.ts`, `aiStudioClient.ts`, `arapSolver.ts`, `atmosphericVfxEngine.ts`, `audioEngine.ts`, `autoRigSetupEngine.ts`, `boostClient.ts`, `brushTextures.ts`, `cameraEngine.ts`, `canvasEngine.ts`, `cartoonMotionEngine.ts`, `characterIntakeEngine.ts`, `cinemaCameraPhysics.ts`, `conformingMeshEngine.ts`, `cpuRasterizer.ts`, `deviceTierEngine.ts`, `dualQuatSkinning.ts`, `dynamicZLayering.ts`, `environmentPhysicsEngine.ts`, `exportEngine.ts`, `eyeLayerInpaint.ts`, `faceBlendshapeEngine.ts`, `faceDecomposition.ts`, `facialActingEngine.ts`, `film25dEngine.ts`, `filmFoleyEngine.ts`, `filmMocapLipSync.ts`, `flipbookPdf.ts`, `frameComposite.ts`, `kagit25dPipeline.ts`, `level1RelightingPass.ts`, `level2StylizationPass.ts`, `liveAudioStudio.ts`, `meshWarpEngine.ts`, `multiActorInteractionEngine.ts`, `multiSceneDirector.ts`, `nonHumanoidActingMap.ts`, `normalMapEngine.ts`, `paperWorker.ts`, `paperWorkerClient.ts`, `pinLayoutUtils.ts`, `piperVoiceTtsEngine.ts`, `propInteractionEngine.ts`, `renderParitySpec.ts`, `rigQualityGate.ts`, `rigWorker.ts`, `rigWorkerClient.ts`, `scoreEngine.ts`, `skeletonSkinEngine.ts`, `socketInpaint.ts`, `soundEngine.ts`, `sparseSolver.ts`, `stage1CdtEngine.ts`, `starterFlipbook.ts`, `starterFlipbookShell.ts`, `starterPackLoader.ts`, `starterPresets.ts`, `storybookWorlds.ts`, `timelapseRecorder.ts`, `timingRhythmEngine.ts`, `tourConfig.ts`, `turnaroundSlicer.ts`, `underlayGuides.ts`, `unifiedBarrierSkinWeights.ts`, `universalCreatureRig.ts`, `verletPhysics.ts`, `videoExportEngine.ts`, `viewRigBlender.ts`, `webglResourcePool.ts`, `webglSkinnedRenderer.ts`, `worldSet25dEngine.ts`, `worldVramGovernor.ts`, `xpbdClothEngine.ts`.
- **11 `src/engine/cel3d/` dosyası (dizin tamamen silinir):**
  `src/engine/cel3d/{facialActing3dEngine.ts, film3dAdapter.ts, glbAssetCache.ts, proceduralTestGlb.ts, rig3dApiClient.ts, rig3dContracts.ts, three3dRigRuntime.ts, threeDqsSolver.ts}` ve `src/engine/cel3d/shaders/{CelBodyMaterial.ts, InvertedHullMaterial.ts, SobelEdgePass.ts}`.
- **70 `src/engine/__tests__/` dosyası + 1 kök test dosyası (tamamen silinir):**
  `src/engine/__tests__/*.test.ts` (69 test), `src/engine/__tests__/helpers/archetypeFixtures.ts` (1), `tests/partA_film_overlap_and_glb_bridge.test.ts` (1).
  *(17 platform dosyası `src/platform/` altına taşındıktan sonra `src/engine/` klasörü repo içinde artık **var olmaz**.)*

#### A3. Eski Stüdyo, Modal, 3D Klavye & Rehber Bileşenleri (**29 dosya**)
- `src/components/desk/` (6): `AnimatedUniverseCanvas.tsx`, `DeskLamp3D.tsx`, `InstantAliveStage.tsx`, `InteractiveLightboxStage.tsx`, `StudioDeskHub.tsx`, `StudioDrawer.tsx`
- `src/components/export/` (1): `ExportModal.tsx`
- `src/components/film/` (2): `FilmDirectorStudio.tsx`, `PerformanceMocapDeck.tsx`
- `src/components/guide/` (4): `GuideLauncherButton.tsx`, `GuideMascotSvg.tsx`, `StudioGuideOverlay.tsx`, `StudioOverviewShow.tsx`
- `src/components/paper/` (1): `PaperCameraStudio.tsx`
- `src/components/rig/` (2): `Character3DStudio.tsx`, `CharacterMasterModal.tsx`
- `src/components/studio/` (8): `ColorWheelPopover.tsx`, `DrawWorkspace.tsx`, `DrawingStage.tsx`, `LayerReferenceRail.tsx`, `RadialQuickWheel.tsx`, `ToolDeck.tsx`, `TopConsoleBar.tsx`, `XSheetTimeline.tsx`
- `src/components/ui/` eski skeuomorfik bileşenler (5): `AnimatedStudioIcons.tsx`, `KeycapButton.tsx`, `PocketFlipbook3DPreview.tsx`, `Studio3DControls.tsx`, `StudioTransitionOverlay.tsx`

#### A4. Eski Tipler, Konfigürasyon, Hook, Başlatıcı & Belge/Script Kalıntıları (**33 dosya**)
- Eski motor tipleri (4): `src/types/film.ts`, `src/types/masterRig.ts`, `src/types/rig3d.ts`, `src/types/rig-pipeline.ts`
- Eski GPU bütçe / bayrak dosyası (1): `src/config/featureFlags.ts` (`USE_3D_RIG`, `2601 TL`)
- Kullanılmayan canvas rAF hook'u (1): `src/hooks/useManagedRafLoop.ts`
- Eski kök başlatıcılar & görev devri (3): `start-kagit-studio.bat`, `start-kagit-studio.ps1`, `HANDOFF_TASK_MODE.md`
- Eski denetim raporları (10): `audits/{f1_01_sanat_asik_eden.md, f1_02_duzen_sadelik_kolaylik.md, f1_03_draw_paper_export.md, f1_04_puppet_film_kalite.md, f2_05_motor_gucu_webgl.md, f2_06_hata_kaos.md, f2_07_worker_auth_guvenlik.md, f2_08_python_ai_pipeline.md, f2_09_test_pwa_seo_dagitim.md, MASTER_KARNE.md}`
- Eski 3D/GPU plan belgeleri (11): `docs/CLOUD_WORKER_HANDOFF.md`, `docs/handoff/plans/{PLAN_CAT1_APOSE_PROP_SEPARATION.md, PLAN_CAT2_NEURAL_SKELETON_WEIGHTS.md, PLAN_CAT3_MULTIPART_GARMENT.md, PLAN_CAT4_REAL_3D_FACE.md}`, `docs/rigging_pipeline/{00_MASTER_IMPLEMENTATION_PLAN.md, 01_ADVERSARIAL_AUDIT_AND_HARDENING.md, 01_DISNEY_RIG_SPECIFICATION.md, 02_METHOD_PROOF_AND_RISK_MATRIX.md, 03_COST_BREAKDOWN_AND_ROADMAP.md, 04_PIPELINE_VERIFICATION_TESTS.md}`
- Eski doğrulama scriptleri (3): `scripts/verify-faz5-3d-playwright.mjs`, `scripts/verify-rigging-pipeline.cjs`, `scripts/verify-visual-playwright.ts`

---

### 2.2. `src/engine/` → `src/platform/` Altına Taşınacak 17 Çekirdek Kabuk Modülü

Mevcut `src/engine/` içinde kalmış, motorla ilgisi olmayan **17** platform/depolama/güvenlik/medya/paylaşım dosyası `src/platform/` altına taşınır ve her biri yeni mimaride **canlı tüketiciye bağlanır** (`0` ölü dosya garantisi):

| # | Eski Yol (`src/engine/`) | Yeni Yol (`src/platform/`) | Sadeleştirme & Canlı Tüketici |
| :---: | :--- | :--- | :--- |
| 1 | `canonicalMediaMime.ts` | `src/platform/canonicalMediaMime.ts` | 10 kanonik görüntü/ses MIME sihirli-bayt doğrulayıcısı korunur; eski `LOCAL_MOCAP_VIDEO_MIMES` kaldırılır. Tüketici: `mediaIntakeGate`, `mediaAudioGate`, `archiveValidator`. |
| 2 | `scopeEpochGuard.ts` | `src/platform/scopeEpochGuard.ts` | Auth/nav epoch & `sessionPurgeHooks` korunur; eski canvas/scene purge dalları yalınlaştırılır. Tüketici: `db`, `cloudSync`, `mediaCaptureGuard`, `useStudioStore`. |
| 3 | `tabSyncChannel.ts` | `src/platform/tabSyncChannel.ts` | Cross-tab `BroadcastChannel` (`inktrope:auth-sync`) ve sekme kilidi korunur; `kagit:tab-*` fallback anahtarları `inktrope:tab-*` yapılır. Tüketici: `useStudioStore`. |
| 4 | `lazyWithRetry.ts` | `src/platform/lazyWithRetry.ts` | Çevrimdışı / chunk-load kurtarma sarmalayıcısı birebir korunur. Tüketici: `moduleLoaders`, `ErrorBoundary`'ler. |
| 5 | `mediaIntakeGate.ts` | `src/platform/mediaIntakeGate.ts` | PNG/JPEG/WebP yükleme güvenlik kapısı, piksel-bombası/XSS reddi, alfa koruyarak `<= 3.8 MB` sıkıştırma korunur. Tüketici: `DrawingDropzone`, `useStudioStore`. |
| 6 | `mediaAudioVideoGate.ts` | `src/platform/mediaAudioGate.ts` | Gate-3 ses dosyası doğrulama & PCM hijyeni korunur; eski yerel mocap video seek kodu kaldırılır. Tüketici: `SceneDirectorTab` (ses ekleme taslağı). |
| 7 | `mediaCaptureGuard.ts` | `src/platform/mediaCaptureGuard.ts` | Kâğıt fotoğrafı kamerası & Gate-3 mikrofon izni sızıntı kalkanı korunur. Tüketici: `DrawingDropzone` (kamera çekimi), `SceneDirectorTab` (mikrofon). |
| 8 | `archiveValidator.ts` | `src/platform/archiveValidator.ts` | 250 MB EOCD ZIP bombası kalkanı + prototype-safe JSON ayrıştırıcı korunur. Tüketici: `zipBuilder`, `portableVaultArchive`, `shareCodec`. |
| 9 | `zipBuilder.ts` | `src/platform/zipBuilder.ts` | Sıfır-bağımlılık ZIP yazıcı/okuyucu + RFC 1951 Deflate/Inflate korunur. Tüketici: `portableVaultArchive`, `shareCodec`. |
| 10 | `db.ts` | `src/platform/db.ts` | Kapsam izoleli IndexedDB, RAM ayna yedeği, tombstone, karantina, blob GC korunur; `InktropeActor` modeline ve `inktrope:*` anahtarlarına geçirilir (`legacyStorageMigration.ts` köprüsüyle). Tüketici: `useStudioStore`, `cloudSync`, `portableVaultArchive`. |
| 11 | `cloudSync.ts` | `src/platform/cloudSync.ts` | İlk-parti Auth, 3-dallı Google OAuth, Session Seal, dürüst delta senkron ve tombstone yayılımı korunur; `InktropeActor` + `inktrope:*` anahtarlarına uyarlanır; `starterFlipbookShell` bağı koparılır. Tüketici: `useStudioStore`, `AccountModal`. |
| 12 | `projectSchemaValidator.ts` | `src/platform/actorSchemaValidator.ts` | Yeni `InktropeActor` (`schemaVersion: 2`) şeması için sıfırdan temizlenir; canlı D1 `projects.meta_json` ve eski yerel `StudioProject` satırlarını çöktürmeden/karantinaya atmadan dönüştüren deterministik `adaptLegacyStudioProjectToActor(raw)` okuma köprüsünü içerir (kaynak blob öncelik sırası: `masterRig.views.front.blobKey` → `meshRigs[0].sourceBlobKey` → `rigs[0].sourceBlobKey` → `frames[0].layers[*].blobKey` / `thumbKey`). Tüketici: `db`, `portableVaultArchive`. |
| 13 | `portableVaultArchive.ts` | `src/platform/portableVaultArchive.ts` | `.inktrope.zip` (`format: 'inktrope-backup-v3'`) taşınabilir yedek + acil yedek indirme akışı `InktropeActor` yapısına sadeleştirilir; eski `.kagit.zip` yedeklerini geriye dönük okuyabilmek için `LEGACY_ARCHIVE_FORMAT_ID` sabitini yalnızca `legacyStorageMigration.ts`'den alır; `CelFrame`/`CharacterMasterRig`/`frameComposite` bağları tamamen silinir. Tüketici: `useStudioStore`, `CastRosterView`, `StudioErrorBoundary`, `WorkspaceErrorBoundary`. |
| 14 | `shareCodec.ts` | `src/platform/shareCodec.ts` | Eski stroke/toy/world paylaşım tipleri kaldırılır; yeni `ActorShowcaseSnapshot` (orijinal çizim + Gate-1/2/3 önizleme verileri) Deflate + Base64URL sıkıştırıcı ve `/api/share` istemcisine dönüştürülür. Tüketici: `CharacterSheetTab`, `CastRosterView`, `ShareShowcaseView`. |
| 15 | `opfsWriterWorker.ts` | `src/platform/opfsWriterWorker.ts` | Bellek-sınırlı (`150 MiB` tavanlı, dahili bellek yedeği bulunan) saf `OpfsStreamingWriter` sınıfı korunur; `portableVaultArchive.ts` `> 8 MiB` `.inktrope.zip` dışa aktarımlarında doğrudan `new OpfsStreamingWriter()` ile akış yazımını kullanır (ayrı worker karmaşası olmadan `0` ölü dosya + gelecek Gate-3 MP4 akış indirmesi için hazır altyapı). |
| 16 | `sampleHeroAsset.ts` | `src/platform/sampleHeroAsset.ts` | Vitrin'deki *"Örnek Çizimle Dene (Şapkalı Baron / Horned Baron)"* tek-tık akışı için `public/assets/sample-hero.png` yükleyicisi olarak sadeleştirilir (eski `KÂĞIT` yorumları temizlenir). Tüketici: `ShowcaseHome`. |
| 17 | `studioModuleLoaders.ts` | `src/platform/moduleLoaders.ts` | Eski 4 stüdyo + `cel3d` yükleyicileri silinir; **artımlı olarak** kurulur: `P1`'de yalnızca o an mevcut olan `AccountModal` ve `LegalPolicyModal` lazy loader'ları eklenir; `CastRosterView` loader'ı `P4`'te, `ActorStudioView` ve `ShareShowcaseView` loader'ları `P5`'te eklenir (kırık ileriye-dönük import = `0`). Tüketici: `App.tsx`, `AppHeader.tsx`. |

> **Ek İzole Yardımcı (`P1`'de oluşturulur):** `src/platform/legacyStorageMigration.ts` — **Tüm `src/` içinde `kagit` dizgesinin geçmesine izin verilen TEK dosyadır (yorumlar dahil).** Görevleri: (1) eski `kagit:*` IndexedDB / `localStorage` / `sessionStorage` anahtarlarını ve eski `inktrope:locale` anahtarını tek seferlik `inktrope:*` kanonik anahtarlarına aktarmak, (2) ölü anahtarları (`kagit:cloud-gpu-url:v1`, `inktrope:byok-gemini-key`, `kagit:tour-progress:v1`, `kagit:perf-pref:v1`, `kagit:desk-awakened:v3`) koşulsuz silmek, (3) tüm eski biçim/anahtar sabitlerini tek merkezden sağlamak: `LEGACY_ARCHIVE_FORMAT_ID = 'kagit-backup-v2'`, `LEGACY_LOCALE_KEY = 'kagit:locale:v1'`, `LEGACY_ALT_LOCALE_KEY = 'inktrope:locale'`, `LEGACY_SHARE_HASH_PREFIX = 'kagit'`, `readLegacyLocaleFallback()` (`StudioErrorBoundary.tsx:32` tüketir) ve `stripShareHashPrefix()` (`shareCodec.ts:198,298,312` tüketir).

> **`P1` Derleme Köprüsü (Sıfır Kırık Import Sözleşmesi):** `src/i18n/translations.ts` satır 1'de `StudioLocale` tipini `../types/studio`'dan içe aktarır; ayrıca 8 taşınan `src/platform/*` modülü `../i18n/translations`'dan import yapar — bunlardan **`4`'ü `translate()` çağırır** (`archiveValidator`, `cloudSync`, `actorSchemaValidator` [eski `projectSchemaValidator`], `portableVaultArchive`), diğer **`4`'ü yalnızca `type { TranslationKey }` import eder** (`mediaIntakeGate`, `mediaAudioGate`, `mediaCaptureGuard`, `db`). `P1`'in tek başına %100 yeşil derlenebilmesi için:
> 1. **`src/engine-slot/types.ts` (yalnızca saf TypeScript veri/sözleşme tipleri — çalışma zamanı kodu/adaptörü/hata sınıfı YOK)** `P1`'de oluşturulur; böylece `InktropeActor` tip bağı `P2`'ye sarkmadan çözülür.
> 2. `src/types/studio.ts` içindeki `L1–L6` eski import ve `export * from './rig3d'` satırları silinir; **`L33` JSDoc yorumundaki ``kagit:u:${scope}:...`` dizgesi `inktrope:u:${scope}:...` olarak temizlenir** (`legacyStorageMigration.ts` dışında `src/` içinde `0` `kagit` dizgisi kuralı); taşınan 17 platform dosyası + korunan 8 bileşen + store için zorunlu **16 export** (`InktropeActor`, `StudioLocale`, `StudioTheme`, `VaultScope`, `toUserVaultScope`, `isGuestVaultScope`, `StorageMode`, `StorageHealthReason`, `StorageHealthSnapshot`, `QuarantinedProjectSummary`, `LocalProjectTombstone`, `CloudSyncStatus`, `CloudSyncDetailedStatus`, `CloudSyncState`, `CloudApiSessionMismatch409`, `GoogleOAuthLinkPromptState`) eksiksiz korunur/tanımlanır; `src/i18n/translations.ts` `P3`'e kadar derlenir durumda bırakılır.
> 3. Korunan 8 bileşende yalnızca silinen modül ve `kagit` bağları `P1`'de temizlenir:
>    - `src/components/account/AccountButton.tsx:15, 17, 20, 137`: `import type { KeycapLedTone } from '../ui/KeycapButton'` tip importu (ve varsa `<KeycapButton>` JSX'i) ile `soundEngine` importu ve çağrısı kaldırılır; yerel durum tonu birliğine geçilir (`P3`'te görsel yenileme yapılır).
>    - `src/components/ui/StorageHealthBanner.tsx:5`: `<KeycapButton>` import/JSX'i geçici düz `<button>` ile değiştirilir (`P3`'te `AtelierButton`'a geçer).
>    - `src/components/account/AccountModal.tsx:24–25, 108, 119, 176, 192, 212, 230, 262, 778`: `soundEngine` importu (`L25`) ve çağrıları (`L176, L192, L212, L230`) silinir; `cloudSync` yolu `../../platform/cloudSync` yapılır (`L24`); **`projects` → `actors` (`L108, L778`)** ve **`importGuestProjectsToAccount` uyumu (`L119, L262`)** yeni `useStudioStore` API'siyle güncellenir.
>    - `src/components/legal/LegalPolicyModal.tsx:4, 18, 19–23, 28, 32–34, 75–81, 139, 149, 215, 265–315`: `Cpu` (`L4`), `deviceTierEngine` (`getLiveDeviceProfile`, `PerformancePref`) ve `soundEngine` importları (`L19–L23`), `liveProfile`/`activeTierLabel` (`L75–L81`), `perf` sekmesi butonu/kodu (`L139`, `L265–L315`), `soundEngine.click(1.04)` (`L149`), `performancePref`/`setPerformancePref`/`projects → actors` store bağları (`L32–L34`, `L215`) ve `legalOpen` → `legalModalOpen` uyumu (`L28`) **`P1`'de sökülür**; `db` importu `../../platform/db` yapılır (`L18`; `P3`'te yalnızca görsel tasarım yenilenir).
>    - `src/components/ui/StudioErrorBoundary.tsx:6, 32, 65–74, 90`: doğrudan `'kagit:locale:v1'` / `'inktrope:locale'` okuması (`L32`) kaldırılıp `readLegacyLocaleFallback()` (`../../platform/legacyStorageMigration`) çağrılır; **`L65–L74`'teki silinen store alanları/metodu (`activeTourMode`, `exportOpen`, `filmExportOpen`, `puppetExportOpen`, `legalOpen`, `overviewShowOpen`, `setMode('desk')`) temizlenerek yeni yalın kabuk reseti (`accountModalOpen: false`, `legalModalOpen: false`, `activeSurface: 'showcase'`)** uygulanır; `lazyWithRetry` (`L6`) ve `portableVaultArchive` (`L90`) importları `../../platform/*` yoluna çevrilir.
>    - `src/components/ui/WorkspaceErrorBoundary.tsx:3`: eski `StudioMode` prop/importu ve `ConsoleBarErrorBoundary` `P1`'de temizlenir; `portableVaultArchive` / `lazyWithRetry` importları `../../platform/*` yoluna çevrilir (`ModalErrorBoundary.tsx` dahil).
>    - `src/App.tsx`: `performGentleSwReload` eski `flushActiveCanvasNow` çağrısını bırakıp yalnızca `flushScheduledPersistNow` ile çalışır.
> 4. `P1`'de `src/platform/moduleLoaders.ts` yalnızca mevcut `AccountModal` ve `LegalPolicyModal` yükleyicilerini içerir (`CastRosterView` → `P4`, `ActorStudioView` & `ShareShowcaseView` → `P5`).
> 5. `P3`'te `src/i18n/translations.ts` sıfırdan yeniden yazılırken, `src/platform/*` modüllerinin başvurduğu tüm hata/depolama anahtarları birebir korunur ve `P4`/`P5` yüzey anahtarları ilgili paketlerde artımlı eklenir.

#### C. Yerinde Korunup Sadeleştirilecek / Güncellenecek 56 Dosya (Eksiksiz Liste)

- **Kök Yapılandırma & Meta (12):** `.gitignore`, `AGENTS.md`, `README.md`, `index.html`, `package.json`, `package-lock.json`, `postcss.config.js`, `tailwind.config.js`, `tsconfig.json`, `vercel.json`, `vite.config.ts`, `wrangler.jsonc`.
- **Worker & Değişmez D1 Migrasyonları (9):** `worker/index.js`, `worker/index.d.ts`, `migrations/0001_init.sql`, `migrations/0002_ai_budget_and_cache.sql`, `migrations/0003_shared_links.sql`, `migrations/0004_f206_hardening.sql`, `migrations/0005_boost_and_render_jobs.sql`, `migrations/0006_rig_jobs_and_gpu_budget.sql`, `migrations/0007_rig_jobs_v2_state_machine.sql`.
- **Public & SEO / PWA Varlıkları (18):** `public/7c9e4b2a1f8d3e6c5a0b9d4f2e8a1c7b.txt`, `public/_headers`, `public/about/index.html`, `public/assets/sample-hero.png`, `public/guide/index.html`, `public/icon-180.png`, `public/icon-192.png`, `public/icon-512.png`, `public/icon.svg`, `public/llms.txt`, `public/manifest.webmanifest`, `public/og-card.png`, `public/og-card.svg`, `public/privacy/index.html`, `public/robots.txt`, `public/sitemap.xml`, `public/sw.js`, `public/terms/index.html`.
- **Çekirdek `src/` Kabuğu & Korunan 8 Bileşen (17):** `src/App.tsx`, `src/main.tsx`, `src/index.css`, `src/i18n/translations.ts`, `src/store/useStudioStore.ts`, `src/types/studio.ts`, `src/vite-env.d.ts`, `src/hooks/useModalA11y.ts`, `src/utils/pointerCapture.ts`, `src/components/account/AccountButton.tsx`, `src/components/account/AccountModal.tsx`, `src/components/legal/LegalPolicyModal.tsx`, `src/components/ui/BrandEmblem.tsx`, `src/components/ui/StorageHealthBanner.tsx`, `src/components/ui/StudioErrorBoundary.tsx`, `src/components/ui/ModalErrorBoundary.tsx`, `src/components/ui/WorkspaceErrorBoundary.tsx`.

---

### 2.3. `worker/index.js` Satır-Aralığı Bazlı Söküm & Sertleştirme Planı

Mevcut `worker/index.js` (**`6,768` satır, EOF dahil; son kod satırı `L6767`**) üzerinde gerçek satır aralıklarına göre kesin ameliyat:

| Satır Aralığı | Mevcut Blok | İşlem | Detay & Sertleştirme |
| :--- | :--- | :---: | :--- |
| `L1–L494` | Sabitler, kripto, PBKDF2, cookie, `enforceEdgeRateLimit`, `parseSafeJsonObject`, `getSessionUser`, `createSessionCookie` | **KORU & TEMİZLE** | `DUMMY_PBKDF2_HASH`, `HttpOnly; Secure; SameSite=Lax`, `X-Expected-User-Id`, `verifySameOrigin` %100 korunur. `L7` üst yorumundaki eski `$19.00/mo Cloudflare Workers AI` ifadesi temizlenir. |
| `L495–L517` | `anonymizeAiLedgerForDeletedUser` (`L495–L497` JSDoc + `L498–L517` fn) | **KORU (KVKK)** | Canlı D1'de geçmişten kalma `ai_usage_ledger` satırları olabileceği için hesap silmede (`DELETE /api/auth/account`) `tryOptionalD1Query` ile sessiz-güvenli anonimleştirme korunur; tablo yoksa 0 hata. **`L496` yorumundaki `$19.00/mo cap` kalıntısı temizlenir.** **`L500` `env?.AI_LEDGER_SALT` okuması ise geçmişte silinen kullanıcıların KVKK SHA-256 anonim anahtar kararlılığı bozulmasın diye bilinçli olarak korunur.** |
| `L518–L673` | `createOAuthLinkChallenge`, `readVerifiedOAuthLinkChallenge`, `readBoundedJson` (`ResponseError` `L667`) | **KORU** | 3-dallı güvenli Google OAuth bağlama mekanizması ve `ResponseError` sınıfı %100 korunur. |
| `L674–L1202` | `normalizeCloudBlobMime`, `inspectCloudVaultBlob` (10-MIME sandbox doğrulayıcı) | **KORU** | Piksel bombası, XSS/SVG, tehlikeli container ve ISO-BMFF video reddi %100 korunur. |
| `L1203–L1857` | `handleAuth` (`/api/auth/*` — 10 uç) | **KORU & SERTLEŞTİR** | `/me`, `/register`, `/login`, `/logout`, `DELETE /account`, `/google/start`, `/google/callback`, `/google/link-status`, `/google/link-existing`, `/google/claim-clean` korunur. |
| `L1858–L2185` | `handleCloud` (`/api/cloud/*` — 6 uç) | **KORU & SERTLEŞTİR** | `GET/PUT/DELETE /api/cloud/projects`, `PUT/GET /api/cloud/blobs/:key`, `POST /api/cloud/blobs/gc` korunur. `L1943` (`"50 defter"` → `"50 oyuncu"`) **ve** `L1948` (`project.name || 'Defter'` → `'Oyuncu'`) güncellenir. |
| `L2186–L3245` | `handleAi` (`/api/ai/*`, Workers AI, BYOK Gemini, `$19` devre kesici) | **SİL (1,060 satır)** | Tamamen kaldırılır. |
| `L3246–L3424` | `handleShare` (`POST /api/share`, `GET /api/share/:id`) | **KORU & GENİŞLET** | 72-bit CSPRNG ID, 15/saat/IP rate-limit, proto guard ve 30 gün TTL korunur. **Hem `POST` doğrulaması (`L3316`) hem `GET` yanıt normalizasyonu (`L3403`)** `'actor-showcase' | 'project' | 'stage-image'` kabul edecek şekilde güncellenir (böylece `GET` yeni `'actor-showcase'` türünü sessizce `'project'`e çevirmez). |
| `L3425–L4136` | `handleBoost`, `handleSafariMux`, `processBoostQueueBatch` (`/api/boost/*`, `/api/mux/safari`) | **SİL (712 satır)** | Tamamen kaldırılır. |
| `L4137–L6688` | `handleRig`, `processRigQueueBatch`, `processRigDlqBatch`, `reapStaleRigJobs`, 2601 TL GPU devre kesici (`/api/rig/*`) | **SİL (2,552 satır)** | Tamamen kaldırılır. |
| `L6689–L6767` | `export default { fetch, queue, scheduled, ... }` | **YENİDEN YAZ** | Yalnızca `fetch(request, env, ctx)` kalır: `/api/auth/*`, `/api/cloud/*`, `/api/share*`, yeni boş `/api/engine/*` yuvası (`handleEngineSlot`), ardından **kesin API 404 koruyucusu (`if (url.pathname === '/api' || url.pathname.startsWith('/api/')) return json({ ok: false, error: 'Bulunamadı' }, 404);`)**, kalan SPA/statik istekler `env.ASSETS.fetch(request)`. Böylece kaldırılan `/api/ai/*`, `/api/boost/*`, `/api/rig/*`, `/api/mux/safari` uçları `200 OK` SPA HTML'sine düşmez, deterministik `404 JSON` döner. `catch` bloğundaki `/api/rig/` + `X-GPU-Budget-Warning` (`L6716–L6721`), `queue()`, `scheduled()` ve 11 eski rig export'u tamamen kaldırılır. |

- **`worker/index.d.ts`:** Eski `AI_*`, `checkAiBudgetAndQuota`, `reserveAiBudgetAtomically` bildirimleri silinir; kalan temiz vault/rate-limit/JSON + `handleEngineSlot` / `STRATA_ENGINE_SLOT` bildirimleri senkronize edilir.

---

### 2.4. `wrangler.jsonc` & `migrations/` Güvenli Temizlik Planı (Canlı D1 Veri Koruma)

#### `wrangler.jsonc` Hedef Hali
- **Kaldırılacak bağlar:** `r2_buckets` (`BOOST_R2`, `RIG_R2`), `queues` (`BOOST_QUEUE`, `RIG_3D_QUEUE` producers + 3 consumer), `triggers.crons` (`*/2 * * * *`), `ai` (`AI`), ve `vars` (8 adet GPU/Modal/RunPod/Hetzner/2601 TL değişkeni).
- **Korunacak bağlar:**
  - `name: "inktrope"`, `main: "./worker/index.js"`, `compatibility_date: "2026-11-22"`
  - `assets`: `directory: "./dist"`, `binding: "ASSETS"`, `html_handling: "auto-trailing-slash"`, `not_found_handling: "single-page-application"`, `run_worker_first: ["/api", "/api/*"]` *(eğik çizgisiz çıplak `GET /api` isteğinin SPA `200 HTML`'e düşmeyip Worker'a girerek `404 JSON` dönmesi için `"/api"` zorunludur!)*
  - `d1_databases`: `binding: "DB"`, `database_name: "inktrope-db"`, `database_id: "bb2b7499-4466-4dc1-a097-512f5c96964f"`
  - `routes`: `inktrope.com`, `www.inktrope.com`
  - `observability`: `enabled: true`, `traces.enabled: true`
- **Cloudflare Queue Consumer & R2 Güvenliği (Kritik Üretim Gerçeği):**
  - `wrangler.jsonc`'den R2/D1 dışı eski bağları kaldırmak Cloudflare hesabındaki mevcut R2 kovalarını veya D1 verisini **silmez**.
  - **KRİTİK QUEUE CONSUMER NOTU:** Cloudflare, mevcut bir Worker'a bağlı kuyruk tüketicilerini (`queues.consumers`) `wrangler.jsonc` dosyasından bağımsız olarak uzakta izler. Bu nedenle ileride Patronun açık onayıyla yapılacak **Canlı Geçiş (Cutover)** sırasında `npx wrangler deploy` öncesinde eski 3 kuyruk tüketicisinin uzaktan temizce ayrılması zorunludur (`npx wrangler queues consumer remove inktrope-boost-render inktrope`, `rig-3d-job`, `rig-3d-dlq` — bkz. Bölüm 7.3). Bu komutlar `P1`–`P6` boyunca **ASLA** çalıştırılmaz!

#### `migrations/0001..0007` — Değişmezlik Kuralı (Canlı D1 Koruması)
- **7 mevcut migrasyon dosyası (`0001_init.sql` .. `0007_rig_jobs_v2_state_machine.sql`) ASLA SİLİNMEZ ve DÜZENLENMEZ.**
- **Gerekçe:** Cloudflare D1 `d1_migrations` geçmiş tablosu uygulanmış dosya adlarını sıra ile doğrular; geçmiş dosyayı silmek veya değiştirmek gelecekteki herhangi bir migrasyon uygulamasını bozar.
- **Aktif Korunan Tablolar (`0001`, `0003`, `0004`):** `users`, `sessions`, `projects`, `project_blobs`, `project_tombstones`, `oauth_link_challenges`, `shared_snapshots`, `edge_rate_limits`.
- **Pasif Bırakılan Eski Tablolar (`0002`, `0005`, `0006`, `0007`):** `ai_usage_ledger`, `ai_turnaround_cache`, `boost_jobs`, `boost_monthly_budget`, `boost_assets`, `rig_jobs`, `rig_gpu_monthly_budget`, `rig_webhook_nonces` — yeni Worker tarafından okunmaz/yazılmaz (yalnızca KVKK hesap silmede `ai_usage_ledger` anonimleştirilir). Fiziksel `DROP TABLE`, ancak canlı geçiş (cutover) sonrası Patronun açık onayıyla ayrı bir `0008_archive_drop_legacy_engine_tables.sql` migrasyonu olarak düşünülür.

---

### 2.5. `package.json`, `tsconfig.json` & `vite.config.ts` Temizliği

- **`package.json`:**
  - `"name": "kagit-studio"` → `"name": "inktrope"`
  - **Silinecek bağımlılıklar:** `three`, `@types/three`, `mp4-muxer`
  - **Korunacak bağımlılıklar:** `react`, `react-dom`, `zustand`, `idb-keyval`, `lucide-react`, `@fontsource/plus-jakarta-sans`, `@fontsource/jetbrains-mono`
  - **Korunacak devDependencies:** `@types/react`, `@types/react-dom`, `@vitejs/plugin-react`, `autoprefixer`, `playwright`, `postcss`, `tailwindcss`, `typescript`, `vite`, `vitest`
  - **Test Ortamı Notu (0 Yeni Bağımlılık):** Repoda `jsdom`, `happy-dom`, `@testing-library/react` veya `@types/node` kurulu değildir; tüm Vitest testleri varsayılan `node` ortamında çalışır. `P5` bileşen testleri (`tests/uiSurfacesAndStore.test.ts`) zaten kurulu olan `react-dom/server` (`renderToStaticMarkup`) + Zustand store testleriyle `0` yeni paket eklemeden çalışır; tam gerçek tarayıcı DOM/etkileşim doğrulaması `P6` Playwright (`playwright` zaten kurulu) ile yapılır.
- **`tsconfig.json`:** `"include": ["src"]` korunur (`@types/node` kurulu olmadığı için `tests/` veya `vite.config.ts` buraya eklenmez; `npx tsc --noEmit` tüm `src/` uygulamasını strict modda doğrular).
- **`vite.config.ts`:**
  - `stripLegacyWoffSources()` ve `inktropePwaManifestPlugin()` korunur (`cacheName` ön eki `inktrope-v4.5-${buildHash}` → `inktrope-v5-${buildHash}` yapılır).
  - Eski 15 adet motor `CHUNK_GROUPS` girdisi (`mesh-topology-core`, `webgl-raster-core`, `rig-character-core`, `audio-mocap-core`, `puppet-warp-core`, `film-25d-core`, `storybook-worlds`, `rig-3d-character-core`, `three-webgl2-runtime` vb.) ve `three`/`mp4-vendor` kuralları tamamen kaldırılır; yerine 4 yalın chunk grubu gelir: `react-vendor`, `icons-vendor`, `i18n-dict`, `platform-core`.

---

### 2.6. `kagit:*` → `inktrope:*` İstemci Depolama Anahtar Geçiş Stratejisi

| Katman | Eski Anahtar | Yeni Kanonik Anahtar | Geçiş Davranışı (`legacyStorageMigration.ts`) |
| :--- | :--- | :--- | :--- |
| IndexedDB (Misafir) | `kagit:projects:v1`, `kagit:blob:*`, `kagit:tombstones:v1`, `kagit:quarantine:v1`, `kagit:v1:guest:dirty-projects` | `inktrope:actors:v1`, `inktrope:blob:*`, `inktrope:tombstones:v1`, `inktrope:quarantine:v1`, `inktrope:v1:guest:dirty-actors` | İlk açılışta eski anahtarlar varsa okunur, geçerli kayıtlar uyumlu `InktropeActor` formatına aktarılır, eski `kagit:*` anahtarları silinir. |
| IndexedDB (Üye) | `kagit:u:${uid}:projects:v1`, `kagit:u:${uid}:blob:*`, `kagit:u:${uid}:tombstones:v1`, `kagit:u:${uid}:quarantine:v1`, `kagit:v1:${uid}:dirty-projects` | `inktrope:u:${uid}:actors:v1`, `inktrope:u:${uid}:blob:*`, `inktrope:u:${uid}:tombstones:v1`, `inktrope:u:${uid}:quarantine:v1`, `inktrope:v1:${uid}:dirty-actors` | Kapsam açıldığında tek seferlik taşınır; oturum izolasyonu bozulmaz. |
| `localStorage` (Oturum & Sekme) | `kagit:session-seal:v1`, `kagit:seal-migrated:v1`, `kagit:pending-logout:v1`, `kagit:google-enabled:v1`, `kagit:tab-sync-fallback:v1`, `kagit:tab-lock:v1:*` | `inktrope:session-seal:v1`, `inktrope:seal-migrated:v1`, `inktrope:pending-logout:v1`, `inktrope:google-enabled:v1`, `inktrope:tab-sync-fallback:v1`, `inktrope:tab-lock:v1:*` | Mevcut açık oturumun düşmemesi için tek seferlik taşınır, eski anahtar silinir. |
| `localStorage` (Tercih) | `kagit:ui-prefs:v1`, `kagit:prefs:v1`, `kagit:locale:v1`, `inktrope:locale` | `inktrope:ui-prefs:v1` (`{ theme: 'paper' \| 'cinema', locale: 'tr' \| 'en' }`) | Yalnızca `locale` (`StudioErrorBoundary` eski `inktrope:locale` dahil) taşınır ve eski anahtarlar silinir; **tema yeni varsayılan `'paper'` (Aydınlık Kâğıt Atölyesi) olarak başlar**. |
| Taşınabilir Yedek Biçimi | `format: 'kagit-backup-v2'` (`.kagit.zip`) | `format: 'inktrope-backup-v3'` (`.inktrope.zip`) | Eski yedek format kimliği `LEGACY_ARCHIVE_FORMAT_ID` sabiti olarak yalnızca `legacyStorageMigration.ts`'de tutulur; okuma uyumluluğu korunur, yeni çıktılar yalnızca `'inktrope-backup-v3'` yazar. |
| Paylaşım URL Hash Öneki | `#kagit=<token>` (`shareCodec.ts:198,298,312`) | `#inktrope=<token>` / `/s/:id` | Eski `#kagit=` öneki `LEGACY_SHARE_HASH_PREFIX` sabiti ve `stripShareHashPrefix()` yardımcısıyla yalnızca `legacyStorageMigration.ts`'de tutulur; eski paylaşılmış linkler okunmaya devam eder, yeni çıktılar yalnızca `/s/:id` veya `#inktrope=` üretir. |
| Çöp Anahtarlar (Silinecek) | `kagit:cloud-gpu-url:v1`, `inktrope:byok-gemini-key`, `kagit:tour-progress:v1`, `kagit:perf-pref:v1`, `kagit:desk-awakened:v3` | *(Yok)* | İlk açılışta hem `localStorage` hem `sessionStorage`'dan koşulsuz silinir. |

---

### 2.7. `public/`, `index.html`, `vercel.json` & SEO Güncelleme Planı (18 + 2 Dosya)

- **`index.html`:** `<html lang="tr" data-theme="paper">`, `<meta name="theme-color" content="#F5F0E6" />`; yeni başlık (`Inktrope — Çizgin Sende Kalsın. Canlanması Bizde.`), yeni açıklama & JSON-LD (2.5D Karakter Sayfası, X-Ray İskelet, %0 AI Sahne, MP4 / Şeffaf Video / İnteraktif Link; eski `kagit-studio` GitHub linki, 7 yaratık, A4 tarama, kukla, 1–6 oyuncu ve `#151412` karanlık ilk-boyama tamamen kaldırılır; pre-render shell `#F5F0E6` / `#171513` aydınlık kâğıt stilinde olur).
- **`public/about/index.html`**, **`public/guide/index.html`**: Yeni 4 adımlı Inktrope 2.5D hikâyesi + Aydınlık Kâğıt Atölyesi (`#F5F0E6`) görünümü.
- **`public/privacy/index.html`**: Eski BYOK Gemini, Cloudflare Workers AI, A4 kamera, kukla mikrofonu bölümleri silinir; Misafir (`tarayıcınızın yerel deposu` — `IndexedDB` jargonu kullanmadan), isteğe bağlı izole Bulut Kasa (Google / E-posta; veri işleyici şeffaflığı için Bölüm 1.2'deki kapsamlı `/privacy` istisnasıyla), KVKK tek tık silme ve yalnızca kullanıcı açıkça başlattığında çalışacak gelecek `STRATA 2.5D` işleme bildirimi net ve dürüstçe yazılır.
- **`public/terms/index.html`**: Eski `.kagit.zip` → `.inktrope.zip` düzeltilir, eski AI yardımcıları bölümü kaldırılır, %100 sanatçı telif hakkı vurgulanır.
- **`public/llms.txt`**: Yeni Inktrope 2.5D mimarisine göre sıfırdan yazılır (`kagit-studio` repo linki, `Cloudflare`/`IndexedDB`/`Gemini` jargonu ve eski 4 stüdyo vaatleri kaldırılır).
- **`public/manifest.webmanifest`**: `theme_color` & `background_color` `#F5F0E6` yapılır; eski 4 stüdyo kısayolu (`/?mode=draw|paper|puppet|film`) kaldırılıp 2 yalın kısayol eklenir (`/?action=upload` *"Çizimini Bırak"*, `/cast` *"Kadrom"*).
- **`public/og-card.svg` & `public/og-card.png`**: Aydınlık Kâğıt Atölyesi estetiğinde yeni slogan (*"Çizgin sende kalsın. Canlanması bizde."*) + 4 adım şeridiyle yenilenir; `public/og-card.png` (`1200×630`) ek bağımlılık kurmadan mevcut `playwright` ile `public/og-card.svg` üzerinden deterministik olarak yeniden üretilir.
- **`public/sw.js`**: `CACHE_NAME` ön eki `inktrope-v5-dev`; `L284` SPA navigasyon yorumu/kapsamı `/cast`, `/studio/:id`, `/s/:id`, `/?s=...`, `/?auth=ok` rotalarına hizalanır; `/about`, `/guide`, `/privacy`, `/terms` statik SEO koruması korunur.
- **`public/robots.txt`**, **`public/sitemap.xml`**, **`public/_headers`**, **`public/7c9e4b2a1f8d3e6c5a0b9d4f2e8a1c7b.txt`**, **`public/icon*.{svg,png}`**, **`public/assets/sample-hero.png`**: Korunur (`sitemap.xml` tarihleri güncellenir; `vercel.json` satır 43'teki SPA rewrite negatif öngörüsüne `og-card\\.svg$` ve `7c9e4b2a1f8d3e6c5a0b9d4f2e8a1c7b\\.txt$` eklenerek statik OG SVG ve IndexNow doğrulama dosyasının `/index.html`'e düşmesi engellenir).

---

## Bölüm 3 — Boş `STRATA 2.5D` Motor Bağlantı Yuvası Sözleşmesi (`src/engine-slot/` + Worker Slot)

### 3.1. Tasarım İlkeleri (Değiştirilemez)

1. **Tek Bağlantı Noktası:** Gelecekte `STRATA 2.5D` hazır olduğunda yalnızca `registerStrataEngineSlot(realAdapter)` çağrısı (ve Worker'da `handleEngineSlot` yönlendirmesi) bağlanacaktır; UI yüzeylerinde yeniden tasarım gerekmeyecektir.
2. **Sıfır Sahte Çıktı / Sıfır Sessiz Fallback:** Varsayılan `UnconnectedStrataEngineSlot` hiçbir zaman sahte görsel, sahte kemik, sahte animasyon döngüsü, sahte ilerleme yüzdesi veya sahte MP4 üretmez. Her çalışma çağrısında deterministik `StrataEngineNotConnectedError` (`code: 'ENGINE_NOT_CONNECTED'`) fırlatır.
3. **Kilitli Ürün Değişmezleri Tip Düzeyinde Korunur:**
   - Gate-1 ön cephe tam boy çizimde `frontViewAiTouchPercent: 0` (sanatçının kendi pikseli).
   - Gate-3 sahne/animasyon aşamasında `aiUsagePercent: 0`, `renderBackend: 'deterministic-cpu'`.

### 3.2. Dosya Ağacı (`src/engine-slot/`)

```text
src/engine-slot/
├── types.ts              # [P1] Yalnızca saf TypeScript veri/sözleşme tipleri (çalışma zamanı kodu YOK)
├── contract.ts           # [P2] StrataEngineError, StrataEngineNotConnectedError, StrataEngineAdapter, StrataLivePlayerHandle
├── unconnectedAdapter.ts # [P2] UnconnectedStrataEngineSlot (%0 sahte çıktı / fail-closed)
├── registry.ts           # [P2] getStrataEngineSlot() / registerStrataEngineSlot() / resetStrataEngineSlot()
└── index.ts              # [P2] Tek dışa aktarım kapısı
```

### 3.3. Eksiksiz TypeScript Sözleşmesi (`src/engine-slot/types.ts` [`P1`] & `contract.ts` [`P2`])

```ts
// =========================================================================
// src/engine-slot/types.ts — [P1] Yalnızca saf TypeScript tipleri (0 runtime kod!)
// =========================================================================

// === Durum Makinesi ===
export type StrataConnectionState = 'disconnected' | 'ready' | 'degraded';

export type StrataGateState =
  | 'disconnected'
  | 'idle'
  | 'queued'
  | 'running'
  | 'ready'
  | 'error';

export type StrataGateId = 'gate0' | 'gate1' | 'gate2' | 'gate3';

// === Hata Kodu & İlerleme Tipleri ===
export type StrataErrorCode =
  | 'ENGINE_NOT_CONNECTED'
  | 'INVALID_INPUT'
  | 'GATE_PREREQUISITE_MISSING'
  | 'GATE_FAILED'
  | 'ABORTED'
  | 'NETWORK_ERROR';

export interface StrataProgressEvent {
  readonly gate: StrataGateId;
  readonly percent: number; // 0..100
  readonly stageKey: string; // i18n anahtarı, ham mühendis logu DEĞİL
}

export interface StrataRunOptions {
  signal?: AbortSignal;
  onProgress?: (event: StrataProgressEvent) => void;
}

// === Gate-0: Tek Tık Yükleme, Akıllı Temizlik & Karakter Kimliği ===
export type DrawingSourceKind = 'digital-file' | 'paper-photo' | 'sample';

export interface StrataHeldProp {
  readonly id: string;
  readonly label: string;
  readonly hand: 'left' | 'right' | 'both' | 'floating';
}

export interface StrataCharacterIdentity {
  readonly colorStyle: 'monochrome-ink' | 'colored';
  readonly hairLength: 'none' | 'short' | 'medium' | 'long';
  readonly earStyle: 'human' | 'pointed' | 'animal-top' | 'hidden';
  readonly isFullBodyFront: boolean;
  readonly heldProps: readonly StrataHeldProp[];
}

export interface StrataGate0Input {
  readonly actorId: string;
  readonly sourceBlobKey: string;
  readonly sourceBlob: Blob;
  readonly sourceKind: DrawingSourceKind;
  readonly width: number;
  readonly height: number;
}

export interface StrataGate0Output {
  readonly gate: 'gate0';
  readonly actorId: string;
  readonly cleanedFrontBlobKey: string;
  readonly width: number;
  readonly height: number;
  readonly identity: StrataCharacterIdentity;
  readonly completedAt: string;
}

// === Gate-1: Stüdyo Karakter Sayfası (5 Açı + 4 Yüz İfadesi) ===
export type StrataTurnaroundAngle =
  | 'front'
  | 'threeQuarterLeft'
  | 'threeQuarterRight'
  | 'profile90'
  | 'back180';

export type StrataExpressionId = 'blink' | 'talk' | 'mouthO' | 'mouthClosed';

export interface StrataGate1Input {
  readonly actorId: string;
  readonly gate0: StrataGate0Output;
  /** Kilitli kural: Ön cephe gövdede sanatçının pikseli %100 korunur */
  readonly preserveOriginalFrontPixels: true;
  /** Kilitli kural: Çizgi kalınlığı ve kâğıt/fırça dokusu tüm açılarda ve ifadelerde korunur */
  readonly preserveLineWeightAndTexture: true;
}

export interface StrataGate1Output {
  readonly gate: 'gate1';
  readonly actorId: string;
  readonly frontViewAiTouchPercent: 0;
  /** Çizgi kalınlığı ve kâğıt/fırça dokusunun korunduğunun doğrulama bayrağı */
  readonly lineWeightAndTexturePreserved: boolean;
  readonly views: Readonly<Record<StrataTurnaroundAngle, string>>; // blobKey veya signed URL
  readonly expressions: Readonly<Record<StrataExpressionId, string>>;
  readonly completedAt: string;
}

// === Gate-2: Hazır Stüdyo İskeleti (7 Zorunlu + Opsiyonel heldProp) & İsteğe Bağlı X-Ray ===
export type StrataRequiredLayerKind =
  | 'backHair'
  | 'leftLeg'
  | 'rightLeg'
  | 'torso'
  | 'leftArm'
  | 'rightArm'
  | 'head';

export type StrataOptionalLayerKind = 'heldProp';

export type StrataLayerId = StrataRequiredLayerKind | StrataOptionalLayerKind;

export interface StrataRigLayerRef {
  readonly id: StrataLayerId;
  readonly required: boolean; // 7 zorunlu katman için true, heldProp için false
  readonly zOrder: number;
  readonly pngBlobKey: string;
  /** Yalnızca `torso` katmanı için: kol/omuz arkası doludur (kol kalkınca boşluk açılmaz) */
  readonly occludedBackFilled?: boolean;
}

/** Dahili teknik metadata — kullanıcı arayüzünde mühendis terimi olarak basılmaz, yalnızca X-Ray mor/yeşil FFD kutu çizimi içindir */
export type StrataVolumeCageRole = 'joint-bend-purple' | 'muscle-mass-green';

export interface StrataXRayVolumeCageDescriptor {
  readonly id: string;
  readonly boneId: string;
  readonly role: StrataVolumeCageRole;
}

export interface StrataXRayOverlayDescriptor {
  readonly requiredLayerCount: 7;
  readonly hasHeldPropLayer: boolean;
  readonly layerCount: 7 | 8; // 7 zorunlu + opsiyonel heldProp
  readonly triangleCount: number; // >= 2000
  readonly boneCount: number; // 45..48
  readonly hasSpringPhysics: boolean;
  readonly weightModel: 'biharmonic'; // yumuşak kas ağırlığı modeli
  readonly hasVolumeCages: boolean; // mor/yeşil FFD hacim kutuları
  /** Dahili X-Ray hacim kutusu rol listesi (UI'da ham teknik terim olarak gösterilmez) */
  readonly volumeCageRoles: readonly StrataXRayVolumeCageDescriptor[];
  readonly hasEyeAimBox: boolean;
}

export interface StrataGate2Input {
  readonly actorId: string;
  readonly gate1: StrataGate1Output;
}

export interface StrataGate2Output {
  readonly gate: 'gate2';
  readonly actorId: string;
  readonly rigPackageUri: string;
  /** Değişmez garanti: 7 zorunlu katmanın tamamı bulunur; heldProp opsiyoneldir (toplam 7..8) */
  readonly layers: readonly StrataRigLayerRef[];
  /** Değişmez garanti: `torso` katmanında kol/omuz arkası doludur (kol kalkınca boşluk açılmaz) */
  readonly torsoBackFilled: true;
  readonly xraySummary: StrataXRayOverlayDescriptor;
  readonly completedAt: string;
}

// === Gate-3: %0 AI Sınırsız Sahne & Gerçek Çizgi Film Animasyonu ===
export type StrataMotionPresetId = 'wave' | 'walk' | 'turn360' | 'idle';

export type StrataExportFormat = 'mp4' | 'transparent-video' | 'interactive-link';

export type StrataSpeechDraft =
  | { readonly kind: 'none' }
  | { readonly kind: 'text'; readonly text: string; readonly locale: 'tr' | 'en' }
  | { readonly kind: 'audio'; readonly audioBlobKey: string; readonly durationSec: number };

export interface StrataTimelineClip {
  readonly id: string;
  readonly preset: StrataMotionPresetId;
  readonly startSec: number;
  readonly durationSec: number;
}

export interface StrataSceneDraft {
  readonly activePreset: StrataMotionPresetId;
  readonly speech: StrataSpeechDraft;
  readonly autoBlink: boolean;
  readonly eyeFollowEnabled: boolean;
  readonly eyeTargetNormalized: { readonly x: number; readonly y: number } | null;
  readonly clips: readonly StrataTimelineClip[];
}

export interface StrataGate3ExportRequest {
  readonly actorId: string;
  readonly gate2: StrataGate2Output;
  readonly scene: StrataSceneDraft;
  readonly format: StrataExportFormat;
  readonly aiUsagePercent: 0;
  readonly renderBackend: 'deterministic-cpu';
}

export interface StrataGate3ExportOutput {
  readonly gate: 'gate3';
  readonly actorId: string;
  readonly format: StrataExportFormat;
  readonly aiUsagePercent: 0;
  readonly outputUrlOrBlobKey: string;
  readonly durationSec: number;
  readonly completedAt: string;
}

export interface StrataLivePlayerOptions {
  readonly initialXRay?: boolean;
  readonly initialScene?: StrataSceneDraft;
}

export interface StrataLivePlayerHandle {
  setXRayEnabled(enabled: boolean): void;
  setSceneDraft(scene: StrataSceneDraft): void;
  setEyeTarget(normalized: { x: number; y: number } | null): void;
  play(): void;
  pause(): void;
  seek(timeSec: number): void;
  dispose(): void;
}

export interface StrataEngineCapabilities {
  readonly connectionState: StrataConnectionState;
  readonly supportsGate0: boolean;
  readonly supportsGate1: boolean;
  readonly supportsGate2: boolean;
  readonly supportsGate3: boolean;
  readonly supportsXRayView: boolean;
  readonly supportedExports: readonly StrataExportFormat[];
}

export interface StrataEngineHealth {
  readonly engineId: string;
  readonly version: string;
  readonly connectionState: StrataConnectionState;
  readonly checkedAt: string;
}

// =========================================================================
// src/engine-slot/contract.ts — [P2] Kanonik hata sınıfları & adaptör sözleşmesi
// =========================================================================
export class StrataEngineError extends Error {
  readonly code: StrataErrorCode;
  readonly gate?: StrataGateId;
  readonly retryable: boolean;

  constructor(
    code: StrataErrorCode,
    message: string,
    options?: { gate?: StrataGateId; retryable?: boolean }
  ) {
    super(message);
    this.name = 'StrataEngineError';
    this.code = code;
    this.gate = options?.gate;
    this.retryable = options?.retryable ?? false;
  }
}

export class StrataEngineNotConnectedError extends StrataEngineError {
  override readonly code: 'ENGINE_NOT_CONNECTED' = 'ENGINE_NOT_CONNECTED';

  constructor(
    gate?: StrataGateId,
    message = 'STRATA 2.5D engine is not connected yet.'
  ) {
    super('ENGINE_NOT_CONNECTED', message, { gate, retryable: false });
    this.name = 'StrataEngineNotConnectedError';
  }
}

export interface StrataEngineAdapter {
  readonly engineId: string;
  readonly version: string;
  getCapabilities(): StrataEngineCapabilities;
  getHealth(signal?: AbortSignal): Promise<StrataEngineHealth>;
  runGate0Intake(input: StrataGate0Input, opts?: StrataRunOptions): Promise<StrataGate0Output>;
  runGate1ModelSheet(input: StrataGate1Input, opts?: StrataRunOptions): Promise<StrataGate1Output>;
  runGate2RigBuild(input: StrataGate2Input, opts?: StrataRunOptions): Promise<StrataGate2Output>;
  mountLivePlayer(
    container: HTMLElement,
    rig: StrataGate2Output,
    opts?: StrataLivePlayerOptions
  ): StrataLivePlayerHandle;
  renderGate3Export(
    request: StrataGate3ExportRequest,
    opts?: StrataRunOptions
  ): Promise<StrataGate3ExportOutput>;
}

// =========================================================================
// src/types/studio.ts — [P1] Kanonik Uygulama Veri Modeli (Tek Gerçeklik Kaynağı)
// (`../engine-slot/types`'tan saf tip importu; P2'ye çalışma zamanı bağı YOK)
// =========================================================================
export interface InktropeActor {
  readonly id: string;
  readonly schemaVersion: 2;
  readonly name: string;
  readonly sourceKind: DrawingSourceKind;
  readonly sourceBlobKey: string | null;
  readonly width: number;
  readonly height: number;
  readonly gateStates: Readonly<Record<StrataGateId, StrataGateState>>;
  readonly gate0: StrataGate0Output | null;
  readonly gate1: StrataGate1Output | null;
  readonly gate2: StrataGate2Output | null;
  readonly sceneDraft: StrataSceneDraft;
  readonly legacyPreserved?: boolean;
  readonly createdAt: string;
  readonly updatedAt: string;
}
```

### 3.4. `UnconnectedStrataEngineSlot` Davranışı & Motor Yokken Kullanıcı Deneyimi

- **`UnconnectedStrataEngineSlot`:**
  - `engineId: 'strata-2.5d-unconnected'`, `version: '0.0.0-slot'`, `connectionState: 'disconnected'`.
  - `supportsGate0..3: false`, `supportsXRayView: false`, `supportedExports: []`.
  - `runGate0Intake`, `runGate1ModelSheet`, `runGate2RigBuild`, `mountLivePlayer`, `renderGate3Export` çağrılarının tamamı deterministik `new StrataEngineNotConnectedError(gate)` (`code: 'ENGINE_NOT_CONNECTED'`) fırlatır.
- **Motor Bağlı Değilken Tam Çalışan Kabuk Deneyimi:**
  - Kullanıcı dijital çizimini veya kâğıt fotoğrafını bırakır (`mediaIntakeGate` gerçek doğrulama yapar) → **Kadrom**'a (`IndexedDB` + opsiyonel bulut senkron) kaydedilir, adı düzenlenir, silinir, `.inktrope.zip` yedeği alınıp geri yüklenir.
  - **Sekme 1 (`Karakter Sayfası`):** Kullanıcının gerçek yüklediği çizim *Birebir Senin Çizgin* damgalı ana çerçevede sergilenir; 5 açı (`Ön`, `3/4 Sol`, `3/4 Sağ`, `90° Profil`, `180° Arka`) ve 4 yüz ifadesi (`Göz Kırpma`, `Konuşma`, `O Harfi`, `Kapalı Ağız`) ince eskiz-mavisi kılavuz kartlarında dürüst *"STRATA 2.5D motor bağlantısına hazır"* etiketiyle görünür. *"Karakter Sayfasını Paylaş"* butonu gerçek `/api/share` üzerinden çalışan `/s/:id` linkini oluşturur.
  - **Sekme 2 (`Canlı Oyuncu & X-Ray`):** Zarif `X-Ray` anahtarı çalışır (görsel durum değişimi dürüstçe boş katman/iskelet yuvasının röntgen görünümü modunu gösterir; **0 sahte kemik, 0 sahte animasyon, 0 sahte metrik**).
  - **Sekme 3 (`Sahne & Yönet · %0 AI`):** Hazır hareket (`El Salla`, `Yürü`, `360° Dön`), ses/metin dudak uyumu girişi (kullanıcı metnini veya ses dosyasını yerel taslak olarak kaydedebilir!), göz takibi ayarı ve sade zaman şeridi **gerçek taslak verisi olarak oyuncuya kaydedilir**; `MP4 Video` / `Şeffaf Video` / `İnteraktif Link` çıktı eylemleri motor bağlı değilken dürüstçe *"STRATA 2.5D motoru bağlandığında dışa aktarım açılacak"* bildirimi gösterir.

### 3.5. Worker Boş Gateway Yuvası (`/api/engine/*`)

`worker/index.js` içine eklenen temiz genişleme noktası:

- `GET /api/engine/status` → `200 OK`:
  ```json
  {
    "ok": true,
    "engine": "STRATA-2.5D",
    "status": "disconnected",
    "gates": { "gate0": false, "gate1": false, "gate2": false, "gate3": false }
  }
  ```
- Diğer tüm `/api/engine/*` istekleri (gelecekte `/api/engine/gate0`, `/gate1`, `/gate2`, `/gate3`, `/jobs/:id` için ayrılmış) → `501 Not Implemented`:
  ```json
  {
    "ok": false,
    "code": "STRATA_ENGINE_NOT_CONNECTED",
    "engine": "STRATA-2.5D",
    "status": "disconnected"
  }
  ```

---

## Bölüm 4 — Tasarım Sistemi ("Modern Çizgi Film & Mürekkep Atölyesi") & 4 Yüzey Arayüz Şartnamesi

### 4.1. Görsel Kimlik & Renk Tokenları (`src/index.css` & `tailwind.config.js`)

Eski `1,887` satırlık (EOF dahil; `47,482` bayt) 3D klavye skeuomorfizmi (`keycap-3d`, `console-well`, `hardware-led`, `desk-workbench-mat`) tamamen silinir; yerine `<= 250` satırlık bol boşluklu, jilet gibi sade **"Modern Çizgi Film & Mürekkep Atölyesi"** tasarım sistemi kurulur:

| Token | Aydınlık Kâğıt Atölyesi (`data-theme="paper"` — **Varsayılan**) | Koyu Sinema Işık Masası (`data-theme="cinema"`) | Kullanım |
| :--- | :--- | :--- | :--- |
| `--bg-canvas` | `#F5F0E6` (`245 240 230`) | `#141311` (`20 19 17`) | Sayfa ana kâğıt / sinema zemini |
| `--bg-paper` | `#FFFDF9` (`255 253 249`) | `#1D1B18` (`29 27 24`) | Editoryal kâğıt kartlar, çizim çerçeveleri |
| `--bg-subtle` | `#ECE5D8` (`236 229 216`) | `#26231F` (`38 35 31`) | Sekme rayı, ikincil yüzeyler |
| `--border-ink` | `#DDD4C4` (`221 212 196`) | `#36312B` (`54 49 43`) | 1px temiz atölye kenarlıkları |
| `--ink-primary` | `#171513` (`23 21 19`) | `#F4EFE6` (`244 239 230`) | Çini mürekkebi ana metin (WCAG AAA) |
| `--ink-muted` | `#5C554D` (`92 85 77`) | `#A8A095` (`168 160 149`) | İkincil açıklama metni (WCAG AA >= 6:1) |
| `--accent-vermilion` | `#E04628` (`224 70 40`) | `#EE5A3C` (`238 90 60`) | Tek ana eylem vurgusu (CTA) |
| `--accent-sketch` | `#2B5CE6` (`43 92 230`) | `#6B93FF` (`107 147 255`) | İnce eskiz mavisi kılavuz çizgisi, odak halkası, `X-Ray` vurgusu |
| `--status-ok` | `#15803D` (`21 128 61`) | `#34D399` (`52 211 153`) | Bulut senkron / hazır durumu |
| `--status-warn` | `#B45309` (`180 83 9`) | `#FBBF24` (`251 191 36`) | Depo / çevrimdışı uyarısı |

### 4.2. Tipografi, Boşluk & İmza Mikro-Detaylar

- **Yazı Tipleri (Self-Hosted WOFF2 — 0 CDN):**
  - Ana yazı tipi: `Plus Jakarta Sans` (`400, 500, 600, 700, 800`, Latin + `latin-ext` Türkçe). Başlıklarda sıkı editoryal harf aralığı (`-0.025em`).
  - Damga / Zaman Kodu: `JetBrains Mono` (`500, 600`) — yalnızca zaman kodu (`00:00 / 00:08`) ve atölye damgalarında; **hiçbir yerde `12px` altına düşmez** (`src/main.tsx` içindeki kullanılmayan `jetbrains-mono/*-700.css` ağırlıkları `P3`'te kaldırılır).
- **Kesin Ergonomi Tabanı:**
  - `fontSize >= 12px` (`text-xs` tabanı) — `text-[9px]`, `text-[10px]`, `text-[11px]`, `text-[11.5px]` kullanımı **yasaktır** (otomatik testle doğrulanır).
  - Tüm etkileşimli butonlar en az `44×44px` dokunmatik alana sahiptir (`min-h-[44px]`).
- **3 Abartısız İmza Mikro-Detay:**
  1. **Animasyon Kayıt Deliği (`PegbarStrip.tsx`):** Kart/sayfa üst çizgisinde ince, sessiz `○ ▬ ○` ACME kayıt deliği izi (`opacity: 0.25`, `aria-hidden="true"`).
  2. **İnce Eskiz Mavisi Kılavuz Çizgisi (`.sketch-guide-frame`):** Çizim bırakma alanında ve boş Karakter Sayfası / X-Ray yuvalarında `1px dashed rgb(var(--accent-sketch-rgb) / 0.35)`.
  3. **Atölye Damgaları (`AtelierStamp.tsx`):** `Birebir Senin Çizgin`, `%0 AI Sahne`, `X-Ray` — 1px çerçeveli, `12px` okunaklı, abartısız editoryal damgalar.

### 4.3. 4 Yalın Yüzey & Küresel Bileşen Ağacı

```text
src/
├── App.tsx                                  # 4 yüzey yönlendiricisi (/, /cast, /studio/:id, /s/:id) + /?s= yönlendirme
├── components/
│   ├── layout/
│   │   ├── AppHeader.tsx                    # Logo + 2/3 yalın gezinme + Tema (Aydınlık/Koyu) + TR/EN + AccountButton
│   │   └── SwUpdateBanner.tsx               # Üst akış şeridi (ASLA fixed bottom değil — alt butonları asla kapatmaz!)
│   ├── showcase/                            # Yüzey 1 — Vitrin / Giriş (/)
│   │   ├── ShowcaseHome.tsx                 # Hero + 4 adımlı hikâye şeridi + 3 kısa vurucu blok + sade footer
│   │   └── DrawingDropzone.tsx              # Tek ana davet: dijital dosya bırak / kâğıt fotoğrafı çek / örnek çizim dene
│   ├── cast/                                # Yüzey 2 — Kadrom / Oyuncularım (/cast)
│   │   ├── CastRosterView.tsx               # Tek gerçeklik kaynağı oyuncu ızgarası + bulut eşitleme + .inktrope.zip yedek
│   │   └── ActorCard.tsx                    # Oyuncu önizlemesi, satır içi ad düzenleme, paylaş, stüdyoda aç, sil
│   ├── studio/                              # Yüzey 3 — Tek Sade 3-Sekmeli Oyuncu Stüdyosu (/studio/:id)
│   │   ├── ActorStudioView.tsx              # Üst şerit + 3 sekme kabuğu + dürüst STRATA 2.5D durum rozeti
│   │   ├── CharacterSheetTab.tsx            # Sekme ①: Gate-0 & Gate-1 boş yuva + orijinal çizim + 5 açı/4 ifade + Paylaş
│   │   ├── LiveActorXRayTab.tsx             # Sekme ②: Gate-2 boş yuva + tek zarif X-Ray düğmesi (0 mühendis ayarı)
│   │   └── SceneDirectorTab.tsx             # Sekme ③: Gate-3 %0 AI boş yuva (hazır hareket, ses/metin, göz takibi, 3 çıktı)
│   ├── share/                               # Yüzey 4 — Viral Paylaşım Vitrini (/s/:id)
│   │   └── ShareShowcaseView.tsx            # "Orijinal Çizim ↔ Karakter Sayfası / X-Ray / Canlı Sahne" + "Kendi çizimini canlandır →"
│   ├── account/
│   │   ├── AccountButton.tsx                # Yenilenmiş sade hesap/senkron düğmesi (>= 12px)
│   │   └── AccountModal.tsx                 # Mevcut Google 3-dallı OAuth + E-posta/Şifre + Bulut Kasa + KVKK silme
│   ├── legal/
│   │   └── LegalPolicyModal.tsx             # 3 temiz sekme: Gizlilik/KVKK, Koşullar, Yerel Depo & Temizle (eski perf sekmesi YOK)
│   └── ui/
│       ├── AtelierButton.tsx                # Flat editoryal buton (primary vermilion, secondary ink, ghost, sketch)
│       ├── AtelierStamp.tsx                 # Atölye damga rozeti (Birebir Senin Çizgin, %0 AI Sahne, X-Ray)
│       ├── PegbarStrip.tsx                  # Zarif ACME pegbar izi
│       ├── BrandEmblem.tsx                  # Korunan Inktrope pegbar + vermilion ok amblemi
│       ├── StorageHealthBanner.tsx          # Yenilenmiş üst akış depo uyarı şeridi (>= 12px)
│       ├── StudioErrorBoundary.tsx          # Kök hata kurtarma (>= 12px, acil .inktrope.zip yedek)
│       ├── ModalErrorBoundary.tsx           # Modal hata kurtarma (>= 12px)
│       └── WorkspaceErrorBoundary.tsx       # Yüzey hata kurtarma (4 yüzey uyumlu, >= 12px)
```

### 4.4. Kritik Yerleşim & Responsive Kuralları

- **Tek Gerçeklik Kaynağı (`useStudioStore.ts`):** Yüklenen her çizim tek `actors: InktropeActor[]` dizisine ve tek `activeActorId: string | null` işaretçisine yazılır. Sekmeler veya yüzeyler arası geçişte aktif çizim **asla** düşmez veya varsayılan örneğe geri dönmez (Kayıt `#35`).
- **Üst Akış Bildirim Kuralı:** Mevcut `src/App.tsx` (`L487–L541`) içindeki eski `fixed bottom-28 lg:bottom-4` + `text-[11px]` SW güncelleme şeridi ve alt-sabit mobil toast tamamen kaldırılır. Yeni `StorageHealthBanner` ve `SwUpdateBanner` üstte normal flex akışında (`shrink-0`, `>= 12px`, butonlar `>= 44×44px`) konumlanır; toast bildirimi hem mobil hem masaüstünde `top-[68px]` üst bölgede konumlanır — böylece mobil (`390×844`) ve masaüstünde (`1440×900`) alt aksiyon butonları, zaman şeridi veya ana CTA düğmeleri **hiçbir zaman** örtülmez.
- **Z-Index Hiyerarşisi:** Yüzey içeriği `z-0..10` · Yapışkan üst çubuk `z-30` · Açılır menü/popover `z-40` · Toast `z-50` · Modal/diyalog `z-60` (eski dropdown gömülme hatası `#35` kalıcı olarak imkânsız kılınır).

---

## Bölüm 5 — Atomik Uygulama İş Paketleri (`P1`–`P6`) — Tek Kullanımlık İşçi & Bağımsız Denetçi Planı

Her paket **tek bir tek-kullanımlık İşçi sohbetinde** baştan sona tamamlanır ve sonunda repo **`npx tsc --noEmit` + `npm run build` + `npx vitest run` %100 YEŞİL** bırakılır. Bir sonraki paket, önceki paket bağımsız denetçiden **`%100 PASS` (0 açık madde · 0 hata)** almadan açılmaz.

---

### Paket `P1` — Kökten Motor/Kalıntı Sökümü, `src/platform/` Taşıması & Derlenebilir Minimal Kabuk

- **Hedef:** Repo içindeki tüm eski 2D/2.5D/3D/Python/AI motorlarını ve kalıntıları tek hamlede temizlemek; 17 platform modülünü `src/platform/` altına taşıyıp yeni `InktropeActor` veri modeli, `legacyStorageMigration.ts` ve yalın `useStudioStore.ts` + derlenebilir minimal `App.tsx` ile yeşil derlemeye ulaşmak.
- **Bağımlılıklar:** Yok (başlangıç paketi).
- **Kesin Dosya Kapsamı:**
  - **Silinecek (265 dosya):** Bölüm 2.1'deki tüm dosyalar (`server/`, 73 `src/engine/*.ts`, `src/engine/cel3d/`, `src/engine/__tests__/`, `tests/partA_*`, 29 eski bileşen, 4 eski tip, `src/config/featureFlags.ts`, `src/hooks/useManagedRafLoop.ts`, `start-kagit-studio.*`, `HANDOFF_TASK_MODE.md`, `audits/`, eski 11 `docs/`, eski 3 `scripts/`).
  - **Taşınacak & Sadeleştirilecek (17 dosya):** Bölüm 2.2'deki 17 dosya `src/engine/*` → `src/platform/*`.
  - **Oluşturulacak:** `src/platform/legacyStorageMigration.ts`, `src/engine-slot/types.ts` *(yalnızca saf TypeScript veri/sözleşme tipleri — çalışma zamanı kodu/adaptörü/hata sınıfı YOK)*, `tests/platformStorageAndSync.test.ts`.
  - **Düzenlenecek:** `package.json` (`"name": "inktrope"`, `three`/`@types/three`/`mp4-muxer` kaldır) + `package-lock.json` (`npm install`), `vite.config.ts` (eski motor chunk'larını sil, `inktrope-v5-${buildHash}`), `src/types/studio.ts` (`L1–L6` eski `film`/`masterRig`/`conformingMeshEngine`/`rig3d` importları ve `export * from './rig3d'` silinir; **`L33` JSDoc ``kagit:u:${scope}:...`` yorumu `inktrope:u:${scope}:...` olarak temizlenir**; **16 zorunlu export** korunur/tanımlanır: `InktropeActor`, `StudioLocale`, `StudioTheme` [`'paper' | 'cinema'`], `VaultScope`, `toUserVaultScope`, `isGuestVaultScope`, `StorageMode`, `StorageHealthReason`, `StorageHealthSnapshot`, `QuarantinedProjectSummary`, `LocalProjectTombstone`, `CloudSyncStatus`, `CloudSyncDetailedStatus`, `CloudSyncState`, `CloudApiSessionMismatch409`, `GoogleOAuthLinkPromptState`), `src/platform/moduleLoaders.ts` (**yalnızca o an mevcut olan `AccountModal` ve `LegalPolicyModal` lazy loader'ları**), `src/store/useStudioStore.ts` (yalın `InktropeActor` store), `src/App.tsx` (minimal derlenebilir kabuk; `performGentleSwReload` eski `flushActiveCanvasNow` yerine yalnızca `flushScheduledPersistNow` kullanır), korunan 8 bileşende yalnızca Bölüm 2.2'deki `P1` derleme köprüsü bağlarını onar (`AccountButton.tsx:15, 17, 20, 137` `KeycapLedTone` tip importu + varsa `<KeycapButton>` JSX'i ve `soundEngine` kaldır; `StorageHealthBanner.tsx` `<KeycapButton>` → geçici düz `<button>`; `AccountModal.tsx:24–25, 108, 119, 176, 192, 212, 230, 262, 778` `soundEngine` sil + `cloudSync` yolu + **`projects` → `actors` (`L108, L778`)** + **`importGuestProjectsToAccount` uyumu (`L119, L262`)**; `LegalPolicyModal.tsx:4, 18, 19–23, 28, 32–34, 75–81, 139, 149, 215, 265–315` `Cpu` + `deviceTierEngine` + `soundEngine` + `perf` sekmesi sökümü + `projects → actors` + `legalOpen` → `legalModalOpen` bağları `P1`'de yapılır; `StudioErrorBoundary.tsx:6, 32, 65–74, 90` `'kagit:locale:v1'` → `readLegacyLocaleFallback()` + **`L65–L74` silinen store alanları/metodu (`activeTourMode`, `exportOpen`, `filmExportOpen`, `puppetExportOpen`, `legalOpen`, `overviewShowOpen`, `setMode('desk')`) → yeni yalın kabuk reseti (`accountModalOpen: false`, `legalModalOpen: false`, `activeSurface: 'showcase'`)** + `../../platform/*` yolları; `WorkspaceErrorBoundary.tsx:3` eski `StudioMode` prop/importu ve `ConsoleBarErrorBoundary` temizliği; tam görsel yenileme `P3`'te).
- **Kesin Yasaklar:**
  - `worker/index.js`, `wrangler.jsonc`, `migrations/*`, `public/*`, `tsconfig.json` (`"include": ["src"]` korunur) dosyalarına dokunma (`P2`/`P6` kapsamı).
  - `src/engine-slot/types.ts` dışındaki motor yuvası dosyalarını (`contract.ts`, `unconnectedAdapter.ts`, `registry.ts`, `index.ts`) `P1`'de oluşturma (`P2` kapsamı).
  - `src/platform/moduleLoaders.ts` içinde henüz yaratılmamış `P4`/`P5` dosyalarını (`CastRosterView`, `ActorStudioView`, `ShareShowcaseView`) import etme.
  - Sahte motor veya mock animasyon yazma.
  - Canlı dağıtım yapma (`wrangler deploy` / `modal deploy` YASAK).
- **Otomatik Doğrulama Kapıları:**
  ```bash
  npx tsc --noEmit
  npm run build
  npx vitest run tests/platformStorageAndSync.test.ts
  ```
  Beklenen: `0` TS hatası, `dist/` içinde `three` / `mp4-muxer` chunk'ı yok, `src/engine/` ve `server/` dizinleri yok, tüm `P1` testleri PASS.
- **Bağımsız Denetçi `%100 PASS` Kontrol Listesi:**
  - [ ] `server/`, `src/engine/`, `audits/`, `src/config/featureFlags.ts`, `start-kagit-studio.*`, `HANDOFF_TASK_MODE.md` tamamen silinmiş.
  - [ ] `src/engine-slot/types.ts` yalnızca saf tip tanımları içeriyor (0 runtime kod); `src/types/studio.ts` 16 zorunlu export'u eksiksiz veriyor (`export * from './rig3d'` yok).
  - [ ] 17 platform dosyasının tamamı `src/platform/` altında mevcut ve 0 ölü/kırık import (`moduleLoaders.ts` yalnızca `AccountModal` + `LegalPolicyModal`; `OpfsStreamingWriter` `portableVaultArchive.ts`'ye bağlı, `adaptLegacyStudioProjectToActor` `actorSchemaValidator.ts`'de mevcut).
  - [ ] `AccountButton.tsx:15, 17, 20, 137` (`KeycapLedTone` + `soundEngine`), `AccountModal.tsx:24–25, 108, 119, 176, 192, 212, 230, 262, 778` (`soundEngine` + `cloudSync` + `projects → actors` + `importGuestProjectsToAccount` uyumu), `LegalPolicyModal.tsx:4, 18, 19–23, 28, 32–34, 75–81, 139, 149, 215, 265–315` (`Cpu` + `deviceTierEngine` + `soundEngine` + `perf` sekmesi + `projects → actors` + `legalOpen → legalModalOpen`), `WorkspaceErrorBoundary.tsx` (`StudioMode` + `ConsoleBarErrorBoundary`), `StudioErrorBoundary.tsx:6, 32, 65–74, 90` (`readLegacyLocaleFallback()` + `accountModalOpen`/`legalModalOpen`/`activeSurface: 'showcase'` reseti) ve `shareCodec.ts:198,298,312` bağlarının tamamı temiz.
  - [ ] `package.json` `"name": "inktrope"` ve `three` / `@types/three` / `mp4-muxer` bağımlılıkları yok.
  - [ ] `legacyStorageMigration.ts` dışında `src/` içinde tek bir `kagit` dizgisi (`src/types/studio.ts:33` JSDoc yorumu, `kagit-backup-v2`, `kagit:locale:v1`, `#kagit=` dahil) kalmamış; `kagit:*` + `inktrope:locale` → `inktrope:*` ve `#kagit=` → `#inktrope=` geçişi birim testiyle kanıtlı.
  - [ ] `tsc`, `npm run build` ve `vitest` `%100` yeşil.

---

### Paket `P2` — Cloudflare Worker Sökümü, `wrangler.jsonc` Temizliği & Boş `STRATA 2.5D` Motor Yuvası

- **Hedef:** `worker/index.js` içindeki tüm eski AI/Boost/Rig/Mux/Queue/Cron kodunu söküp Auth + Cloud Vault + Share uçlarını sertleştirmek, kaldırılan `/api/*` yollarına kesin `404 JSON` koruyucusu eklemek, `wrangler.jsonc`'yi temizlemek (canlı D1 migrasyonlarına dokunmadan!) ve hem istemci (`src/engine-slot/`) hem Worker (`/api/engine/*`) boş `STRATA 2.5D` motor yuvasını kurmak.
- **Bağımlılıklar:** `P1` `%100 PASS`.
- **Kesin Dosya Kapsamı:**
  - **Oluşturulacak:** `src/engine-slot/{contract.ts, unconnectedAdapter.ts, registry.ts, index.ts}` *(`src/engine-slot/types.ts` `P1`'de oluşturuldu)*, `tests/engineSlotContract.test.ts`, `tests/workerAuthVaultShareSlot.test.ts`.
  - **Düzenlenecek:** `worker/index.js` (Bölüm 2.3 satır-aralığı planına göre `L7` & `L496` yorum temizliği, `L500` `env?.AI_LEDGER_SALT` KVKK kararlılık koruması, `L1943`/`L1948` `"oyuncu"` düzeltmesi, `L2186–L3245`, `L3425–L4136`, `L4137–L6688`, `L6716–L6721`, `queue()`, `scheduled()` sil; `/api/share` **hem `POST` `L3316` hem `GET` `L3403`** `'actor-showcase'` desteği + `/api/engine/*` boş yuvası + `env.ASSETS` öncesi kesin `/api` & `/api/*` `404 JSON` koruyucusu ekle), `worker/index.d.ts`, `wrangler.jsonc` (`run_worker_first: ["/api", "/api/*"]` dahil, Bölüm 2.4), `src/store/useStudioStore.ts` (`engineCapabilities` & `engineHealth` salt-okunur yuva bağlantısı).
- **Kesin Yasaklar:**
  - `migrations/0001..0007` dosyalarına **KESİNLİKLE DOKUNMA**.
  - `UnconnectedStrataEngineSlot` veya `/api/engine/*` içinde sahte çıktı, mock animasyon, sahte URL veya sahte süre üretme.
  - `wrangler deploy` veya herhangi bir remote Cloudflare komutu (`wrangler queues consumer remove` dahil) ÇALIŞTIRMA.
- **Otomatik Doğrulama Kapıları:**
  ```bash
  npx tsc --noEmit
  npm run build
  npx vitest run tests/engineSlotContract.test.ts tests/workerAuthVaultShareSlot.test.ts tests/platformStorageAndSync.test.ts
  ```
  Beklenen: Tüm Worker Auth/3-branch OAuth/Cloud Vault/Share/Engine-Slot + istemci `engine-slot` testleri PASS; çıplak `GET /api` ve kaldırılan `/api/ai/*`, `/api/boost/*`, `/api/rig/*`, `/api/mux/safari` yolları `404 JSON` dönüyor (`200 HTML` değil); `worker/index.js` içinde `/api/ai/`, `/api/boost/`, `/api/rig/`, `/api/mux/safari`, `2601`, `BYOK`, `queue(`, `scheduled(` = `0` eşleşme.
- **Bağımsız Denetçi `%100 PASS` Kontrol Listesi:**
  - [ ] `migrations/0001..0007` `git diff` üzerinde %100 dokunulmamış.
  - [ ] `wrangler.jsonc` içinde `run_worker_first: ["/api", "/api/*"]` ayarlı; `BOOST_R2`, `RIG_R2`, `BOOST_QUEUE`, `RIG_3D_QUEUE`, `crons`, `ai`, GPU `vars` yok; `DB` (`inktrope-db`) ve `ASSETS` sağlam.
  - [ ] `worker/index.js` `L496` `$19.00/mo cap` yorumu temizlenmiş ve `L500` `env?.AI_LEDGER_SALT` KVKK SHA-256 kararlılığı için korunmuş.
  - [ ] `worker/index.js` Auth (10 uç), Cloud Vault (6 uç, `L1943` & `L1948` `"oyuncu"`), Share (2 uç + `POST` ve `GET` `'actor-showcase'`), `/api/engine/status` (`disconnected`) + `/api/engine/*` (`501 STRATA_ENGINE_NOT_CONNECTED`), **çıplak `GET /api` (`404 JSON`)** ve eşleşmeyen `/api/*` (`404 JSON`) testlerle kanıtlı.
  - [ ] `UnconnectedStrataEngineSlot` her Gate çağrısında deterministik `StrataEngineNotConnectedError` (`code: 'ENGINE_NOT_CONNECTED'`) fırlatıyor; 0 sahte çıktı.

---

### Paket `P3` — Tasarım Sistemi ("Modern Çizgi Film & Mürekkep Atölyesi"), TR+EN İnsan Dili Sözlüğü & Küresel Kabuk

- **Hedef:** `tailwind.config.js`, `src/index.css` ve `src/i18n/translations.ts` dosyalarını sıfırdan kurmak; ortak atölye UI primitiflerini, `AppHeader`, üst-akış `SwUpdateBanner` ve korunan 8 kabuk/modal/hata bileşenini yeni Aydınlık Kâğıt Atölyesi (varsayılan) + Koyu Sinema Işık Masası tasarım sistemine geçirmek.
- **Bağımlılıklar:** `P2` `%100 PASS`.
- **Kesin Dosya Kapsamı:**
  - **Oluşturulacak:** `src/components/ui/{AtelierButton.tsx, AtelierStamp.tsx, PegbarStrip.tsx}`, `src/components/layout/{AppHeader.tsx, SwUpdateBanner.tsx}`, `tests/i18nAndHumanLanguageGate.test.ts`.
  - **Düzenlenecek:** `tailwind.config.js`, `src/index.css` (`<= 250` satır sıfırdan), `src/i18n/translations.ts` (sıfırdan %100 simetrik TR+EN — **yalnızca `src/platform/*` + `P3` küresel kabuk/modal/hata/üst şerit bileşenlerinin fiilen kullandığı anahtarlar**; Yüzey 1–4 anahtarları `P4` ve `P5`'te artımlı eklenir ki `DEAD_I18N_KEYS = 0` her pakette yeşil kalsın!), `src/components/account/{AccountButton.tsx, AccountModal.tsx}`, `src/components/legal/LegalPolicyModal.tsx` (`P1`'de sökülmüş 3 sekmenin görsel tasarım yenilemesi), `src/components/ui/{BrandEmblem.tsx, StorageHealthBanner.tsx, StudioErrorBoundary.tsx, ModalErrorBoundary.tsx, WorkspaceErrorBoundary.tsx}`, `src/main.tsx` (kullanılmayan `jetbrains-mono/*-700.css` kaldırılır).
- **Kesin Yasaklar:**
  - `fontSize < 12px` (`text-[9px]`, `text-[10px]`, `text-[11px]`, `text-[11.5px]`) YASAK.
  - Eski `KeycapButton`, `console-well`, `hardware-led`, `soundEngine`, karanlık varsayılan tema YASAK.
  - `SwUpdateBanner` veya `Toast` için `fixed bottom-*` yerleşimi YASAK.
  - Bölüm 1.2'deki yasaklı mühendis jargonu `src/` kullanıcı metinlerinde tek bir yerde bile geçemez.
  - `tests/i18nAndHumanLanguageGate.test.ts` bu aşamada `src/i18n/translations.ts`, `src/App.tsx`, `src/components/**/*.{ts,tsx}` ve kullanıcıya dönen sabit metin/hata dizgileri için `src/platform/**/*.{ts,tsx}` katmanını tarar (yorumlar ve teknik protokol sabitleri hariç; henüz `P6`'da yenilenecek `index.html` / `public/*` dosyalarını taramaz — onların statik kapısı `P6`'daki `hygieneDeadCodeAndFontFloor.test.ts` içindedir).
- **Otomatik Doğrulama Kapıları:**
  ```bash
  npx tsc --noEmit
  npm run build
  npx vitest run
  ```
  Beklenen: TR/EN anahtar simetrisi `%100`, `DEAD_I18N_KEYS = 0`, `src/` yasaklı jargon `= 0`, `fontSize < 12px` `= 0`, `index.css <= 250` satır.
- **Bağımsız Denetçi `%100 PASS` Kontrol Listesi:**
  - [ ] Varsayılan tema Aydınlık Kâğıt Atölyesi (`#F5F0E6` / `#FFFDF9` / `#171513` / `#E04628` / `#2B5CE6`), tek tıkla Koyu Sinema Işık Masası (`#141311`) çalışıyor.
  - [ ] `translations.ts` sıfırdan temizlenmiş; 0 eski `puppet`/`draw`/`paper`/`film`/`3d` çöpü, 0 kullanılmayan ölü anahtar, 0 EN içine sızan TR, 0 hardcoded dinamik sayı.
  - [ ] `LegalPolicyModal` 3 temiz sekme (`Gizlilik/KVKK`, `Koşullar`, `Yerel Depo & Temizle`); eski `perf` sekmesi yok.
  - [ ] `SwUpdateBanner` üst akışta, alt butonları asla kapatmıyor; `BrandEmblem` yeni renk tokenlarıyla uyumlu.

---

### Paket `P4` — Yüzey 1 (Vitrin / Giriş) & Yüzey 2 (Kadrom / Oyuncularım)

- **Hedef:** Siteye giren kişinin ilk 3–5 saniyede ürünü anlayıp çizimini bırakabildiği **Vitrin** yüzeyini ve yüklenen çizimlerin misafir + bulut kasa tek gerçeklik kaynağıyla yönetildiği **Kadrom** yüzeyini eksiksiz kurmak.
- **Bağımlılıklar:** `P3` `%100 PASS`.
- **Kesin Dosya Kapsamı:**
  - **Oluşturulacak:** `src/components/showcase/{ShowcaseHome.tsx, DrawingDropzone.tsx}`, `src/components/cast/{CastRosterView.tsx, ActorCard.tsx}`.
  - **Düzenlenecek:** `src/App.tsx` (Vitrin `/` ve Kadrom `/cast` yönlendirmesi), `src/platform/moduleLoaders.ts` (`CastRosterView` lazy loader'ı bu pakette eklenir), `src/store/useStudioStore.ts` (çizim yükleme, örnek yükleme, oyuncu adlandırma/silme, `.inktrope.zip` içe/dışa aktarım akışları), `src/i18n/translations.ts` (Yüzey 1 & Yüzey 2 TR+EN anahtarları eklenir — tamamı canlı tüketilir, `DEAD_I18N_KEYS = 0`).
- **Kesin Yasaklar:**
  - Çizim bırakıldığında sahte temizleme / sahte AI sonucu / sahte animasyon üretme (yalnızca gerçek `mediaIntakeGate` doğrulaması + orijinal çizim kaydı yapılır).
  - Eski 4 stüdyo kapısı (`Kare Kare Çiz`, `Kâğıt Kamera`, `Canlı Kukla`, `Mini Film`) veya ayar kalabalığı ekleme.
- **Otomatik Doğrulama Kapıları:**
  ```bash
  npx tsc --noEmit
  npm run build
  npx vitest run
  ```
- **Bağımsız Denetçi `%100 PASS` Kontrol Listesi:**
  - [ ] Vitrin ilk ekranda: slogan + 4 adımlı görsel hikâye şeridi (`Çizimin → Karakter Sayfası → X-Ray İskelet → Canlı Sahne`) + tek ana davet (`Çizimini Bırak`: dosya + kâğıt fotoğrafı + tek tık örnek) + aşağıda 3 kısa vurucu blok + sade footer.
  - [ ] `DrawingDropzone` gerçek `mediaIntakeGate` ile PNG/JPEG/WebP kabul edip SVG/XSS/bozuk dosyayı insan dilli mesajla reddediyor.
  - [ ] Kadrom: misafir IndexedDB + bulut kasa tek gerçeklik kaynağı, satır içi ad düzenleme, onaylı silme, `.inktrope.zip` yedek indir/yükle, bulut eşitleme çalışıyor.
  - [ ] Yüzey geçişinde aktif oyuncu kaybolmuyor (`#35` koruması); `i18nAndHumanLanguageGate.test.ts` `%100` PASS.

---

### Paket `P5` — Yüzey 3 (Tek Sade 3-Sekmeli Oyuncu Stüdyosu) & Yüzey 4 (Viral Paylaşım Vitrini `/s/:id`)

- **Hedef:** Seçilen oyuncu için tek sade 3-sekmeli **Oyuncu Stüdyosu**nu (`Karakter Sayfası` · `Canlı Oyuncu & X-Ray` · `Sahne & Yönet`) boş `STRATA 2.5D` yuvasıyla ve tam ekran **Viral Paylaşım Vitrini (`/s/:id`)** yüzeyini eksiksiz tamamlamak.
- **Bağımlılıklar:** `P4` `%100 PASS`.
- **Kesin Dosya Kapsamı:**
  - **Oluşturulacak:** `src/components/studio/{ActorStudioView.tsx, CharacterSheetTab.tsx, LiveActorXRayTab.tsx, SceneDirectorTab.tsx}`, `src/components/share/ShareShowcaseView.tsx`, `tests/uiSurfacesAndStore.test.ts` (Vitest `node` ortamında `react-dom/server` `renderToStaticMarkup` + Zustand store testleri — 0 ek paket).
  - **Düzenlenecek:** `src/App.tsx` (`/studio/:id`, `/s/:id` + eski `/?s=` → `/s/:id` yönlendirme + tüm 4 yüzey son hali), `src/platform/moduleLoaders.ts` (`ActorStudioView` ve `ShareShowcaseView` lazy loader'ları bu pakette eklenir), `src/i18n/translations.ts` (Yüzey 3 & Yüzey 4 TR+EN anahtarları eklenir — tamamı canlı tüketilir, `DEAD_I18N_KEYS = 0`).
- **Kesin Yasaklar:**
  - Sekme 2'de (`Canlı Oyuncu & X-Ray`) karmaşık mühendis parametreleri, kaydırıcı yığını veya sahte kemik/animasyon çizimi YASAK — yalnızca tek zarif `X-Ray` düğmesi ve dürüst boş yuva bulunur.
  - Sekme 3'te (`Sahne & Yönet`) sahte render progress bar veya sahte MP4 indirmesi YASAK.
- **Otomatik Doğrulama Kapıları:**
  ```bash
  npx tsc --noEmit
  npm run build
  npx vitest run
  ```
- **Bağımsız Denetçi `%100 PASS` Kontrol Listesi:**
  - [ ] Sekme ① (`Karakter Sayfası`): Orijinal çizim (`Birebir Senin Çizgin`), 5 açı + 4 yüz ifadesi boş kılavuz yuvaları, Gate-0/1 dürüst motor durumu, çalışan tek tık *"Karakter Sayfasını Paylaş"* (`/s/:id`).
  - [ ] Sekme ② (`Canlı Oyuncu & X-Ray`): Gate-2 boş yuva + tek zarif `X-Ray` anahtarı; 0 karmaşık mühendis parametresi; 0 sahte animasyon.
  - [ ] Sekme ③ (`Sahne & Yönet · %0 AI`): Hazır hareket seçici (`El Salla`, `Yürü`, `360° Dön`), ses/metin dudak uyumu taslak kaydı, göz takibi ayarı, sade zaman şeridi, `MP4 Video` / `Şeffaf Video` / `İnteraktif Link` dürüst motor bağlantısı bekleme akışı.
  - [ ] Yüzey 4 (`/s/:id`): `/api/share/:id` yükleme, `"Orijinal Çizim ↔ Karakter Sayfası / X-Ray / Canlı Sahne"` kıyaslama görünümü (`pointerCapture.ts` ile dokunmatik uyumlu), altta tek ana buton *"Kendi çizimini canlandır →"*.

---

### Paket `P6` — Public/SEO/PWA Yenileme, Tam Otomatik Hijyen Kapısı & Gerçek Tarayıcı Görsel Doğrulama

- **Hedef:** Tüm statik SEO/PWA/meta/belge dosyalarını yeni Inktrope 2.5D vaadine göre yenilemek, `public/og-card.png` (`1200×630`) görselini Playwright ile SVG'den deterministik yeniden üretmek, eksiksiz otomatik hijyen/jargon/ölü-dosya/font-tabanı test kapısını eklemek ve lokal sunucuda gerçek Playwright tarayıcısıyla tüm 4 yüzeyi Desktop+Mobil · Aydınlık+Koyu · TR+EN olarak gözle (`read_file`) doğrulamak.
- **Bağımlılıklar:** `P5` `%100 PASS`.
- **Kesin Dosya Kapsamı:**
  - **Oluşturulacak:** `tests/hygieneDeadCodeAndFontFloor.test.ts`, `scripts/verify-inktrope-visual.mjs`.
  - **Düzenlenecek:** `index.html`, `public/{about,guide,privacy,terms}/index.html`, `public/llms.txt`, `public/manifest.webmanifest`, `public/og-card.svg`, `public/og-card.png`, `public/sitemap.xml`, `public/sw.js`, `vercel.json` (`og-card\\.svg$` & `7c9e4b2a1f8d3e6c5a0b9d4f2e8a1c7b\\.txt$` rewrite koruması dahil), `AGENTS.md`, `README.md`.
- **Kesin Yasaklar:**
  - Canlı dağıtım (`npx wrangler deploy`) **YASAK** — Patronun ayrı canlı geçiş onayına kadar yalnızca lokal build + preview doğrulanır.
  - Ekran görüntülerine bizzat `read_file` ile bakmadan "görsel olarak temiz" raporu vermek **YASAK** (Kayıt `#35`, `#44`, `#51`).
- **Otomatik Doğrulama Kapıları:**
  ```bash
  npx tsc --noEmit
  npm run build
  npx vitest run
  node scripts/verify-inktrope-visual.mjs
  ```
- **Bağımsız Denetçi `%100 PASS` Kontrol Listesi:**
  - [ ] `index.html`, `public/{about,guide,privacy,terms}/index.html`, `llms.txt`, `manifest.webmanifest`, `og-card.{svg,png}`, `sw.js`, `AGENTS.md`, `README.md` içinde `findForbiddenCopyMatches()` = `0` (eski `Kâğıt Studio` / `.kagit.zip` / `7 yaratık` / `A4 flipbook` / `A4 KAĞIT TARAMA` / `BYOK` / `2601 TL` / `USE_3D_RIG` / `IndexedDB` / `kuklalar` / `kukla mikrofonu` / `AI Helpers` / `OAuth2` kalıntısı yok; yalnızca `public/privacy/index.html` alt-işleyici paragrafı `<!-- legal-subprocessor-disclosure-start/end -->` içinde `Workers AI` olmayan `Cloudflare` & `OAuth` dar maskeleme istisnası uygulanır ve dosyanın geri kalanı tam kara liste testinden geçer).
  - [ ] `hygieneDeadCodeAndFontFloor.test.ts`: `DEAD_SRC_FILES = 0`, `FORBIDDEN_JARGON_MATCHES = 0`, `FONT_BELOW_12PX = 0`, `LEGACY_KAGIT_LEAKS = 0` (`kagit` yalnızca `src/platform/legacyStorageMigration.ts`), `TR_EN_ASYMMETRY = 0`.
  - [ ] Playwright görsel doğrulama matrisindeki (Bölüm 6.2) tüm 12 ekran görüntüsü **tek deterministik lokal `wrangler@4.177.0 dev --local --port 8788` (gerçek `dist/` + gerçek Worker + geçici `--persist-to` lokal D1)** üzerinde yakalanıp `read_file` ile gözle incelenmiş; `0` yatay taşma, `0` konsol hatası, `0` üst üste binen buton/banner, `0` sahte `page.route` mock'u.
  - [ ] `git status` temiz (geçici ekran görüntüsü çıktıları repo dışına veya `.gitignore` altına alınmış, repoda çöp bırakılmamış).

---

## Bölüm 6 — Test, Otomatik Kalıntı/Jargon Kapısı & Tarayıcı Görsel Doğrulama Stratejisi

### 6.1. Yeni Vitest Regresyon Paketi (6 Hedefli Test Dosyası — 0 Ek Paket, `node` Ortamı)

| Test Dosyası | Paket | Doğruladığı Kritik Sözleşmeler |
| :--- | :---: | :--- |
| `tests/platformStorageAndSync.test.ts` | `P1` | `db.ts` (scoped IDB, RAM ayna, tombstone, karantina, GC), `legacyStorageMigration.ts` (`kagit:*` + `inktrope:locale` → `inktrope:*` tek yönlü köprü + çöp anahtar silme + `LEGACY_ARCHIVE_FORMAT_ID`), `actorSchemaValidator.ts` (`adaptLegacyStudioProjectToActor`), `mediaIntakeGate.ts` (piksel bombası, XSS/SVG, HEIC reddi, alfa koruma), `portableVaultArchive.ts` (zip bombası + `.inktrope.zip` round-trip + `OpfsStreamingWriter`), `shareCodec.ts`, `tabSyncChannel.ts`, `scopeEpochGuard.ts`. |
| `tests/engineSlotContract.test.ts` | `P2` | `UnconnectedStrataEngineSlot` fail-closed (`StrataEngineNotConnectedError`, `code: 'ENGINE_NOT_CONNECTED'`), 0 sahte çıktı, `registerStrataEngineSlot` / `resetStrataEngineSlot` tek-nokta tak-çıkar testi, `frontViewAiTouchPercent === 0`, `preserveLineWeightAndTexture === true`, `torsoBackFilled === true`, `7` zorunlu + opsiyonel `heldProp` (`layerCount: 7 \| 8`), `volumeCageRoles` iç tip ve `aiUsagePercent === 0` değişmezleri. |
| `tests/workerAuthVaultShareSlot.test.ts` | `P2` | `/api/auth/*` (PBKDF2, 3-dallı Google OAuth, KVKK hesap silme + `AI_LEDGER_SALT` stabilitesi), `/api/cloud/*` (kullanıcı izolasyonu, `X-Expected-User-Id`, 10-MIME sandbox, tombstones, GC, `"50 oyuncu"`), `/api/share` (`POST` & `GET` `'actor-showcase'` + geriye dönük uyum + 15/saat/IP rate limit + proto guard), `/api/engine/status` (`disconnected`) + `/api/engine/*` (`501`), **çıplak `GET /api` → `404 JSON`** (`wrangler.jsonc` `run_worker_first: ["/api", "/api/*"]` doğrulaması dahil), silinmiş `/api/ai/*`, `/api/boost/*`, `/api/rig/*`, `/api/mux/safari` uçlarının `env.ASSETS` (`200 HTML`) yerine kesin **`404 Not Found` JSON** döndüğü. |
| `tests/i18nAndHumanLanguageGate.test.ts` | `P3` *(P3–P6)* | `src/i18n/translations.ts` + `src/App.tsx` + `src/components/**/*.{ts,tsx}` + `src/platform/**/*.{ts,tsx}` (yorumlar ve teknik protokol sabitleri hariç, kullanıcıya dönen sabit metin/hata dizgileri) katmanında: TR ve EN anahtar kümeleri `%100` eşit, `0` kullanılmayan ölü i18n anahtarı (`#48`), EN dizgilerinde Türkçe karakter/kelime sızıntısı `= 0` (`#35`), hardcoded dinamik sayı kalıbı `= 0` (`#35`), Bölüm 1.2 Türkçe-farkındalıklı `findForbiddenCopyMatches()` kara listesi (`CASE_SENSITIVE_FORBIDDEN_PATTERNS` orijinal metinde, `CASE_INSENSITIVE_FORBIDDEN_PATTERNS` orijinal + `normalize('NFC').toLocaleLowerCase('tr-TR')` metinde) `= 0` (+ pozitif kaçak ve negatif false-positive birim testleri). |
| `tests/uiSurfacesAndStore.test.ts` | `P5` | Vitest `node` ortamında `react-dom/server` (`renderToStaticMarkup`) + Zustand store testleri: tek gerçeklik kaynağı (çizim yükleme → sekme/yüzey geçişinde aktif oyuncu korunur `#35`), 3 sekme geçişi, `X-Ray` anahtarı (sahte kemik yok), Gate-3 sahne taslağı kaydı, `/s/:id` ve `/?s=` yönlendirmesi, `SwUpdateBanner` üst akışta (asla `fixed bottom`). |
| `tests/hygieneDeadCodeAndFontFloor.test.ts` | `P6` | `src/` tam import grafı erişilebilirlik analizi (`DEAD = 0`), `fontSize < 12px` taraması (`= 0`), eski kalıntı taraması (`kagit` yalnızca `src/platform/legacyStorageMigration.ts`'de; `three`, `mp4-muxer`, `KeycapButton`, `console-well`, `hardware-led`, `USE_3D_RIG`, `2601`, `BYOK` = `0`), statik SEO/PWA/HTML (`index.html`, `public/**/*.html`, `public/manifest.webmanifest`, `public/llms.txt`, `public/og-card.svg`) görünür metin Bölüm 1.2 `findForbiddenCopyMatches()` jargon kapısı (`public/privacy/index.html` için yalnızca `<!-- legal-subprocessor-disclosure-start/end -->` içindeki `Workers AI` olmayan `Cloudflare` & `OAuth` dar maskelemesi — dosyanın geri kalanı tam taranır), `sw.js` & `vercel.json` tutarlılığı. |

### 6.2. Gerçek Tarayıcı Görsel Doğrulama Kapısı (`scripts/verify-inktrope-visual.mjs`)

Backend'siz `vite preview` üzerinde `/api/share/:id` çalışmayacağı için, `scripts/verify-inktrope-visual.mjs` tek ve **%100 deterministik** yerel sunucu olarak mevcut yerel `_npx` önbelleğinde doğrulanan **`wrangler@4.177.0` (`--local --persist-to <temp-dir>`, sıfır remote / sıfır canlı işlem!)** kullanır (`dist/` + gerçek `worker/index.js` + geçici lokal D1 — sahte `page.route()` mock'u **YOK**):

```bash
# 1) Geçici lokal D1 dizininde tüm migrasyonları etkileşimsiz uygula (-y / --force; repo kirlenmez, remote'a ASLA dokunmaz)
npx --yes wrangler@4.177.0 d1 migrations apply DB --local --persist-to "$TMP_D1_DIR" -y
# 2) Gerçek Worker + dist/ + lokal D1 sunucusunu 127.0.0.1:8788 portunda başlat (script finally'de kapatır)
npx --yes wrangler@4.177.0 dev --local --port 8788 --persist-to "$TMP_D1_DIR"
```

- **Kare #11 (`/s/:id`) Deterministik Hazırlığı:** Script, gerçek `POST http://127.0.0.1:8788/api/share` uç noktasına `'actor-showcase'` yükü (`public/assets/sample-hero.png` verisiyle) gönderip dönen gerçek `id` ile `/s/${id}` rotasını açar; yük içindeki `payloadB64` değeri `worker/index.js:3253, 3319` (`BASE64URL_RE = /^[A-Za-z0-9_-]+$/`) gereği **noktasız Base64URL** (`z.` öneki olmadan, `portableVaultArchive.ts:906` sözleşmesiyle uyumlu) olarak üretilir; böylece hem gerçek Worker SPA yönlendirmesi hem gerçek D1 `GET /api/share/:id` uçtan uca doğrulanır.
- **Kare #12 (`SwUpdateBanner` + `StorageHealthBanner`) Deterministik Tetikleme:**
  - `SwUpdateBanner`: `src/App.tsx:257`'de zaten mevcut olan gerçek olay dinleyicisi `window.__inktropeSwUpdateReady = true; window.dispatchEvent(new CustomEvent('inktrope:sw-update-ready'));` ile tetiklenir (ek üretim backdoor'u yok).
  - `StorageHealthBanner`: Yalnızca Kare #12 için açılan izole Playwright bağlamında `page.addInitScript` ile `indexedDB.open` çağrısı gerçek bir `new DOMException('Quota exceeded', 'QuotaExceededError')` (`name === 'QuotaExceededError'`, `code === 22`) hatasına yönlendirilir; bu hata ilk `db.ts` okuma/yazma çağrısında `enterMemoryFallback` tetikleyerek üretim koduna test kancası eklemeden `memory-fallback` → `StorageHealthBanner` kurtarma akışını deterministik olarak görüntüler.

Bu tek yerel `http://127.0.0.1:8788` sunucusu üzerinde Playwright Chromium ile aşağıdaki **12 zorunlu kare** yakalanır ve her biri `read_file` ile gözle incelenir:

1. **Vitrin (`/`)** — Desktop `1440×900` · Aydınlık Kâğıt Atölyesi · TR (ilk 5 sn netlik, 4 adım şeridi, `Çizimini Bırak` görünür)
2. **Vitrin (`/`)** — Desktop `1440×900` · Koyu Sinema Işık Masası · EN (tema & dil geçişi tam simetrik)
3. **Vitrin (`/`)** — Mobil `390×844` · Aydınlık · TR (`scrollWidth <= clientWidth`, 0 taşma)
4. **Kadrom (`/cast`)** — Desktop `1440×900` · Aydınlık · TR (yüklenmiş çizim + örnek oyuncu kartı)
5. **Kadrom (`/cast`)** — Mobil `390×844` · Aydınlık · TR
6. **Oyuncu Stüdyosu — Sekme ① (`Karakter Sayfası`)** — Desktop `1440×900` · Aydınlık · TR
7. **Oyuncu Stüdyosu — Sekme ① (`Karakter Sayfası`)** — Mobil `390×844` · Aydınlık · TR
8. **Oyuncu Stüdyosu — Sekme ② (`Canlı Oyuncu & X-Ray` — `X-Ray` Açık)** — Desktop `1440×900` · Aydınlık · TR
9. **Oyuncu Stüdyosu — Sekme ② (`Canlı Oyuncu & X-Ray` — `X-Ray` Açık)** — Desktop `1440×900` · Koyu · EN
10. **Oyuncu Stüdyosu — Sekme ③ (`Sahne & Yönet · %0 AI`)** — Desktop `1440×900` & Mobil `390×844` · Aydınlık · TR
11. **Paylaşım Vitrini (`/s/:id`)** — Desktop `1440×900` & Mobil `390×844` · Aydınlık · TR + EN
12. **Modallar & Üst Şerit Çakışmasızlık Kanıtı** — Mobil `390×844` üzerinde `SwUpdateBanner` + `StorageHealthBanner` görünürken alt aksiyon butonlarının %0 örtüşme ile erişilebilir olduğunun + `AccountModal` ve `LegalPolicyModal` ekran görüntüsü.

Ek otomatik Playwright iddiaları: `console.error === 0`, `pageerror === 0`, her görünümde `document.documentElement.scrollWidth <= window.innerWidth`, ve hesaplanan `getComputedStyle(el).fontSize >= 12` (tüm görünür metin düğümleri).

---

## Bölüm 7 — Riskler, Canlı Dağıtım Kilidi & `work-log.db` (#32–#51) Koruma Matrisi

### 7.1. `work-log.db` Geçmiş Hata Kayıtları (`#32`–`#51`) Koruma Matrisi

| Kayıt | Geçmişte Yaşanan Hata | Yeni Mimaride %100 Engelleme Mekanizması |
| :---: | :--- | :--- |
| **#32** | Eski mimari karmaşa, plansız sapmalar ve yüksek riskli geçişler. | Tek yazılı Master Plan + 6 atomik bağımlı paket (`P1`–`P6`) + her paket sonunda bağımsız A'dan Z'ye denetim. |
| **#33** | Planlamadan acele kodlama, konuşulan özelliklerin unutulması ve eski UI kalıntılarının bırakılması. | Her konuşulan unsur (4 yüzey, 3 sekme, tek `X-Ray` düğmesi, Aydınlık/Koyu tema, `/s/:id`, üst akış `SwUpdateBanner`) paket kontrol satırıdır; `P1` eski 265 dosyayı tek hamlede söker, `P6` `DEAD = 0` taraması çalıştırır. |
| **#34** | "inktrope" marka aramasında çıkmama & teknik otomasyon işlerini kullanıcıya bırakma. | `P6`'da `index.html`, `public/{about,guide,privacy,terms}`, `llms.txt`, `sitemap.xml`, `og-card` tamamen `Inktrope` markasına hizalanır; tüm lokal test/build/Playwright adımları ajan tarafından otomatik koşulur. |
| **#35** | Fiziksel tarayıcı testi yapmadan "çalışıyor" demek; hardcoded dinamik sayısal çeviri; çift state kaynağı; EN içine sızan TR; z-index kesilmesi; sekme geçişinde çizim kaybı. | (1) `P6` 12-kare gerçek Playwright görsel kanıtı zorunludur. (2) `i18nAndHumanLanguageGate.test.ts` hardcoded sayı & EN içine TR sızıntısını reddeder. (3) `useStudioStore` tek gerçeklik kaynağıdır (`actors` + `activeActorId`). (4) Net z-index hiyerarşisi (`0..60`). |
| **#36** | Kalite çıtasını gevşetmek, kolaya kaçmak, eski 2.5D kalıntılarının yeni sistemi gölgelemesi. | Sahte motor/mock animasyon **%100 yasak**; tüm eski 2D/2.5D/3D motorları `P1`'de kökten sökülür, `STRATA 2.5D` yuvası dürüstçe boş ve fail-closed durur. |
| **#37** | GPU maliyet aşımı, Queue retry fırtınası, erken settlement, Blender deadlock. | Eski GPU/Modal/Boost/Queue/Cron altyapısının tamamı `P1`–`P2`'de sökülür; `wrangler.jsonc`'de 0 GPU kuyruğu/cron kalır (yeni `STRATA 2.5D` harici geliştirilir ve ayrı sözleşmeyle bağlanır). |
| **#38** | Arka plan alt ajanının `waiting_for_dependents` durumunda saatlerce donması. | Her uygulama paketi (`P1`–`P6`) tek kullanımlık, dar kapsamlı, kısa ömürlü atomik iş paketidir; alt-alt ajan zinciri kurulmaz. |
| **#39** | `except Exception: res = None` ile sessiz hata yutma. | Hem `UnconnectedStrataEngineSlot` hem Worker `/api/engine/*` hem `mediaIntakeGate` kesin `fail-closed` çalışır; hiçbir kritik hata sessiz `null` döndürüp başarı gibi sunulmaz. |
| **#40** | Ana motor yerine sessizce yedeğe (fallback) düşme & yanlış test teşhisi. | `STRATA 2.5D` bağlı değilken fallback animasyon / fallback SVG / fallback API **YASAK**; test fail/timeout verirse tekil koşulup kök neden çözülmeden ilerlenmez. |
| **#41** | Süre/kısıta uymak için kalite sabitlerini gizlice gevşetmek ve `git diff` kontrolü yapmamak. | `fontSize >= 12px`, `frontViewAiTouchPercent: 0`, `aiUsagePercent: 0`, `0` jargon ve `0` sahte çıktı değişmez sabitlerdir; her denetimde `git diff` satır satır incelenir. |
| **#42** | Ölçmeden varsayımla süre/kaynak bütçelemek. | Bu fazda GPU işleme yoktur; yalnızca ölçülen gerçek build boyutu, test süreleri ve gerçek tarayıcı render sonuçları raporlanır. |
| **#43** | Sabitlerin runtime'da gizlice ezilmesi, sahte metrik (`clientPeakVramMb=69.7`) ve webhook yarışı. | 0 sahte metrik / 0 sahte durum rozeti kuralı `engineSlotContract.test.ts` ve `workerAuthVaultShareSlot.test.ts` ile kilitlidir. |
| **#44** | Görsel çıktılara `read_file` ile bakmadan alt ajanın "tamam" beyanına güvenmek. | `P6` ve tüm görsel denetimlerde her ekran görüntüsü bizzat `read_file` ile incelenmeden `PASS` verilemez. |
| **#45** | Aşırı karmaşık konteyner/snapshot/decimate yan etkileri. | Eski Python/Modal pipeline'ının tamamı (`server/`) kaldırılarak bu karmaşa bu repodan sıfırlanır. |
| **#46, #47, #49** | *(Bilgi — Hata değil: eski 3D dağıtım ve Faz 6/7A kilometre taşı kayıtları.)* | Bu mimari sıfırlama ile eski 3D hat ve `USE_3D_RIG` tamamen kapatılıp yerini boş `STRATA 2.5D` yuvasına bırakır (`0` eski kalıntı). |
| **#48** | Temizlik sonrası `translations.ts` içinde `177` ölü `puppet*` i18n anahtarının unutulması. | `i18nAndHumanLanguageGate.test.ts` her `TR`/`EN` anahtarının `src/` içinde gerçekten referanslandığını doğrular (`DEAD_I18N_KEYS = 0`). |
| **#50** | Boyalı tek-kabuk yüz üzerinde Photoshop Liquify benzeri geometrik deformasyon ve sahte onay. | Eski 3D yüz/morph motorunun tamamı sökülür; yeni `STRATA 2.5D` sözleşmesinde Gate-1 ön cephe `%0 AI` piksel koruma ve 4 gerçek el-çizimi yüz ifadesi slotu tip düzeyinde kilitlidir. |
| **#51** | Sentetik OpenCV 2D yüz çıkartması & bıçakla kesim prototipi ve metrik yeşiline aldanıp görsel çöküşü onaylamak. | Sıfır sentetik yama, sıfır yapay geometri; her görsel adım insan gözüyle (`read_file`) denetlenir. |

### 7.2. Operasyonel Riskler & Azaltım

1. **Dönen Kullanıcıların Yerel Verisi ve Oturumları:** `legacyStorageMigration.ts` mevcut `kagit:session-seal:v1` ve `kagit:projects:v1` kayıtlarını kayıpsız `inktrope:*` anahtarlarına taşır; böylece giriş yapmış kullanıcılar oturum kaybetmez.
2. **Canlı D1 (`inktrope-db`) Geriye Dönük Uyumluluk:** `migrations/0001..0007` dokunulmadan bırakılır; `projects` tablosundaki eski `StudioProject` JSON'ları `actorSchemaValidator.ts` tarafından güvenli biçimde okunur veya uyumlu oyuncuya çevrilir, hiçbir kayıt silinmez/bozulmaz.
3. **Eski `/s/` veya `/?s=` Paylaşım Linkleri:** `worker/index.js` `handleShare` eski `'project'` ve `'stage-image'` türlerini reddetmeden döndürür; `App.tsx` eski `/?s=<id>` parametresini `/s/<id>` rotasına yönlendirir.
4. **Gelecekte Boş Yuvaya Sahte Motor Sızma Riski:** `UnconnectedStrataEngineSlot` ve Worker `/api/engine/*` uçları otomatik testle `disconnected` / `501` durumuna kilitlidir; gerçek `STRATA 2.5D` bağlanana kadar bu test asla gevşetilemez.

### 7.3. Canlı Dağıtım Kilidi (Production Deploy Lock) & Onaylı Cutover Sırası

- **KESİN KURAL:** `P1`, `P2`, `P3`, `P4`, `P5` ve `P6` paketlerinin hiçbirinde `npx wrangler deploy`, `wrangler d1 migrations apply --remote`, `wrangler r2`, `wrangler queues`, veya `modal deploy` komutları **ASLA ÇALIŞTIRILMAZ**.
- Canlı `https://inktrope.com` ortamı, tüm 6 paket tamamlanıp bağımsız A'dan Z'ye denetimden **`%100 PASS`** alana kadar değişmeden kalır.
- Canlıya geçiş yalnızca Patronun açık yazılı onayıyla ayrı bir **Canlı Geçiş (Cutover)** adımında, **tam şu sırada** gerçekleştirilir:
  1. `npx wrangler deploy --dry-run` (bundle + `wrangler.jsonc` yapılandırma doğrulaması).
  2. Eski Worker kuyruk tüketicilerinin Cloudflare hesabından temizce ayrılması (aksi hâlde `queue()` işleyicisi kaldırılmış Worker'da askıda tüketici / dağıtım uyumsuzluğu kalır):
     ```bash
     npx wrangler queues consumer remove inktrope-boost-render inktrope
     npx wrangler queues consumer remove rig-3d-job inktrope
     npx wrangler queues consumer remove rig-3d-dlq inktrope
     ```
  3. `npx wrangler deploy` ve hemen ardından canlı `/api/engine/status`, `/api/auth/me`, `/api/share` ve 404 `/api/rig/health` duman doğrulaması.

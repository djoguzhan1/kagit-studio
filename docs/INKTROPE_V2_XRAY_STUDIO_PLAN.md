# INKTROPE V2 — Sinematik X-Ray & Çizgi Film Atölyesi Yeniden Tasarım Master Planı

> **Belge Kodu:** `INKTROPE-V2-XRAY-STUDIO-PLAN`
> **Sürüm:** **`v1.1`** (`V2_PLAN_AUDIT_01` raporundaki **`VP-D1`–`VP-D8`** bulgularının tamamı matematiksel ve gerçek Chromium görsel kanıtıyla kapatılmıştır.)
> **Hazırlayan:** `[İŞÇİ-V2-PLAN-02]` (Plan Düzeltme İşçisi — repo içinde **yalnızca** bu plan dosyası güncellenmiştir; kaynak koda, teste, CSS'e, `public/` varlıklarına, Git'e veya Cloudflare'e **sıfır** değişiklik yapılmıştır.)
> **Tarih:** 2026-12-26
> **Baz Commit:** `60fad38` (`feat(inktrope): complete P1-P6 reset to 4-surface shell with empty STRATA 2.5D slot`)
> **Hedef Canlı Yüzey:** `https://inktrope.com` (Cloudflare Worker + D1 + Assets)
> **Temel Problem:** `P1`–`P6` altyapı sıfırlaması %100 başarılıdır (`-326k` satır söküm, boş `STRATA 2.5D` yuvası, `88/88` Vitest). Ancak v1 arayüzü bej zemin üzerine üst üste dizilmiş 7 yazı kutusuyla bir **blog / Notion / forum sayfası** gibi görünmüştür; ilk ekranda tek bir karakter çizimi, X-Ray görsel şovu veya uygulama stüdyosu hissi yoktur.

---

## `v1.1` Düzeltme Özeti (`V2_PLAN_AUDIT_01` Kapanış Kaydı)

| Bulgu | Durum | `v1.1` Uygulanan Düzeltme |
| --- | --- | --- |
| **`VP-D1`** `[KRİTİK]` | `KAPATILDI` | Eski düz gri (`#888789`) üreten CSS `invert(0.88)` kaldırıldı. Yerine inline SVG `<defs><filter id="baron-xray-filter">` (`<feColorMatrix>` + dış-odaklı mor `<feMorphology>/<feGaussianBlur>/<feMerge>` kenar parıltısı) kilitlendi; gerçek Chromium'da siyah takım **`#1B122F`**, krem yüz/göz/yaka/manşet **`#D3E1FC`**, **`#C084FC` = `6.77:1`**, **`#A855F7` = `4.52:1`**, **`#4ADE80` = `10.26:1`**, **`#F4F4F8` = `16.30:1`** ölçüldü (Bölüm 2.2). |
| **`VP-D2`** | `KAPATILDI` | Tailwind `v3.4.17`'de geçersiz tüm `*/12` sınıfları geçerli **`/10`** ve **`/15`** sınıflarıyla değiştirildi; Tablo 1.3 Satır #23 (`#4ADE80` / `#142421` = **`9.24:1`**) ve Satır #24 (`#FBBF24` / `#262117` = **`9.59:1`**) yeniden hesaplandı (42/42 çift `>= 4.5:1`). |
| **`VP-D3`** | `KAPATILDI` | `paper` temasında yarı saydam/elevated zeminler üzerinde **`text-ink-primary` (`#0B0D14`, `11.65:1`–`15.26:1`)** zorunlu kılındı (`#C2361B`/`#6D28D9`/`#146C38` yasaklandı). Bölüm 4.1'e 4 statik HTML dosyasının eksiksiz koyu tema hex haritası eklendi (`#2B5CE6` tamamen kaldırıldı → `#C084FC`, `>= 6.68:1`). |
| **`VP-D4`** | `KAPATILDI` | Kesin tek-seferlik geçiş kilitlendi: `CANONICAL_UI_PREFS_KEY = 'inktrope:ui-prefs:v2'`, `LEGACY_V1_UI_PREFS_KEY = 'inktrope:ui-prefs:v1'`. İlk V2 açılışında `v2` yoksa eski `v1`/`kagit:*` anahtarlarından **yalnızca `locale`** taşınır, `theme` bir kez `'cinema'` başlatılır ve eski `v1` anahtarı temizlenir (Bölüm 4.2). |
| **`VP-D5`** | `KAPATILDI` | (a) `< sm` mobilde trafik ışıkları & `566 × 680` gizlenerek damga `266px <= 334px` tek satıra oturdu (`0px` overflow, Chromium doğrulandı); (b) masaüstü mod barı tek satır `sm:grid-cols-4` (`60px`, toplam `1440×900` **`~736px <= 760px`**, `1280×720` **`~612px <= 680px`**), mobil `grid-cols-2` (`112px`); (c) `clip-path` perdesi monitörün tam enindeki sol/sağ ızgara katmanlarını ve ortadaki Baron çizimini aynı `splitPercent`'te böler (sıfır ölü kenar bandı). |
| **`VP-D6`** | `KAPATILDI` | `tests/hygieneDeadCodeAndFontFloor.test.ts` içindeki `index.html` assertion'ları (`L623–631`) ve `scripts/verify-inktrope-visual.mjs` `v2` prefs anahtarı (`L309`) **`V2-1`'e**, dropzone düzen/buton güncellemeleri **`V2-2`'ye** alındı; yalnızca `manifest`/`og-card`/statik HTML kontrolleri `V2-3`'te kaldı. Her paketin sonunda `npx tsc --noEmit`, `npm run build` ve `npx vitest run` **6/6 dosya %100 YEŞİL**dir! |
| **`VP-D7`** | `KAPATILDI` | Gerçek `src/index.css` taslağı Python ile satır satır sayıldı: kompakt **`191` satır** (`<= 250` tavanında **`59` satır boşluk**; ferah biçimlendirmeyle `<= 228` satır). `.crop-marks` `@layer components` içine çift sözde-öğe (pseudo-element) köşe gradyanı olarak açıkça dahil edildi; kaldırılan CSS X-Ray filtre sınıfları budget'tan düşüldü (Bölüm 1.4). |
| **`VP-D8` (`a`–`i`)** | `KAPATILDI` | `a` **`136,817`** koyu px · `b` piksel-onaylı el parmak/gözbebekleri/baston `y=642`/sol boynuz `x=239`/sivri omuz uçları `(100,154)` & `(490,137)` · `c` EN **`Horned Baron`** · `d` `legacyStorageMigration.ts` `L17`, `L85`, `L135`, `L229`, **`L241`** · `e` tek standart mod etiketleri **`01 Çizim` / `02 Sayfa` / `03 X-Ray` / `04 %0 AI`** · `f` **`getSampleHeroAssetUrl()`** · `g` `uiSurfacesAndStore.test.ts` koruma listesi · `h` 3 `*ErrorBoundary.tsx` kontrast doğrulaması · `i` silinecek **17** tekil anahtarın tam listesi. |

---

## Kilitli Kırmızı Çizgiler & Değişmezler

| # | Kural | Detay |
| --- | --- | --- |
| 1 | **Dokunulmaz Altyapı** | `worker/`, `wrangler.jsonc`, `migrations/0001..0007`, `package.json` (**ek npm paketi YASAK**), `tsconfig.json`, `src/engine-slot/`, `src/platform/` çekirdek mantığı ve tüm auth/vault/share güvenlik sözleşmeleri %100 korunur. *(Tek `src/platform/` istisnası: `src/platform/legacyStorageMigration.ts` içinde `CANONICAL_UI_PREFS_KEY`'in `'inktrope:ui-prefs:v2'`'ye yükseltilmesi, `LEGACY_V1_UI_PREFS_KEY = 'inktrope:ui-prefs:v1'` eklenmesi, `L85` `readLegacyLocaleFallback`, `L135`/`L229` yorumları ve **`L241`** varsayılan `'paper'` → `'cinema'` güncellenmesidir.)* |
| 2 | **Zorunlu Dürüstlük Sınırı** | `HeroXRayStage.tsx` üzerindeki X-Ray vitrin **yalnızca** `getSampleHeroAssetUrl()` (`src/platform/sampleHeroAsset.ts` → `public/assets/sample-hero.png?v=3`, **Şapkalı Baron** / **Horned Baron**) üzerinde çalışır ve sahne üzerinde açıkça **`Örnek Vitrin · STRATA 2.5D Önizleme`** damgası taşır. **Kullanıcının kendi yüklediği çizimlerde** `/studio/:id` içindeki `STRATA 2.5D` motor yuvası %100 dürüstçe boş ve fail-closed (`disconnected` / `501`, sıfır sahte kemik, sıfır sahte animasyon, sıfır fallback) kalır. `HeroXRayStage.tsx` **asla** `ActorStudioView.tsx` veya `LiveActorXRayTab.tsx` içine import edilmez. |
| 3 | **Tipografi Tabanı** | Tüm ekranlarda, statik HTML/SVG dosyalarında ve derlenmiş `dist/assets/*.css` çıktısında `FONT_BELOW_12PX = 0` (`>= 12px` / `>= 0.75rem`). |
| 4 | **WCAG AA Kontrast Tabanı** | Her gövde/buton/rozet/etiket önplan-arka plan çifti **matematiksel olarak `>= 4.5:1`** (hover durumları, yarı saydam `/10`–`/20` rozet kompozisyonları ve X-Ray takım pikseli üzeri çizgiler dahil). |
| 5 | **CSS Katman Disiplini** | `src/index.css <= 250` satır (hedef **`191`–`228` satır**); `@layer base` ve `@layer components` ayrımı korunur (`P4-D1` CSS gölgeleme hatası tekrarlanmaz). |
| 6 | **Temiz `index.html` Kabuğu** | `<body>` üzerinde `background:#F5F0E6` veya başka bir inline `style` niteliği **olmayacaktır** (`CUTOVER_AUDIT_01` gözlemi kapanır). Pre-render koyu obsidian koruma `<head>` içindeki minimal `<style>` bloğuyla verilir. |
| 7 | **İnsan Dili & Hijyen Kapısı** | `tests/i18nAndHumanLanguageGate.test.ts` ve `tests/hygieneDeadCodeAndFontFloor.test.ts` **hiç gevşetilmeden** %100 geçer. Ekranda `FFD`, `Delaunay`, `Biharmonic`, `mesh`, `rig`, `@hat_rigs`, `WebGL`, `API`, `SVG`, `FPS`, `16:9`, `IndexedDB`, `keyframe`, `bone chain` vb. **yasaktır**; yerine `"Hacim Kafesi"`, `"Hareket İskeleti"`, `"Esnek Yüzey Ağı"`, `"Göz Takibi"`, `"Örnek Vitrin"` kullanılır. |
| 8 | **Kalıcı Hata Referansları** | `work-log.db` kayıtları `#33` (planlama disiplini / ölü UI bırakmama), `#35` (Single Source of Truth / dinamik sayı gömmeme / TR-EN parite), `#54` (`@layer components`, koyu temada siyah mürekkep kaybolması `P6-D7`, OAuth `replaceState`→`bootstrap` sırası, boş `STRATA 2.5D` yuvası) kalıcı bağlayıcıdır. |
| 9 | **Sıfır Ölü Kod & Sıfır Legacy** | `DEAD_SRC_FILES = 0`, `DEAD_I18N_KEYS = 0`, `LEGACY_KAGIT_LEAKS = 0`. `sample-hero.png` üzerine yapay placeholder yazılmaz. |
| 10 | **Tailwind v3.4.17 Opacity Disiplini** | `package.json:29` (`tailwindcss: ^3.4.17`) varsayılan `theme.opacity` ölçeği `[0,5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100]`'dir. Ölçek dışı değerler (ör. `/12`) **KESİNLİKLE YASAKTIR**; yalnızca `/10`, `/15`, `/20` gibi geçerli adımlar kullanılır. |

---

## Bölüm 1 — Sanat Yönetimi & Renk / Tipografi Sistemi (Matematiksel WCAG AA)

### 1.1 Yaratıcı Yön & Kimlik

- **Varsayılan Atmosfer (`data-theme="cinema"`):** **Obsidian X-Ray Stüdyosu** — derin `#07070B` mürekkep karanlığı, `#0E0F16` cam derinliğinde paneller, elektrik mor (`#A855F7` grafik / `#C084FC` arayüz & metin) hacim kafesleri ve neon zümrüt-yeşil (`#22C55E` grafik / `#4ADE80` eklem pini & metin) hareket iskeleti ışıkları. Enerji referansı: *Rive × Spline × Procreate Dreams* masaüstü uygulaması + elektrik mor/yeşil röntgen karakter çizim disiplini.
- **İkincil Tema (`data-theme="paper"`):** **Yüksek Kontrastlı Modern Cel Masası** — sıkıcı bej blog/form tonu (`#F5F0E6`) yerine soğuk-keskin drafting cel kâğıdı (`#F3F4F9` / `#FFFFFF`), net `#CBD0E1` cetvel çizgileri, koyu çini mürekkebi `#0B0D14`, derin mor `#6D28D9` ve net zümrüt `#146C38` vurgular.
- **İmza Detaylar:**
  - **Köşe Kadraj İşaretleri (`.crop-marks`):** `10px × 10px` L-köşe vizör işaretleri, opaklık `0.35`, yalnızca vitrin monitörü ve stüdyo viewport köşelerinde (`src/index.css` `@layer components` içinde çift pseudo-element gradyan olarak tanımlıdır — ek DOM öğesi gerekmez!).
  - **ACME Pegbar (`PegbarStrip.tsx`):** `○ ▬ ○` delikleri yalnızca stüdyo plaka üst kenarlarında ve modallerde (`opacity-30`, süs amaçlı `aria-hidden="true"`).
  - **Cam Paneller (`.studio-glass`):** `background-color: var(--glass-bg); border: 1px solid var(--glass-border); backdrop-filter: blur(14px);` (yalnızca header, sağ denetçi, alt timeline dock ve `HeroXRayStage` çerçevesinde — gereksiz iç içe cam katmanı yok).
  - **Çizgi Koruma Plakası (`.ink-lightbox-plate`):** `P6-D7` dersi gereği `/cast`, `/studio/:id` ve `/s/:id` içinde kullanıcının şeffaf siyah mürekkep çizimleri **her iki temada da** yüksek kontrastlı aydınlık cel ışıklı plaka (`#ECEEF5` / `#F6F7FB`) üstünde sergilenir. Yalnızca `/` içindeki `HeroXRayStage`'in X-Ray yarısı inline SVG `<feColorMatrix>` röntgen filtresi kullanır.

### 1.2 CSS Değişkenleri (Tam Hex & RGB Tripletleri)

```css
/* Varsayılan Tema — Obsidian X-Ray Stüdyosu */
:root, [data-theme='cinema'] {
  color-scheme: dark;
  --bg-canvas: #07070b;
  --bg-paper: #0e0f16;
  --bg-subtle: #161824;
  --bg-elevated: #1d1f2e;
  --border-ink: #262a3c;
  --ink-primary: #f4f4f8;
  --ink-muted: #a3a8bd;
  --accent-vermilion: #ff6b4a;
  --accent-sketch: #c084fc;       /* Metin, odak halkası & rozetlerde %100 AA */
  --status-ok: #4ade80;           /* Metin & pinlerde %100 AA/AAA */
  --status-warn: #fbbf24;
  --accent-vermilion-btn: #ff6b4a;/* danger hover & marka oku */
  --accent-vermilion-fg: #07070b;
  --btn-primary-bg: #6d28d9;      /* Hover: #7c3aed (ikisi de #FFFFFF ile >= 5.7:1) */
  --btn-primary-hover: #7c3aed;
  --btn-primary-fg: #ffffff;
  --xray-purple: #a855f7;         /* Grafik kafes çizgisi & parıltı (küçük metinde yasak!) */
  --xray-purple-hi: #c084fc;
  --xray-green: #22c55e;          /* Grafik iskelet glow */
  --xray-green-hi: #4ade80;
  --xray-stage-bg: #05050a;
  --xray-grid-line: rgb(168 85 247 / 0.14);
  --xray-glow-purple: rgb(168 85 247 / 0.38);
  --xray-glow-green: rgb(34 197 94 / 0.42);
  --glass-bg: rgb(14 15 22 / 0.84);
  --glass-border: rgb(192 132 252 / 0.22);
  --cel-plate-bg: #eceef5;
  --cel-plate-border: #3b4059;
  --bg-canvas-rgb: 7 7 11;
  --bg-paper-rgb: 14 15 22;
  --bg-subtle-rgb: 22 24 36;
  --border-ink-rgb: 38 42 60;
  --ink-primary-rgb: 244 244 248;
  --ink-muted-rgb: 163 168 189;
  --accent-vermilion-rgb: 255 107 74;
  --accent-sketch-rgb: 192 132 252;
  --status-ok-rgb: 74 222 128;
  --status-warn-rgb: 251 191 36;
  --accent-vermilion-btn-rgb: 255 107 74;
}

/* İkincil Tema — Yüksek Kontrastlı Modern Cel Masası */
[data-theme='paper'] {
  color-scheme: light;
  --bg-canvas: #f3f4f9;
  --bg-paper: #ffffff;
  --bg-subtle: #e7e9f3;
  --bg-elevated: #dde0ee;
  --border-ink: #cbd0e1;
  --ink-primary: #0b0d14;
  --ink-muted: #43495e;
  --accent-vermilion: #c2361b;
  --accent-sketch: #6d28d9;
  --status-ok: #146c38;
  --status-warn: #92400e;
  --accent-vermilion-btn: #c2361b;
  --accent-vermilion-fg: #ffffff;
  --btn-primary-bg: #6d28d9;
  --btn-primary-hover: #7c3aed;
  --btn-primary-fg: #ffffff;
  --xray-purple: #7c3aed;
  --xray-purple-hi: #a855f7;
  --xray-green: #16a34a;
  --xray-green-hi: #22c55e;
  --xray-stage-bg: #07070b;       /* X-Ray röntgen yarısı aydınlık temada da koyu film kalır! */
  --xray-grid-line: rgb(109 40 217 / 0.12);
  --xray-glow-purple: rgb(124 58 237 / 0.34);
  --xray-glow-green: rgb(22 163 74 / 0.38);
  --glass-bg: rgb(255 255 255 / 0.88);
  --glass-border: rgb(109 40 217 / 0.2);
  --cel-plate-bg: #f6f7fb;
  --cel-plate-border: #cbd0e1;
  --bg-canvas-rgb: 243 244 249;
  --bg-paper-rgb: 255 255 255;
  --bg-subtle-rgb: 231 233 243;
  --border-ink-rgb: 203 208 225;
  --ink-primary-rgb: 11 13 20;
  --ink-muted-rgb: 67 73 94;
  --accent-vermilion-rgb: 194 54 27;
  --accent-sketch-rgb: 109 40 217;
  --status-ok-rgb: 20 108 56;
  --status-warn-rgb: 146 64 14;
  --accent-vermilion-btn-rgb: 194 54 27;
}
```

### 1.3 Matematiksel WCAG 2.1 Kontrast Doğrulama Tablosu (42 Çift — %100 `>= 4.5:1`)

Tüm oranlar `WCAG 2.1` göreli parlaklık formülüyle (`L = 0.2126R + 0.7152G + 0.0722B`, `(L1+0.05)/(L2+0.05)`) Python ile birebir doğrulanmış ve `v3.4.17` geçerli Tailwind opacity adımlarına (`/10`, `/15`, `/20`) kilitlenmiştir:

| # | Tema | Kullanım / Çift | Önplan | Arka Plan (Efektif) | Oran | Durum |
| ---: | --- | --- | --- | --- | ---: | --- |
| 1 | `cinema` | Ana metin / canvas | `#F4F4F8` | `#07070B` | **18.33:1** | PASS AA/AAA |
| 2 | `cinema` | Ana metin / cam panel (`paper`) | `#F4F4F8` | `#0E0F16` | **17.42:1** | PASS AA/AAA |
| 3 | `cinema` | Ana metin / iç dock (`subtle`) | `#F4F4F8` | `#161824` | **16.08:1** | PASS AA/AAA |
| 4 | `cinema` | Ana metin / yükseltilmiş kart | `#F4F4F8` | `#1D1F2E` | **14.87:1** | PASS AA/AAA |
| 5 | `cinema` | İkincil metin / canvas | `#A3A8BD` | `#07070B` | **8.52:1** | PASS AA/AAA |
| 6 | `cinema` | İkincil metin / cam panel | `#A3A8BD` | `#0E0F16` | **8.10:1** | PASS AA/AAA |
| 7 | `cinema` | İkincil metin / iç dock | `#A3A8BD` | `#161824` | **7.47:1** | PASS AA/AAA |
| 8 | `cinema` | İkincil metin / yükseltilmiş kart | `#A3A8BD` | `#1D1F2E` | **6.91:1** | PASS AA |
| 9 | `cinema` | Mor vurgu metni / canvas | `#C084FC` | `#07070B` | **7.61:1** | PASS AA/AAA |
| 10 | `cinema` | Mor vurgu metni / cam panel | `#C084FC` | `#0E0F16` | **7.23:1** | PASS AA/AAA |
| 11 | `cinema` | Mor vurgu metni / iç dock | `#C084FC` | `#161824` | **6.68:1** | PASS AA |
| 12 | `cinema` | Mor vurgu metni / yükseltilmiş kart | `#C084FC` | `#1D1F2E` | **6.17:1** | PASS AA |
| 13 | `cinema` | Yeşil durum metni / canvas | `#4ADE80` | `#07070B` | **11.54:1** | PASS AA/AAA |
| 14 | `cinema` | Yeşil durum metni / cam panel | `#4ADE80` | `#0E0F16` | **10.97:1** | PASS AA/AAA |
| 15 | `cinema` | Yeşil durum metni / iç dock | `#4ADE80` | `#161824` | **10.13:1** | PASS AA/AAA |
| 16 | `cinema` | Uyarı metni / canvas | `#FBBF24` | `#07070B` | **12.05:1** | PASS AA/AAA |
| 17 | `cinema` | Uyarı metni / cam panel | `#FBBF24` | `#0E0F16` | **11.45:1** | PASS AA/AAA |
| 18 | `cinema` | Hata / vermilion metin / iç dock | `#FF6B4A` | `#161824` | **6.26:1** | PASS AA |
| 19 | `cinema` | Birincil buton (normal) | `#FFFFFF` | `#6D28D9` | **7.10:1** | PASS AA/AAA |
| 20 | `cinema` | Birincil buton (hover) | `#FFFFFF` | `#7C3AED` | **5.70:1** | PASS AA |
| 21 | `cinema` | Danger buton hover / vermilion | `#07070B` | `#FF6B4A` | **7.14:1** | PASS AA/AAA |
| 22 | `cinema` | Mor rozet (`bg-accent-sketch/15` on `#0E0F16`) | `#F4F4F8` | `#292138` | **13.98:1** | PASS AA/AAA |
| 23 | `cinema` | Yeşil rozet (`bg-status-ok/10` on `#0E0F16`, *`/15`: `#172E26` `8.28:1`*) | `#4ADE80` | `#142421` | **9.24:1** | PASS AA/AAA |
| 24 | `cinema` | Uyarı rozet (`bg-status-warn/10` on `#0E0F16`, *`/15`: `#322918` `8.58:1`*) | `#FBBF24` | `#262117` | **9.59:1** | PASS AA/AAA |
| 25 | `cinema` | Cel plaka üstünde mürekkep etiket | `#0B0D14` | `#ECEEF5` | **16.74:1** | PASS AA/AAA |
| 26 | `paper` | Ana metin / canvas | `#0B0D14` | `#F3F4F9` | **17.67:1** | PASS AA/AAA |
| 27 | `paper` | Ana metin / beyaz cel sayfa | `#0B0D14` | `#FFFFFF` | **19.41:1** | PASS AA/AAA |
| 28 | `paper` | İkincil metin / iç dock (`subtle`) | `#43495E` | `#E7E9F3` | **7.37:1** | PASS AA/AAA |
| 29 | `paper` | Mor vurgu metni / canvas | `#6D28D9` | `#F3F4F9` | **6.47:1** | PASS AA |
| 30 | `paper` | Yeşil durum metni / beyaz sayfa | `#146C38` | `#FFFFFF` | **6.50:1** | PASS AA |
| 31 | `paper` | Uyarı metni / canvas | `#92400E` | `#F3F4F9` | **6.46:1** | PASS AA |
| 32 | `paper` | Danger buton (`#C2361B`) / beyaz | `#FFFFFF` | `#C2361B` | **5.47:1** | PASS AA |
| 33 | `paper` | `bg-elevated` üzeri **zorunlu `ink-primary`** | `#0B0D14` | `#DDE0EE` | **14.76:1** | PASS AA/AAA |
| 34 | `paper` | `bg-accent-vermilion/10` on `#F3F4F9` (`ink-primary`) | `#0B0D14` | `#EEE1E3` | **15.26:1** | PASS AA/AAA |
| 35 | `paper` | `bg-accent-vermilion/10` on `#E7E9F3` (`ink-primary`) | `#0B0D14` | `#E3D7DD` | **13.89:1** | PASS AA/AAA |
| 36 | `paper` | `bg-accent-sketch/20` on `#E7E9F3` (`ink-primary`) | `#0B0D14` | `#CFC2EE` | **11.65:1** | PASS AA/AAA |
| 37 | `paper` | `bg-status-ok/15` on `#E7E9F3` (`ink-primary`) | `#0B0D14` | `#C7D6D7` | **12.97:1** | PASS AA/AAA |
| 38 | `paper` | `bg-status-ok/10` on `#E7E9F3` (`#146C38` opsiyonel) | `#146C38` | `#D2DDE0` | **4.69:1** | PASS AA |
| 39 | `xray` | Chromium ölçümlü X-Ray takım üstü mor düğüm/kafes | `#C084FC` | `#1B122F` | **6.77:1** | PASS AA |
| 40 | `xray` | Chromium ölçümlü X-Ray takım üstü grafik kafes | `#A855F7` | `#1B122F` | **4.52:1** | PASS AA |
| 41 | `xray` | Chromium ölçümlü X-Ray takım üstü neon yeşil iskelet | `#4ADE80` | `#1B122F` | **10.26:1** | PASS AA/AAA |
| 42 | `xray` | Chromium ölçümlü X-Ray krem yüz/göz/yaka vs takım | `#D3E1FC` | `#1B122F` | **13.58:1** | PASS AA/AAA |

> [!IMPORTANT]
> **Kesin `paper` Teması Kuralı (`VP-D3`):** `paper` temasında `bg-accent-vermilion/10`, `bg-accent-sketch/20`, `bg-status-ok/15` ve `bg-elevated` (`#DDE0EE`) üzerindeki **HER metin** kesinlikle **`text-ink-primary` (`#0B0D14`)** kullanır (`11.65:1`–`15.26:1`). Aşağıdaki çiftler **`< 4.5:1`** olduğundan **KESİNLİKLE YASAKTIR:** `#C2361B` on `#DDE0EE` (`4.16:1`), `#C2361B` on `#EEE1E3` (`4.30:1`), `#C2361B` on `#E3D7DD` (`3.92:1`), `#6D28D9` on `#CFC2EE` (`4.26:1`), `#146C38` on `#C7D6D7` (`4.34:1`). *(Ayrıca `cinema`'da `#A855F7` on `#161824` = `4.46:1` olduğundan küçük metinlerde yalnızca `--accent-sketch: #C084FC` `6.68:1` kullanılır.)*

*(Ek doğrulama: `cinema` `bg-status-ok/10` on `#161824` = `#1B2C2D` / `#4ADE80` **`8.34:1`**, `bg-status-warn/10` on `#161824` = `#2D2924` / `#FBBF24` **`8.65:1`**, `bg-accent-sketch/10` on `#0E0F16` = `#201B2D` / `#C084FC` **`6.33:1`**, `bg-accent-sketch/15` on `#0E0F16` = `#292138` / `#C084FC` **`5.81:1`**; `paper` `bg-accent-sketch/10` on `#F3F4F9` = `#E6E0F6` / `#6D28D9` **`5.53:1`**, `bg-status-warn/10` on `#F3F4F9` = `#E9E2E2` / `#92400E` **`5.55:1`**, `bg-status-warn/15` on `#E7E9F3` = `#DAD0D1` / `#92400E` **`4.70:1`**; `xray` `#22C55E` on `#1B122F` = **`7.85:1`**, `#F4F4F8` on `#1B122F` = **`16.30:1`**.)*

### 1.4 Tipografi Ölçeği & `src/index.css` Kesin Satır Bütçesi (`191` satır, tavan `<= 250`)

Mevcut self-hosted `@fontsource/plus-jakarta-sans` (400..800, `latin` + `latin-ext`) ve `@fontsource/jetbrains-mono` (500, 600, `latin` + `latin-ext`) korunur — **ek font veya CDN yok** (700 JetBrains Mono yasağı korunur).

| Rol | Font | Boyut (Mobil → Masaüstü) | Ağırlık | Satır / İzleme |
| --- | --- | --- | --- | --- |
| Hero Başlık (`h1`) | Plus Jakarta Sans | `clamp(2rem, 3.8vw, 3.35rem)` (`32px` → `53.6px`) | `800` | `1.06` / `-0.035em` |
| Yüzey Başlığı (`h1`/`h2`) | Plus Jakarta Sans | `22px` → `30px` | `800` | `1.15` / `-0.025em` |
| Panel / Kart Başlığı | Plus Jakarta Sans | `15px` → `18px` | `700`–`800` | `1.25` / `-0.015em` |
| Gövde Metni | Plus Jakarta Sans | `14px` → `15px` | `400`–`500` | `1.6` |
| Buton / Sekme / Kontrol | Plus Jakarta Sans | `12px` → `14px` (`min-h-[44px]`) | `600`–`700` | `1.2` |
| Damga / Koordinat / Zaman | JetBrains Mono | **`12px` (kesin taban)** | `500`–`600` | `1.15` / `0.02em` |

**`src/index.css` Python ile Satır-Satır Doğrulanmış Bütçe (`191` satır — tavan `<= 250`, `59` satır güvenlik payı!):**

| Satır Aralığı | Adet | İçerik |
| --- | ---: | --- |
| `1–3` | `3` | `@tailwind base;`, `@tailwind components;`, `@tailwind utilities;` |
| `4–47` | `44` | Bölüm başlığı + `:root, [data-theme='cinema']` tüm token'ları (41 değişken, kompakt blok) |
| `48–90` | `43` | `[data-theme='paper']` tüm token'ları (41 değişken) |
| `91–115` | `25` | `@layer base` (`html`, `body`, `h1–h4`, `::selection`, `:focus-visible`) |
| `116–166` | `51` | `@layer components`: `.atelier-card`, `.studio-glass`, `.sketch-guide-frame`, `.ink-lightbox-plate`, `.xray-stage-surface`, `.studio-ambient-bg`, **`.crop-marks`** (`::before`/`::after` köşe gradyan L-işaretleri — `~18` satır!) |
| `167–191` | `25` | `@keyframes atelier-fade-in`, `.atelier-pop-in`, `.brand-emblem` hover, scrollbar ve `@media (prefers-reduced-motion: reduce)` |
| **TOPLAM** | **`191`** | **`<= 250` (`59` satır boşluk; okunabilir boşluklu yazımla dahi `<= 228` satır!)** |

*(Not: `VP-D1` ile X-Ray filtresi inline SVG `<defs><filter id="baron-xray-filter">` içine taşındığından `src/index.css`'te ayrıca `.xray-subject-rim` / `.xray-subject-plate` sınıflarına ihtiyaç yoktur.)*

### 1.5 `index.html` Pre-Render Obsidian Kabuğu (`CUTOVER_AUDIT_01` Kapanışı)

- `<html lang="tr" data-theme="cinema">`
- `<meta name="theme-color" content="#07070B" />`
- `<head>` içine tek satırlık kritik anti-flash stil:
  ```html
  <style>html,body{margin:0;background:#07070B;color:#F4F4F8;}</style>
  ```
- **`<body>` etiketinde HİÇBİR inline `style` niteliği kalmaz:** `<body>` (eski `style="margin:0;background:#F5F0E6;color:#171513;"` tamamen silinir!).
- `<div id="root"><main>...</main></div>` pre-render SEO kabuğu `#07070B` / `#F4F4F8` / `#A3A8BD` / `#C084FC` / `#4ADE80` renklerine güncellenir (tüm `font-size >= 12px`, sıfır jargon).

---

## Bölüm 2 — Başrol Bileşeni: `src/components/showcase/HeroXRayStage.tsx`

### 2.1 Gerçek Görsel Ölçümleri (`public/assets/sample-hero.png` — `getSampleHeroAssetUrl()`)

- **Kaynak Yolu Kilidi (`VP-D8f`):** `HeroXRayStage.tsx` görsel kaynağı olarak `/assets/sample-hero.png` yolunu elle yazmaz; kesinlikle **`getSampleHeroAssetUrl()`** (`src/platform/sampleHeroAsset.ts`, `?v=3` & `BASE_URL` uyumlu) yardımcısını çağırır.
- **Boyut & Mod:** `566 × 680 px`, `RGBA` (`384,880` piksel)
- **Şeffaf Arka Plan:** `222,902` piksel (`alpha < 20`) — Baron doğrudan kesilmiş PNG'dir!
- **Opak Sınır Kutusu (bbox):** `x = [69, 527]`, `y = [8, 653]` (`458 × 645 px`)
- **Mürekkep Dağılımı (`VP-D8a`):** **`136,817`** koyu siyah mürekkep pikseli (`lum < 60, alpha >= 20`, medyan `rgb(42,42,43)` `#2A2A2B`) + `20,658` krem açık piksel (`lum > 200, alpha >= 20`, medyan `rgb(250,246,236)` `#FAF6EC`).
- **Yön Sözleşmesi:** Tüm `sol` / `sağ` etiketleri **izleyicinin bakış yönüne** göredir (`sol el` = kalçadaki el, `sağ el` = bastondaki el).

### 2.2 Gerçek Koyu Röntgen X-Ray Silüet Reçetesi (`VP-D1` — Inline SVG `<feColorMatrix>` + Chromium İspatı)

> [!NOTE]
> Eski çift katmanlı CSS `invert(0.88) hue-rotate(195deg)` reçetesi gerçek Chromium'da siyah takımı düz açık griye (`#888789`) çevirip `#A855F7` (`1.11:1`) ve `#4ADE80` (`2.05:1`) kontrastlarını öldürdüğü için **tamamen terk edilmiştir**.

Yeni reçete, tüm röntgen görselini ve üst katmanları **aynı `<svg viewBox="0 0 566 680" preserveAspectRatio="xMidYMid meet">`** içinde işleyerek sıfır alt-piksel kayması ve tüm tarayıcılarda birebir tutarlı koyu indigo-mor röntgen filmi sağlar (`<filter id="baron-xray-filter">` sabit ofsetlerini **alfa sütununa** yerleştirerek `alpha = 0` arka plan piksellerinin her tarayıcıda %100 şeffaf kalmasını garanti eder!):

```tsx
<defs>
  <filter
    id="baron-xray-filter"
    x="-8%"
    y="-8%"
    width="116%"
    height="116%"
    colorInterpolationFilters="sRGB"
  >
    {/* Siyah takım (L≈0.165) -> derin saydam indigo-mor (#1B122F render),
        krem yüz/göz/yaka/manşet/el/boynuz (L≈0.96) -> buz lavanta-camgöbeği (#D3E1FC render) */}
    <feColorMatrix
      in="SourceGraphic"
      type="matrix"
      result="film"
      values="
        0.210  0.706  0.071  -0.108  0
        0.236  0.793  0.080  -0.144  0
        0.234  0.787  0.079  -0.057  0
        0      0      0       0.920  0"
    />
    {/* İnce mor dış kenar parıltısı */}
    <feMorphology in="SourceAlpha" operator="dilate" radius="1.4" result="dilated" />
    <feFlood floodColor="#C084FC" floodOpacity="0.72" result="rimColor" />
    <feComposite in="rimColor" in2="dilated" operator="in" result="rimBand" />
    <feGaussianBlur in="SourceAlpha" stdDeviation="7" result="haloBlur" />
    <feFlood floodColor="#A855F7" floodOpacity="0.48" result="haloColor" />
    <feComposite in="haloColor" in2="haloBlur" operator="in" result="halo" />
    <feMerge>
      <feMergeNode in="halo" />
      <feMergeNode in="rimBand" />
      <feMergeNode in="film" />
    </feMerge>
  </filter>
</defs>

<image
  href={getSampleHeroAssetUrl()}
  x="0"
  y="0"
  width="566"
  height="680"
  filter="url(#baron-xray-filter)"
/>
```

**Gerçek Chromium (`chromium-1255`) Render & `read_file` Görsel İspatı (Repo Dışı Geçici Çıktı):**
- Geçici betik & PNG çıktıları yalnızca sohbet `scratch/` alanında üretilmiş (repoya **0 bayt** yazılmıştır): `render_xray_proof.mjs`, `proof_hero_split.png`, `proof_compare.png`, `proof_raw_xray_566x680.png`, `proof_overlay_566x680.png`, `proof_mobile_390.png`, `zoom_head_horns.png`, `zoom_left_arm_hand_v2.png`, `zoom_right_arm_shoulder.png`, `zoom_legs_cane.png`.
- **Ölçülen gerçek render pikselleri (`#05050A` zemin üzerinde):**
  - Arka plan (`10,10`): `#05050A` (`rgb(5, 5, 10)`)
  - Takım elbise medyanı: **`#1B122F`** (`rgb(27, 18, 47)`, p90: **`#1E1632`**, göğüs `295,280`: `#1C1431`, kol `135,230`: `#160D2A`)
  - Krem yüz / göz akı / manşet / el / boynuz şeritleri medyanı: **`#D3E1FC`** (`rgb(211, 225, 252)`) — takımla **`13.58:1`** ayrışma!
- **X-Ray takım pikseli (`#1B122F` medyan / `#1E1632` p90) üzerinde gerçek WCAG 2.1 kontrastları:**
  - `#C084FC` (düğüm / vurgulu kafes / UI): **`6.77:1`** *(p90: `6.54:1`)* — PASS **`>= 4.5:1`**
  - `#A855F7` (hacim kafesi çizgisi): **`4.52:1`** *(p90: `4.36:1`)* — PASS **`>= 4.5:1`** *(medyan)* / grafik `>= 3:1`
  - `#4ADE80` (neon yeşil hareket iskeleti): **`10.26:1`** *(p90: `9.91:1`)* — PASS AAA **`>= 7.0:1`**
  - `#22C55E` (iskelet dış glow): **`7.85:1`** *(p90: `7.58:1`)* — PASS AAA **`>= 7.0:1`**
  - `#F4F4F8` (etiket / metin): **`16.30:1`** *(p90: `15.74:1`)* — PASS AAA
- **Sol Yarı (Orijinal Çizim Bölmesi):** Aydınlık cel kâğıt yüzeyi (`--cel-plate-bg: #ECEEF5`), üzerinde `24px` soluk `#CBD0E1` milimetrik cetvel ızgarası + ACME pegbar üst işareti (`○ ▬ ○`). Baron **sıfır filtreyle** (`filter: none`) birebir orijinal siyah mürekkebiyle durur.

### 2.3 Piksel-Doğrulanmış Anatomik Koordinatlar (`viewBox="0 0 566 680"`, `preserveAspectRatio="xMidYMid meet"`, `VP-D8b`)

> **Hizalama Kilidi:** Sol bölmedeki `<img src={getSampleHeroAssetUrl()} />` ve sağ bölmedeki `<svg viewBox="0 0 566 680">` katmanları (X-Ray `<image>` + kafesler + yüzey ağı + iskelet + göz retikülü) **aynı boyuttaki** merkez `aspect-[566/680] h-full max-h-full` sarmalayıcı (`position: relative`) içine `inset-0 w-full h-full` ile oturur. Hem `1440×900`, hem `1280×720`, hem de `390×844` ekranlarında **0 px kayma** garanti edilir.

#### A. Parlayan Elektrik Mor Hacim Kafesleri (`stroke="#A855F7"`, düğüm noktaları `#C084FC`, dolgu `rgba(168,85,247,0.08)`, `strokeWidth="1.6"`, `strokeDasharray="5 3"`)

| Kafes ID | Anatomik Bölge | Piksel-Onaylı Poligon (`viewBox="0 0 566 680"`) | Ek İç Çapraz / Bölme Çizgisi |
| --- | --- | --- | --- |
| `cage-horn-l` | Sol Boynuz (`x=239` dış kenar 3 px payla sarılı) | `points="236,38 266,6 284,12 282,62 248,62"` | `(241,40)→(281,38)` ve `(255,21)→(282,23)` |
| `cage-horn-r` | Sağ Boynuz | `points="320,58 338,8 358,10 375,40 352,62"` | `(326,36)→(371,39)` ve `(335,22)→(362,23)` |
| `cage-head` | Şapka + Baş | `points="210,72 262,16 355,18 398,74 378,142 358,205 256,204 226,142"` | Çene/burun `y=142`, göz bandı `y=110` |
| `cage-torso` | Geniş Omuzlu Gövde (sivri uçlar `(100,154)`/`(103,152)` ve `(490,137)`/`(487,142)` kesmeden sarılı!) | `points="97,148 494,136 418,320 390,422 210,422 182,320"` | Göğüs `y=256`, bel `y=340`, eksen `(296,142)→(299,422)` |
| `cage-pelvis` | Ceket Eteği / Kalça | `points="210,422 390,422 396,486 218,486"` | Ayrım `(306.5,422)→(306.5,486)` |
| `cage-arm-l` | Sol Kol Büküm Kafesi | `points="98,154 176,178 148,284 196,356 126,374 72,284"` | Dirsek menteşe `(76,284)→(148,284)` |
| `cage-arm-r` | Sağ Kol Büküm Kafesi | `points="418,162 490,144 490,266 492,368 420,368 424,264"` | Dirsek menteşe `(424,264)→(488,262)` |
| `cage-cane` | Baston Gövde Muhafazası (alt uç `y=642` tam içinde!) | `points="460,395 486,395 510,646 484,646"` | Eksen `(472,405)→(496,642)` |

#### B. İnce Esnek Yüzey Üçgen Ağı (`stroke="rgba(192,132,252,0.22)"`, `strokeWidth="0.85"`, `<g data-layer="surface-grid">`)

Toplam 17 temiz üçgen:
- **Gövde (10):** `(100,154)-(295,178)-(182,320)`, `(485,142)-(295,178)-(418,320)`, `(182,320)-(295,178)-(296,256)`, `(418,320)-(295,178)-(296,256)`, `(182,320)-(296,256)-(298,336)`, `(418,320)-(296,256)-(298,336)`, `(182,320)-(298,336)-(210,422)`, `(418,320)-(298,336)-(390,422)`, `(210,422)-(298,336)-(299,412)`, `(390,422)-(298,336)-(299,412)`.
- **Bacak (4, `opacity="0.75"`):** `(222,486)-(301,486)-(263,555)`, `(228,555)-(298,555)-(261,608)`, `(314,486)-(392,486)-(368,555)`, `(329,555)-(407,555)-(385,608)`.
- **Baş/Şapka (3):** `(210,72)-(309,46)-(285.5,110)`, `(398,74)-(309,46)-(322,110)`, `(256,204)-(309,161)-(358,205)`.

#### C. Parlayan Neon Zümrüt-Yeşil Hareket İskeleti (`stroke="#4ADE80"`, dış glow `rgba(34,197,94,0.85)`, eklem pini `fill="#07070B" stroke="#4ADE80" strokeWidth="2.1"` + merkez dolgu `#4ADE80`)

| Zincir | Segmentler (`(x1, y1) → (x2, y2)`) | Eklem Pinleri |
| --- | --- | --- |
| **4 Parçalı Omurga** | `(302,468) → (299,412) → (296,336) → (295,256) → (296,206)` | `pelvis`, `waist`, `chest`, `sternum`, `neck` |
| **Baş & Şapka Yay Hattı** | `(296,206) → (305,134) → (309,46)` | `head_root`, `hat_crown` |
| **Sol & Sağ Boynuz Yay Zinciri** | L: `(272,62) → (258,38) → (272,10)` · R: `(340,62) → (356,38) → (348,10)` (`strokeDasharray="3 2"`) | 2'şer küçük pin (`r="3.2"`) |
| **Köprücükler** | L: `(295,206) → (228,176) → (150,178)` · R: `(295,206) → (364,174) → (442,170)` | `shoulder_l`, `shoulder_r` |
| **Sol Kol (Kalçada)** | `(150,178) → (112,282) → (156,355) → (163,391) → (142,416)` + **avuç tabanından çıkan 3 tam opak (`alpha=255`) parmak yayı**: `(142,416)→(109,384)`, `(142,416)→(119,386)`, `(142,416)→(125,390)` | `elbow_l`, `wrist_l`, `hand_l`, `palm_l` + 3 uç pin (`r="2.6"`) |
| **Sağ Kol (Bastonda)** | `(442,170) → (454,260) → (462,348) → (466,379)` + kavrama yayları `(502,368)`, `(516,382)` | `elbow_r`, `wrist_r`, `hand_r` |
| **Baston Eksen Hattı** | `(472,405) → (482,450) → (490,550) → **`(496,642)`** | `cane_knob`, `cane_tip` (`r="4"`) |
| **Sol Bacak & Ayak** | Pelvis `(302,468) → (260,476) → (263,555) → (261,608) → (278,636) → (174,642)` | `hip_l`, `knee_l`, `ankle_l`, `toe_l` |
| **Sağ Bacak & Ayak** | Pelvis `(302,468) → (348,476) → (368,555) → (385,608) → (362,636) → (472,642)` | `hip_r`, `knee_r`, `ankle_r`, `toe_r` |

#### D. Fareyi Takip Eden Canlı `Göz Takibi` Hedef Retikülü

- **Referans Göz Merkezleri (`VP-D8b`):** Sol gözbebeği **`(285.5, 110)`**, sağ gözbebeği **`(322, 110)`**, orta odak **`(304, 110)`**.
- **Hedef Kutu (`rect` + köşe L-braketleri):** `x="262" y="90" width="80" height="38" rx="8"`, `#4ADE80` (`opacity: 0.92`).
- **Etkileşim:** Sahne üstünde `onPointerMove` dinlenir (fare/dokunmatik). İmleç `566×680` koordinatına çevrilir; **göz bebekleri** en fazla `±5 px` (yatay) / `±3.5 px` (dikey) yumuşak kayar, **dış retikül halkası** (`r="10.5"` kesikli hedef + ince bakış çizgisi) merkezden imlece doğru en fazla `38 px` uzanır.
- **Erişilebilirlik & Performans:** `prefers-reduced-motion: reduce` açıkken retikül `(304, 110)` sabitinde durur; `requestAnimationFrame` + DOM `transform` ref güncellemesiyle sıfır React re-render fırtınası.

### 2.4 Tam-En Sürüklenebilir Parlayan Mor/Yeşil `↔` Tarama Perdesi (`VP-D5c`)

- **Mevcut Yardımcı Yeniden Kullanımı:** `src/utils/pointerCapture.ts` (`safeSetPointerCapture`, `safeReleasePointerCapture`).
- **Varsayılan Açılış:** `splitPercent = 46` (sol yarıda aydınlık cel çizim, sağ yarıda göz + baston + omuz kafesi + bacak iskeletinin çoğunu kapsayan koyu obsidian X-Ray röntgeni).
- **Tam-En Kesme Mimarisi (`P6-D8a` & `VP-D5c` — Sıfır Ölü Kenar Bandı!):**
  - Monitörün **tam genişliğindeki** iki `position: absolute; inset: 0;` katmanı **sıfır `padding` ve sıfır `border`** taşır:
    - Sol katman (`data-hero-pane="left"`): tam-en `#ECEEF5` cel ızgarası + ortalanmış `aspect-[566/680] h-full` orijinal Baron `<img>`, **`clip-path: inset(0 ${100 - splitPercent}% 0 0)`**.
    - Sağ katman (`data-hero-pane="right"`): tam-en `#05050A` obsidian mor ızgara & radyal ambient ışık + ortalanmış `aspect-[566/680] h-full` X-Ray `<svg viewBox="0 0 566 680">`, **`clip-path: inset(0 0 0 ${splitPercent}%)`**.
  - Böylece `700px` geniş masaüstü monitöründe sağda/solda **130px ölü boş bant kalmaz**; arka plan ızgarası VE Baron çizimi birebir aynı `splitPercent`'te bölünür ve `0%`/`100%` kenarlarında artık genişlik **`0.0px`** olur!
- **Bölücü Çubuk:** `2px` dikey gradyan (`from-[#C084FC] via-[#4ADE80] to-[#A855F7]`), ortada **`44×44px`** yuvarlak cam `↔` tutamaç (`role="slider"`, `tabIndex={0}`, `aria-valuemin={0}`, `aria-valuemax={100}`, `aria-valuenow={splitPercent}`, `ArrowLeft`/`ArrowRight` ±5, `Home` 0, `End` 100).

### 2.5 4 Etkileşimli Vitrin Modu (WAI-ARIA `tablist` / `tabpanel`, Tek Standart Etiket `VP-D8e`)

| Mod Sekmesi (TR / EN) | ID | Varsayılan | Sahne İçeriği | Dürüstlük Notu |
| --- | --- | --- | --- | --- |
| **`01 Çizim`** / `01 Drawing` | `drawing` | — | Tam kadraj aydınlık cel masasında Baron'un dokunulmamış siyah mürekkep çizimi (`566 × 680`, ACME pegbar, köşe kadraj). | Gerçek `sample-hero.png` |
| **`02 Sayfa`** / `02 Sheet` | `sheet` | — | Sol ana plaka: gerçek Baron ön görünüm (`Birebir Senin Çizgin`). Sağ 2×2 blueprint ızgarası: `3/4 Sol`, `3/4 Sağ`, `90° Profil`, `180° Arka` ve alt 4 yüz ifadesi **temiz mimari çerçeveler** (sahte AI görseli üretilmez!). | `Örnek Vitrin · STRATA 2.5D Önizleme` |
| **`03 X-Ray`** / `03 X-Ray` | `xray` | **EVET (Açılış)** | Bölüm 2.2–2.4'teki tam-en sürüklenebilir cel ↔ obsidian X-Ray perdesi, `<feColorMatrix>` röntgen, mor hacim kafesleri, yeşil iskelet, ince yüzey ağı ve `Göz Takibi` retikülü. | `Örnek Vitrin · STRATA 2.5D Önizleme` |
| **`04 %0 AI`** / `04 0% AI` | `stage` | — | Obsidian sahne spotu & zemin elipsi üzerinde Baron + canlı fare-takipli göz noktaları + tek tık `El Salla Önizleme` / `Sakin Duruş` mikro-hareketi (`prefers-reduced-motion` güvenli) ve sahte video indirmesi olmadan dürüst `STRATA 2.5D` rozeti. | `Örnek Vitrin · STRATA 2.5D Önizleme` |

**Monitör Üst Durum Çubuğu (`VP-D5a` Mobil Taşma Koruması):**
- **`sm` ve üzeri (`>= 640px`):** Sol trafik ışıkları (`• • •`, `inline-flex`) · Orta **`Örnek Vitrin · STRATA 2.5D Önizleme`** damgası · Sağ `566 × 680` mono bilgi (`inline-flex`).
- **Mobil `< sm` (`390×844`):** Trafik ışıkları ve `566 × 680` etiketi **`hidden sm:inline-flex`** ile gizlenir; `Örnek Vitrin · STRATA 2.5D Önizleme` damgası tek satırda ortalanır. **Gerçek Chromium ölçümü:** `monitorWidth = 356px`, `stampWidth = 266.125px`, `stampHeight = 24px`, **`scrollOverflow = 0px`!**

---

## Bölüm 3 — 4 Yüzeyin Uygulama-Öncelikli (App-First) Yeni Mimarisi

### 3.1 Genel Kabuk & UI Primitifleri

- **`AppHeader.tsx`:** `h-14` (`56px`)–`h-16` (`64px`) ultra-temiz `.studio-glass` üst dock (`sticky top-0 z-30`). Sol: `BrandEmblem` + `Inktrope`. Orta: `Vitrin` · `Kadrom` (oyuncu sayısı pill'i). Sağ: Tema (`Koyu Stüdyo` / `Aydınlık Masa`), Dil (`TR`/`EN`), `AccountButton`. Mobilde (`390×844`) sıfır taşma, tüm dokunma hedefleri `>= 44×44px`.
- **`AtelierButton.tsx`:**
  - `primary`: `bg-[var(--btn-primary-bg)] text-[var(--btn-primary-fg)] hover:bg-[var(--btn-primary-hover)]` (`#FFFFFF` on `#6D28D9` `7.10:1` / hover `#7C3AED` `5.70:1`).
  - `secondary`: `bg-subtle/90 text-ink-primary border border-line hover:bg-[var(--bg-elevated)]` *(kilitli: `text-ink-primary`, `paper` `bg-elevated` üzerinde **`14.76:1`**!)*.
  - `sketch`: `border-accent-sketch/50 bg-accent-sketch/10 hover:bg-accent-sketch/20 text-ink-primary` *(kilitli: `paper` `/20` üzerinde `text-ink-primary` **`11.65:1`** — `#6D28D9` metin YASAK!)*.
  - `ghost`: şeffaf düşük gürültü (`text-ink-primary` / `text-ink-muted`).
  - `danger`: `border-accent-vermilion text-ink-primary` (veya `cinema` içinde `#FF6B4A`), hover'da yüksek kontrast dolgu (`#07070B` metin in `cinema`, `#FFFFFF` in `paper`). **`paper`'da `bg-accent-vermilion/10` üstünde kesinlikle `text-ink-primary` (`13.89–15.26:1`), asla `#C2361B`!**
- **`AtelierStamp.tsx`:**
  - `cinema`: `sketch` (`#F4F4F8` on `bg-accent-sketch/15` → `#292138` **`13.98:1`**), `ok` (`#4ADE80` on **`bg-status-ok/10`** → `#142421` **`9.24:1`**), `warn` (`#FBBF24` on **`bg-status-warn/10`** → `#262117` **`9.59:1`**), `ink` (`#A3A8BD` on `bg-subtle`).
  - `paper`: `sketch` / `ok` / `warn` yarı saydam rozetlerin tamamında **`text-ink-primary`** (`#0B0D14`, **`11.65–16.73:1`**) kullanılır (`bg-status-ok/15` veya `bg-accent-sketch/20` üzerinde renkli metin **yasak**!). Her zaman `>= 12px` mono.
- **`BrandEmblem.tsx`:** Mevcut pegbar + origami ok amblemi CSS token'larıyla otomatik koyu obsidian zemine uyarlanır; ok ucu imza vermilion `#FF6B4A` kalır.
- **`SwUpdateBanner.tsx` & `StorageHealthBanner.tsx`:** Akışta üstte (`shrink-0`, **asla `fixed bottom-`** yok), obsidian/cel token'larıyla yüksek kontrast (`>= 4.5:1`).
- **`AccountModal.tsx` & `LegalPolicyModal.tsx`:** `.studio-glass` modal kabuğu, `useModalA11y` ve WAI-ARIA `tablist` klavye dolaşımı korunur.
- **`ModalErrorBoundary.tsx`, `StudioErrorBoundary.tsx`, `WorkspaceErrorBoundary.tsx` (`VP-D8h`):** `V2-1` kapsamında token mirası ve tüm buton/hata metni kontrastları (`cinema` + `paper`, `>= 4.5:1`, `fontSize >= 12px`) doğrulanır.
- **`footer` (`App.tsx`):** Tek satır minimalist alt çubuk (`border-t border-line/70`), `Inktrope` + `Gizlilik & KVKK` · `Koşullar` · `Yerel Depo` (`min-h-[44px]`).

### 3.2 Yüzey 1 — Vitrin Sahnesi (`/` · `ShowcaseHome.tsx` + `DrawingDropzone.tsx` + `HeroXRayStage.tsx`)

> **Eski 7-kutu forum yığını tamamen kaldırılır.** Masaüstü `sm:grid-cols-4` tek satır mod çubuğu sayesinde `1440×900` (`~736px <= 760px`) ve `1280×720` (`~612px <= 680px`) ilk açılış ekranlarında tüm başrol **tek bakışta, kaydırmasız** sığar!

**Desktop `1440×900` Yerleşim & Yükseklik Matematiği (`VP-D5b`):**
- Üst header: `60px`
- Hero üst/alt padding: `24px + 24px = 48px`
- Sağ monitör: `44px` (üst durum çubuğu) + `522px` (`h-[clamp(380px,58dvh,540px)]`) + `2px` (kenar) + **`60px`** (`sm:grid-cols-4`, `p-2` + `min-h-[44px]` tek satır mod çubuğu!) = **`628px`**
- **Toplam Above-the-Fold:** `60 + 48 + 628 =` **`736px <= 760px <= 900px`!**
- **`1280×720` Kontrolü:** `56 + 32 + (44 + 418 + 2 + 60) =` **`612px <= 680px <= 720px`!**

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ [Logo] Inktrope          [ Vitrin ]  [ Kadrom ]        [Koyu/Aydın] [TR] [G] │ 60px
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌─ Sol Sütun (col-span-5) ─────────┐  ┌─ Sağ Sütun (col-span-7) ─────────┐ │
│  │ ● Birebir Senin Çizgin  ● %0 AI  │  │ [• • •] Örnek Vitrin · STRATA... │ │ 44px
│  │                                  │  ├──────────────────────────────────┤ │
│  │  Çizgin sende kalsın.            │  │ ┌───────────────┬──────────────┐ │ │
│  │  Canlanması bizde.               │  │ │ Cel Izgara    │ Obsidian     │ │ │
│  │                                  │  │ │ (Tam En!)     │ X-Ray (Tam!) │ │ │
│  │  Tek çizim bırak; karakter       │  │ │   [Baron]    ↔│  [Kafes +    │ │ │ 522px
│  │  sayfan, hareket iskeletin ve    │  │ │               │   İskelet +  │ │ │
│  │  canlı sahnen hazır olsun.       │  │ │               │  Göz Takibi] │ │ │
│  │                                  │  │ └───────────────┴──────────────┘ │ │
│  │  ┌─ #drawing-dropzone (kompakt)┐ │  ├──────────────────────────────────┤ │
│  │  │ [ Çizim Seç (Mor Primary) ] │ │  │[01 Çizim][02 Sayfa][●03 X-Ray]   │ │ 60px
│  │  │ [Kâğıt Foto] [Baron'u Aç]   │ │  │[04 %0 AI]  (tek satır 4'lü!)     │ │
│  │  └─────────────────────────────┘ │  └──────────────────────────────────┘ │
│  │  (varsa: [Kadroma Git (N) →])    │                                       │
│  └──────────────────────────────────┘                                       │
├────────────────── Below the Fold (Tek Kompakt Şerit) ────────────────────────┤
│  ┌── AI Video ────────┐  ┌── Klasik Kurulum ───┐  ┌── Inktrope STRATA 2.5D ┐│
│  │ Eriyen çizgi,      │  │ Günlerce manuel     │  │ Tek sefer hazırlık,    ││ ~150px
│  │ değişen yüz, ücret │  │ katman ve eklem     │  │ %0 AI sınırsız sahne   ││
│  └────────────────────┘  └─────────────────────┘  └────────────────────────┘│
├──────────────────────────────────────────────────────────────────────────────┤
│ Inktrope                              Gizlilik & KVKK  ·  Koşullar  ·  Depo  │ 48px
└──────────────────────────────────────────────────────────────────────────────┘
```

*(Şema notu: Masaüstünde `[01 Çizim] [02 Sayfa] [● 03 X-Ray] [04 %0 AI]` **tek satır `sm:grid-cols-4`** `60px` olarak yan yana dizilir; mobilde `grid-cols-2` **`112px`** 2×2 dokunmatik ızgaraya geçer.)*

**Tam Sahne Sürükle-Bırak Overlay:** Tüm `<main>` sarmalayıcısı `onDragEnter/Over/Leave/Drop` dinler; PNG/JPEG/WebP sürüklendiğinde ekranı mor/yeşil parlayan kesikli bir `.studio-glass` perde kaplar (`Çizimini sahneye bırak`). `DrawingDropzone` `id="drawing-dropzone"` kimliğini ve `max-w-2xl` sınıfını korur (`tests/uiSurfacesAndStore.test.ts:1183`); `ShowcaseHome` `[text-wrap:balance]` sınıfını korur (`L1188`).

**Mobile `390×844` Yerleşim:**
1. Header (`56px`, `0px` yatay taşma).
2. Kompakt başlık (`32px`) + 2 damga + **önce `HeroXRayStage`** (üst bar `hidden sm:inline-flex` sayesinde **`0px` taşma**, sahne `max-h-[420px]`, altında `grid-cols-2` `112px` 2×2 mod ızgarası, her buton `min-h-[44px]`).
3. Kompakt `DrawingDropzone` (3 buton alt alta tam genişlikte, `min-h-[44px]`).
4. Tek sütun 3 kıyas kartı + kompakt footer.

### 3.3 Yüzey 2 — Kadrom Galerisi (`/cast` · `CastRosterView.tsx` + `ActorCard.tsx`)

- **Üst Komut Barı:** Tek şerit `.studio-glass` toolbar (`Kadrom`, `{count} oyuncu` mono pill, sağda kompakt `Yeni Çizim Ekle` · `Bulutla Eşitle` · `Yedek İndir` · `Yedek Yükle`).
- **Oyuncu Kartları (`ActorCard.tsx`):** `lg:grid-cols-3`, `sm:grid-cols-2`, mobil `grid-cols-1`, `gap-5`. `#0E0F16` cam yüzey + `#262A3C` çerçeve (aktifte `#C084FC` ince kenarlık + hafif glow). **Portre Alanı:** `.ink-lightbox-plate` aydınlık cel plakası (`aspect-[4/3]`). Alt alan: kaynak türü & boyut (`mono 12px`), satır içi yeniden adlandırma, `Çizim hazır · STRATA 2.5D bağlantısı bekleniyor` damgası, `Stüdyoda Aç →` birincil mor buton + kompakt `Paylaş` / `Sil`.
- **Boş Durum:** Merkezi tek cam sahne + `DrawingDropzone`.

### 3.4 Yüzey 3 — Pro Oyuncu Stüdyosu (`/studio/:id` · `ActorStudioView.tsx` + 3 Sekme)

> **Dürüstlük Garantisi:** Bu yüzeyde kullanıcının kendi çizimleri için `STRATA 2.5D` motor yuvası **%100 boş ve fail-closed** kalır (`HeroXRayStage` ASLA import edilmez; `LiveActorXRayTab` sıfır `<line>`, sıfır `bone`, sıfır `type="range"` slider!).

- **Desktop `1440×900` Split Dock:** Üst `56px` `.studio-glass` dock (`[← Kadrom] {Oyuncu Adı} | [① Karakter Sayfası] [② X-Ray] [③ Sahne] | ● S`), ortada `.xray-stage-surface` + `.crop-marks` koyu viewport içinde `.ink-lightbox-plate` gerçek sanatçı çizimi, sağda `w-[340px]` cam denetçi. Sekme ③ seçildiğinde en altta tam genişlikte `84px` **Sade Zaman Şeridi** (`00:00 / 00:08`, `4 / 8 / 12 sn`).
- **Sekme ① (`CharacterSheetTab.tsx`):** Orijinal çizim + `Birebir Senin Çizgin` + `Karakter Sayfasını Paylaş` + 5 açı (`front`, `threeQuarterLeft`, `threeQuarterRight`, `profile90`, `back180`) & 4 ifade (`blink`, `talk`, `mouthO`, `mouthClosed`) blueprint yuvaları (`studioReadySlotHint` tek kez, `Hazır yuva` = `0`!).
- **Sekme ② (`LiveActorXRayTab.tsx`):** Sağ denetçide tek `X-Ray` anahtarı (`role="switch"`, **OFF durumunda `border-ink-muted bg-subtle` & `bg-ink-muted` korunur!**). Açıldığında yalnızca **8 dürüst boş şeffaf katman yuvası** (`data-xray-layer=*`) ve **Göz Takibi Yuvası** (`data-xray-eye-slot="true"`) listelenir — sıfır sahte `<line>` / `bone` / `type="range"`.
- **Sekme ③ (`SceneDirectorTab.tsx`):** Hazır hareketler, metin/ses dudak uyumu taslağı (`placeholder:text-ink-muted` korunur!), `Doğal Göz Kırpma` / `Göz Takibi` + 3 çıktı (`MP4 Video`, `Şeffaf Arka Planlı Video`, `İnteraktif Oyuncu Linki`) + **Sade Zaman Şeridi** (`00:00 / 00:08`, **`<progress>` / `role="progressbar"` yok!**).
- **Mobile `390×844`:** Dikey akış (`viewport` → `sağ denetçi` → `alt zaman şeridi`), `0px` taşma, `>= 44×44px` dokunma hedefleri.

### 3.5 Yüzey 4 — Viral Paylaşım Vitrini (`/s/:id` · `ShareShowcaseView.tsx`)

- **Atmosfer:** Obsidian sinema kartı (`.studio-glass` + `.crop-marks`), `P6-D8` dış kesme güvenliği (`data-share-pane="left|right"` üzerinde sıfır padding/border!), mor/yeşil gradyan bölücü çubuk, odak halkalarında **`focus-visible:ring-offset-2`** korunur (`tests/uiSurfacesAndStore.test.ts:1027`).
- **Tek Birincil Aksiyon:** `AtelierButton variant="primary" size="lg"` → `Kendi çizimini canlandır →` (`sharePrimaryCta`).

---

## Bölüm 4 — SEO / OG Poster / Statik Sayfalar, `v2` Tercih Geçişi, i18n & Test Matrisi

### 4.1 Yeni `public/` Görsel & SEO Varlıkları + 4 Statik HTML Koyu Renk Haritası (`VP-D3`)

| Dosya | V2 Değişikliği | Korunan Kurallar |
| --- | --- | --- |
| `public/og-card.svg` | `#07070B` obsidian arka plan, `#0E0F16` cam monitör, sağda stilize Baron röntgen temsili (`#A855F7` kafes + `#4ADE80` eksenler), solda `Çizgin sende kalsın. Canlanması bizde.` | Tüm `<text>` `font-size >= 12`; `extractSvgVisibleCopy` **0 jargon**; `0 kagit`! |
| `public/og-card.png` | `public/og-card.svg` dosyasından Playwright ile exact `1200×630` PNG (`V2-3`). | `parsePngHeader` `1200×630` geçerli PNG imzası! |
| `index.html` | `<html lang="tr" data-theme="cinema">`, `<meta name="theme-color" content="#07070B" />`, `<head>` kritik `<style>`, inline `style`'sız `<body>`, koyu pre-render `<main>` (`V2-1`). | JSON-LD `@graph`, canonical, OG/Twitter meta, `FONT_BELOW_12PX = 0`, 0 jargon. |
| `public/manifest.webmanifest` | `"background_color": "#07070B"`, `"theme_color": "#07070B"` (`V2-3`). | 2 kısayol (`/?action=upload`, `/cast`) ve 3 ikon aynen korunur. |
| `public/{about,guide,privacy,terms}/index.html` | Aşağıdaki eksiksiz koyu obsidian CSS haritası (`V2-3`). | Canonical, JSON-LD, `privacy` `<!-- legal-subprocessor-disclosure-start/end -->` işaretçileri **dokunulmadan korunur!** |
| `public/icon.svg` & `public/sw.js` | **Dokunulmaz** (`icon.svg` koyu/açık sistemde yüksek kontrastlı; `sw.js` build hash'iyle güncellenir). | — |

**4 Statik HTML (`public/{about,guide,privacy,terms}/index.html`) Kesin Koyu Tema Hex Haritası (`#2B5CE6` Kaldırıldı — Her Metin Çifti `>= 6.68:1`!):**

| CSS Seçici / Öğe | Sayfa(lar) | Yeni Renk / Stil | Efektif Zemin | WCAG 2.1 |
| --- | --- | --- | --- | ---: |
| `:root` | Tümü | `color-scheme: dark;` | — | — |
| `body` | Tümü | `background: #07070B; color: #F4F4F8;` | `#07070B` | **18.33:1** |
| `header`, `hr`, `footer` çizgi | Tümü | `border-color: #262A3C;` (dekoratif ayırıcı) | `#07070B` | non-text |
| **`a`** *(eski `#2B5CE6` yasak!)* | Tümü | **`color: #C084FC;`** (hover: `underline`) | `#07070B` / `#0E0F16` / `#161824` | **7.61 / 7.23 / 6.68:1** |
| `.brand` | Tümü | `color: #F4F4F8;` | `#07070B` | **18.33:1** |
| `.cta` / `.cta:hover` | `about`, `guide` | `background: #6D28D9;` (`#7C3AED` hover), `color: #FFFFFF;` | `#6D28D9` / `#7C3AED` | **7.10 / 5.70:1** |
| `.eyebrow` | `about`, `guide` | `color: #C084FC;` | `#07070B` | **7.61:1** |
| `h1`, `h2`, **`strong`**, `.step-title` | Tümü | `color: #F4F4F8;` | `#07070B` / `#0E0F16` / `#161824` | **18.33 / 17.42 / 16.08:1** |
| `p`, `li`, `footer` | Tümü | `color: #A3A8BD;` | `#07070B` / `#0E0F16` / `#161824` | **8.52 / 8.10 / 7.47:1** |
| `.card` | Tümü | `background: #0E0F16; border: 1px solid #262A3C;` | `#07070B` | non-text |
| `.step` | `about` | `background: #161824; border: 1px dashed rgba(192,132,252,0.45);` | `#0E0F16` | non-text |
| `.step-num` | `about` | `color: #C084FC;` | `#161824` | **6.68:1** |
| `.step-tag` | `guide` | `color: #FF6B4A;` | `#0E0F16` | **6.79:1** |
| `.note` | `about` | `background: #161824; border: 1px solid #262A3C; color: #F4F4F8;` | `#161824` | **16.08:1** |
| `.tip` | `guide` | `background: #161824; border: 1px dashed rgba(192,132,252,0.45); color: #F4F4F8;` | `#161824` | **16.08:1** |
| `.badge` | `privacy` | `color: #4ADE80; background: rgba(74,222,128,0.10); border: 1px solid rgba(74,222,128,0.45);` | `#0E1D17` (on `#07070B`) | **9.99:1** |
| `code` | `guide`, `privacy`, `terms` | `color: #E2E8F0; background: #161824;` | `#161824` | **14.31:1** |

### 4.2 Kesin Tek-Seferlik Tercih Geçişi: `inktrope:ui-prefs:v2` (`VP-D4` & `VP-D8d`)

> Eski v1 kullanıcılarının (kurucu dahil!) `inktrope:ui-prefs:v1` anahtarında `legacyStorageMigration.ts:241` veya v1 dil değişimi nedeniyle `"theme":"paper"` kayıtlı olduğundan opsiyonel bırakmak yerine **tek kesin strateji** kilitlenmiştir:

1. **`src/platform/legacyStorageMigration.ts`:**
   - **`L17`:** `export const LEGACY_V1_UI_PREFS_KEY = 'inktrope:ui-prefs:v1' as const;` ve `export const CANONICAL_UI_PREFS_KEY = 'inktrope:ui-prefs:v2' as const;` (`ALL_LEGACY_AND_DEAD_WEB_KEYS` dizisine `LEGACY_V1_UI_PREFS_KEY` eklenir; `src/platform/db.ts` bu sabitleri doğrudan import ettiğinden otomatik güncellenir!).
   - **`L85` (`readLegacyLocaleFallback`):** Sırasıyla `CANONICAL_UI_PREFS_KEY` (`v2`) → `LEGACY_V1_UI_PREFS_KEY` (`v1`) → `LEGACY_LOCALE_KEY` → `LEGACY_ALT_LOCALE_KEY` → `LEGACY_UI_PREFS_KEY` → `LEGACY_PREFS_KEY` okur.
   - **`L135` & `L229` yorumları:** Yeni varsayılan `'cinema'` olarak güncellenir.
   - **`L241`:** İlk V2 açılışında `v2` anahtarı yoksa, `LEGACY_V1_UI_PREFS_KEY` (veya eski `kagit:*`/`inktrope:locale`) içinden **YALNIZCA `locale`** taşınır ve **`{ theme: 'cinema', locale: legacyLocale }`** yazılır; ardından `LEGACY_V1_UI_PREFS_KEY` dahil tüm eski anahtarlar `localStorage`'tan silinir! Kullanıcı sonrasında `paper` seçerse `v2` içinde kalıcı saklanır (`{ force: false }` idempotency korunur).
2. **`src/store/useStudioStore.ts` (`L147–175`):**
   - `loadUiPrefs()`: `theme: parsed.theme === 'paper' ? 'paper' : 'cinema'`, varsayılan dönüş `{ theme: 'cinema', locale: fallbackLocale }`.
   - `saveUiPrefs()`: otomatik olarak `CANONICAL_UI_PREFS_KEY` (`'inktrope:ui-prefs:v2'`) yazar.
3. **`scripts/verify-inktrope-visual.mjs` (`L309`):** `localStorage.setItem('inktrope:ui-prefs:v2', ...)` olarak **`V2-1`**'de güncellenir.
4. **`tests/platformStorageAndSync.test.ts` (`L369`, `L436`, `L442–448`):**
   - `L369` ve `L436`: beklenen göç sonucu `{ theme: 'cinema', locale: 'en' }`.
   - `L442–448`: idempotency testi yeni yönde (`v2`'de `'paper'` + `'tr'` kayıtlıysa `{ force: false }` bunu ezmez!).
   - **Yeni test:** `v1` içinde `{"theme":"paper","locale":"en"}` varken ilk V2 geçişinde `v2` = `{"theme":"cinema","locale":"en"}` yazılır ve `v1` anahtarı silinir (`null`).

### 4.3 Yeni TR / EN `src/i18n/translations.ts` Anahtarları (`0` Jargon, `0` Ölü Anahtar, `VP-D8c,e,i`)

| Anahtar | TR | EN |
| --- | --- | --- |
| `themeToCinemaLabel` *(güncel)* | `Koyu Stüdyo` | `Dark Studio` |
| `themeToPaperLabel` *(güncel)* | `Aydınlık Masa` | `Light Table` |
| `dropzoneTrySampleBtn` *(güncel, `VP-D8c`)* | `Şapkalı Baron'u Aç` | `Open Horned Baron` |
| `heroXRaySampleStamp` | `Örnek Vitrin · STRATA 2.5D Önizleme` | `Sample Showcase · STRATA 2.5D Preview` |
| `heroXRayModeDrawing` *(`VP-D8e`)* | `01 Çizim` | `01 Drawing` |
| `heroXRayModeSheet` *(`VP-D8e`)* | `02 Sayfa` | `02 Sheet` |
| `heroXRayModeXRay` *(`VP-D8e`)* | `03 X-Ray` | `03 X-Ray` |
| `heroXRayModeStage` *(`VP-D8e`)* | `04 %0 AI` | `04 0% AI` |
| `heroXRayModesAria` | `Örnek vitrin modu seç` | `Select sample showcase mode` |
| `heroXRaySliderAria` | `X-Ray tarama perdesi — karşılaştırmak için sürükle` | `X-Ray scan curtain — drag to compare` |
| `heroXRayLegendCage` | `Hacim Kafesi` | `Volume Cage` |
| `heroXRayLegendSkeleton` | `Hareket İskeleti` | `Motion Skeleton` |
| `heroXRayLegendGrid` | `Esnek Yüzey Ağı` | `Flexible Surface Grid` |
| `heroXRayLegendEye` | `Göz Takibi` | `Eye Tracking` |
| `heroXRayStagePlayBtn` | `El Salla Önizleme` | `Wave Preview` |
| `heroXRayStageIdleBtn` | `Sakin Duruş` | `Idle Pose` |
| `heroXRaySheetPlaceholderNote` | `Dört ek açı ve yüz ifadesi STRATA 2.5D bağlandığında oluşur.` | `Extra angles and expressions generate when STRATA 2.5D connects.` |
| `heroXRayDropOverlay` | `Çizimini sahneye bırak` | `Drop your drawing onto the stage` |
| `showcaseCompareTitle` | `Neden Inktrope?` | `Why Inktrope?` |
| `showcaseCompareAiTitle` | `AI Video` | `AI Video` |
| `showcaseCompareAiDesc` | `Eriyen çizgi, değişen yüz, tekrar ücret` | `Melted lines, drifting face, repeat fees` |
| `showcaseCompareClassicTitle` | `Klasik Kurulum` | `Classic Setup` |
| `showcaseCompareClassicDesc` | `Günlerce süren manuel katman ve eklem ayarı` | `Days of manual layer and joint setup` |
| `showcaseCompareInktropeTitle` | `Inktrope STRATA 2.5D` | `Inktrope STRATA 2.5D` |
| `showcaseCompareInktropeDesc` | `Tek sefer hazırlık, %0 AI sınırsız sahne` | `One-time prep, unlimited 0% AI staging` |

**`V2-2`'de Silinecek Eski `showcase*` Anahtarları — Tam Tekil 17 Anahtar (`VP-D8i`, `DEAD_I18N_KEYS = 0`):**
1. `showcaseStepsTitle`
2. `showcaseStep1Title`
3. `showcaseStep1Desc`
4. `showcaseStep2Title`
5. `showcaseStep2Desc`
6. `showcaseStep3Title`
7. `showcaseStep3Desc`
8. `showcaseStep4Title`
9. `showcaseStep4Desc`
10. `showcaseBlock1Title`
11. `showcaseBlock1Point1`
12. `showcaseBlock1Point2`
13. `showcaseBlock1Point3`
14. `showcaseBlock2Title`
15. `showcaseBlock2Body`
16. `showcaseBlock3Title`
17. `showcaseBlock3Body`

*(Korunan eski anahtarlar: `showcaseStampOriginal`, `showcaseStampZeroAi`, `showcaseHeroLead`, `showcaseGoToCastOne`, `showcaseGoToCastMany`, `showcaseEngineReadyBadge`, `showcaseEngineDegradedBadge`.)*

### 4.4 6 Vitest Dosyası Hizalama & Koruma Matrisi (`VP-D6` & `VP-D8g`)

| Test Dosyası | Paket | Tam Hizalama / Koruma Detayı |
| --- | --- | --- |
| `tests/engineSlotContract.test.ts` | Dokunulmaz | Fail-closed `STRATA 2.5D` slot sözleşmesi %100 korunur. |
| `tests/workerAuthVaultShareSlot.test.ts` | Dokunulmaz | Auth, 3-branch OAuth, KVKK, cloud vault, share ve `501` slot testleri %100 korunur. |
| `tests/i18nAndHumanLanguageGate.test.ts` | **`V2-1`** | Yalnızca `L508–524` CSS token beklentileri yeni kilitli hex'lerle (`#07070b`, `#0e0f16`, `#f4f4f8`, `#a855f7`, `#c084fc`, `#22c55e`, `#4ade80`, `#f3f4f9`, `#0b0d14`, `#6d28d9`) güncellenir. `<= 250` tavanı, jargon, ölü anahtar, EN sızıntı, font tabanı ve `fixed bottom-` kapıları **hiç gevşetilmez!** |
| `tests/hygieneDeadCodeAndFontFloor.test.ts` | **`V2-1` + `V2-3`** | **`V2-1`'de (`L623–631`):** `index.html` assertion'ı (`data-theme="cinema"`, `theme-color="#07070B"`, `#F5F0E6` yok, `<body style=...>` yok). **`V2-3`'te (`L653–664`, `L677+`):** `manifest.webmanifest` `#07070B` ve yeniden üretilen `og-card.png` `1200×630`. Suite 1–4 %100 dokunulmaz! |
| `tests/platformStorageAndSync.test.ts` | **`V2-1`** | `L369` & `L436` → `theme: 'cinema'`, `L442–448` idempotency (`v2` `'paper'` ezilmez) + yeni **`v1 ('paper','en') → v2 ('cinema','en')` tek-seferlik geçiş ve `v1` silme testi**. |
| `tests/uiSurfacesAndStore.test.ts` | **`V2-1` + `V2-2`** | **`V2-1`:** `L304` `beforeEach` `theme: 'cinema'`. **`V2-2`:** yeni `HeroXRayStage` dürüstlük ve 4 mod testi (`Örnek Vitrin · STRATA 2.5D Önizleme`, `role="slider"`, `01 Çizim`–`04 %0 AI`). **Zorunlu Koruma Listesi (`VP-D8g`):** `LiveActorXRayTab` OFF switch (`border-ink-muted bg-subtle`, `bg-ink-muted`, `L1041–1050`) + sıfır `<line>` / `bone` / `type="range"`; `SceneDirectorTab` (`00:00 / 00:08`, `placeholder:text-ink-muted`, `Sade Zaman Şeridi`, `<progress>`/`role="progressbar"` yok, `L569–574`); `CharacterSheetTab`/`LiveActorXRayTab` (`studioReadySlotHint` tek kez, `Hazır yuva` = `0`, `L1053–1076`); `ShareShowcaseView` (`focus-visible:ring-offset-2`, `L1027`); `DrawingDropzone` (`max-w-2xl`, `L1183`); `ShowcaseHome` (`[text-wrap:balance]`, `L1188`). |

### 4.5 `scripts/verify-inktrope-visual.mjs` — Güncellenmiş 12-Kare Görsel Kanıt Matrisi

- **`V2-1`'de:** `L309` `'inktrope:ui-prefs:v1'` → `'inktrope:ui-prefs:v2'`.
- **`V2-2`'de:** `L284 assertDropzoneSingleRow` → sol sütun kompakt `Çizim Seç` üstte + `[Kâğıt Fotoğrafı]` / `[Şapkalı Baron'u Aç]` altta 2'li satır düzenini doğrulayan `assertDropzoneHeroLayout`; `L400, L512` buton seçicisi `/Şapkalı Baron'u Aç/i` (`VP-D6`).
- **`V2-3`'te:** Tam 12-kare matris (`01`..`12c`), `cinema` varsayılan + `paper` ikincil, `01b-showcase-atf-1440x900.png` (`bottom <= 900`), `03-showcase-mobile-cinema-tr.png` (`0px` taşma, üst damga tek satır!), slider `Home=0%` / `End=100%` (`<= 0.5px` artık!), `08-studio-xray-desktop-cinema-tr.png` (sıfır `<line>` / sıfır sahte kemik / sıfır `range`), `11a/b/c` local D1 `/api/share/:id` round-trip, `12a/b/c` banner & modal WAI-ARIA. Her karede `FONT_BELOW_12PX = 0`, `toastOverlaps = 0`, `0 console.error`, `0 pageerror`.

---

## Bölüm 5 — 3 Atomik Uygulama Paketi (`V2-1`, `V2-2`, `V2-3` — Her Biri %100 Yeşil!)

### Paket `V2-1` — Obsidian X-Ray Tasarım Sistemi, `v2` Tercih Geçişi, Kabuk & ErrorBoundary Doğrulaması

- **Değişecek Dosyalar:**
  1. `src/index.css` (`191`–`228` satır, `<= 250` tavan, `:root / [data-theme='cinema']` varsayılan + `[data-theme='paper']`, `.studio-glass`, `.xray-stage-surface`, `.studio-ambient-bg`, **`.crop-marks`**, `.ink-lightbox-plate`)
  2. `index.html` (`data-theme="cinema"`, `theme-color="#07070B"`, kritik `<head>` `<style>`, inline `style`'sız temiz `<body>`, koyu pre-render `<main>`)
  3. `src/platform/legacyStorageMigration.ts` (`L17` `CANONICAL_UI_PREFS_KEY = 'inktrope:ui-prefs:v2'` & `LEGACY_V1_UI_PREFS_KEY = 'inktrope:ui-prefs:v1'`, `L85`, `L135`, `L229`, **`L241`** `'cinema'`)
  4. `src/store/useStudioStore.ts` (`L147–175` varsayılan `'cinema'`)
  5. `src/components/layout/{AppHeader,SwUpdateBanner}.tsx`, `src/components/ui/{AtelierButton,AtelierStamp,BrandEmblem,PegbarStrip,StorageHealthBanner}.tsx`, `src/App.tsx`, `src/components/account/{AccountButton,AccountModal}.tsx`, `src/components/legal/LegalPolicyModal.tsx`
  6. **Kontrast doğrulama (`VP-D8h`):** `src/components/ui/{ModalErrorBoundary,StudioErrorBoundary,WorkspaceErrorBoundary}.tsx`
  7. **Aynı pakette güncellenen test/betikler (`VP-D6`):** `tests/i18nAndHumanLanguageGate.test.ts` (`L508–524`), `tests/platformStorageAndSync.test.ts` (`L369, L436, L442–448` + `v1→v2` testi), **`tests/hygieneDeadCodeAndFontFloor.test.ts` (`L623–631` `index.html` kontrolü)**, `tests/uiSurfacesAndStore.test.ts` (`L304` `beforeEach`), `scripts/verify-inktrope-visual.mjs` (`L309` `v2` prefs).
- **Dokunulmazlar:** `worker/`, `wrangler.jsonc`, `migrations/`, `package.json`, `src/engine-slot/`, `public/*` (`V2-3`'te güncellenir; **canlı deploy `V2-3` kapanana kadar yapılmaz**).
- **Zorunlu Yeşil Çıkış Kapıları:** `npx tsc --noEmit` (`0`), `npm run build` (`0`), **`npx vitest run` (`6/6` dosya, %100 YEŞİL!)**, `index.css <= 250` satır.

### Paket `V2-2` — Başrol `HeroXRayStage.tsx` & 4 Yüzeyin App-First Yeniden Tasarımı

- **Değişecek / Eklenecek Dosyalar:**
  1. **YENİ** `src/components/showcase/HeroXRayStage.tsx` (`getSampleHeroAssetUrl()`, inline SVG `<filter id="baron-xray-filter">` `<feColorMatrix>` + mor dış rim, piksel-onaylı `VP-D8b` koordinatları, tam-en `clip-path` perdesi, `pointerCapture.ts`, `sm:grid-cols-4` / `grid-cols-2` mod barı, `hidden sm:inline-flex` mobil üst bar, `Örnek Vitrin · STRATA 2.5D Önizleme`)
  2. `src/components/showcase/ShowcaseHome.tsx` (`1440×900` `~736px` split hero + tam sahne drag-drop + tek 3-kart kıyas şeridi; `[text-wrap:balance]` korunur)
  3. `src/components/showcase/DrawingDropzone.tsx` (`id="drawing-dropzone"`, `max-w-2xl` korunur, `Şapkalı Baron'u Aç` / `Open Horned Baron`)
  4. `src/components/cast/{CastRosterView,ActorCard}.tsx`, `src/components/studio/{ActorStudioView,CharacterSheetTab,LiveActorXRayTab,SceneDirectorTab}.tsx` (split dock; **kullanıcı çizimlerinde sıfır `<line>`, sıfır `bone`, sıfır `range`, `HeroXRayStage` import yasağı!**), `src/components/share/ShareShowcaseView.tsx` (`focus-visible:ring-offset-2` korunur!)
  5. `src/i18n/translations.ts` (Bölüm 4.3 yeni anahtarlar + **tam 17 tekil anahtarın temizliği** → `DEAD_I18N_KEYS = 0`)
  6. `tests/uiSurfacesAndStore.test.ts` (yeni `HeroXRayStage` dürüstlük/4-mod testleri + Bölüm 4.4 `VP-D8g` koruma listesinin tamamı)
  7. `scripts/verify-inktrope-visual.mjs` (`assertDropzoneHeroLayout` & `/Şapkalı Baron'u Aç/i` — `VP-D6`!)
- **Zorunlu Yeşil Çıkış Kapıları:** `npx tsc --noEmit` (`0`), `npm run build` (`0`), **`npx vitest run` (`6/6` dosya, %100 YEŞİL!)**.

### Paket `V2-3` — Koyu SEO / OG Poster (`1200×630`) / Statik Sayfalar & 12-Kare Playwright Görsel Kanıt + Canlı Geçiş

- **Değişecek Dosyalar:**
  1. `public/og-card.svg` + `public/og-card.png` (Playwright exact `1200×630` PNG)
  2. `public/manifest.webmanifest` (`#07070B`)
  3. `public/{about,guide,privacy,terms}/index.html` (Bölüm 4.1 hex haritası; `privacy` subprocessor işaretçileri aynen korunur!)
  4. `tests/hygieneDeadCodeAndFontFloor.test.ts` (`manifest.webmanifest` `#07070B` & `og-card.png` `1200×630`)
  5. `scripts/verify-inktrope-visual.mjs` (Bölüm 4.5 tam 12-kare matris)
- **Zorunlu Yeşil Çıkış Kapıları:** `npx tsc --noEmit` (`0`), `npm run build` (`0`, `three`/`mp4-muxer` = `0`), **`npx vitest run` (`6/6` dosya, %100 YEŞİL!)**, `node scripts/verify-inktrope-visual.mjs` (12 grup PNG **`read_file` ile gözle incelenerek** onaylanır!).
- **Canlı Dağıtım:** Yalnızca `V2-1`+`V2-2`+`V2-3` %100 kapanıp kurucudan açık dağıtım onayı alındıktan sonra tek seferde Cloudflare cutover yapılır; ardından canlı `https://inktrope.com` Desktop `1440×900` & Mobile `390×844` ekran görüntüleri alınıp `work-log.db` içine işlenir.

---

## Açık Riskler & Önlemler

| Risk | Önlem |
| --- | --- |
| Eski v1 tarayıcılarında `localStorage['inktrope:ui-prefs:v1']` içinde `"theme":"paper"` kayıtlı olabilir. | **Çözüldü (`VP-D4`):** `inktrope:ui-prefs:v2` anahtarına tek-seferlik geçişle `locale` korunur, `theme` bir kez `'cinema'` başlatılır ve eski `v1` anahtarı temizlenir. |
| Tarayıcılar arası SVG `<feColorMatrix>` render farkı (Safari vs Chromium). | Sabit ofsetler alfa sütununa yazıldığı için şeffaf arka plan %100 şeffaf kalır (`colorInterpolationFilters="sRGB"`). `V2-2` görsel doğrulamasında tüm 4 mod + `cinema`/`paper` temaları `read_file` ile gözle doğrulanacaktır. |
| `1280×720` küçük dizüstü ekranlarında taşma riski. | Monitör gövdesi `h-[clamp(380px,58dvh,540px)]` + `sm:grid-cols-4` (`60px`) ile `1280×720`'de **`~612px <= 680px`** ve `1440×900`'de **`~736px <= 760px`** akışkan sığdırılır. |

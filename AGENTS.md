# Inktrope (`inktrope.com`) — Kalıcı Kurallar & Mimari Sınırlar (`AGENTS.md`)

Bu dosya, Inktrope üzerinde çalışan tüm ajanlar için **bağlayıcı ve istisnasız** kuralları tanımlar.

---

## 1. Ürün Mimarisi (4 Yalın Yüzey + Boş `STRATA 2.5D` Yuvası)

Inktrope (*"Çizgin sende kalsın. Canlanması bizde."*) dört sade yüzeyli modern çizgi film ve mürekkep atölyesidir:

1. **Vitrin (`/`):** Slogan, 4 adımlı hikâye şeridi (`Çizimin → Karakter Sayfası → X-Ray İskelet → Canlı Sahne`), tek ana davet (`Çizimini Bırak`), 3 kısa özet blok ve sade altbilgi.
2. **Kadrom (`/cast`):** Misafir yerel depo + isteğe bağlı izole bulut kasa tek gerçeklik kaynağı (`actors` + `activeActorId`), satır içi adlandırma, silme, bulut eşitleme ve `.inktrope.zip` yedek indir/yükle.
3. **Oyuncu Stüdyosu (`/studio/:id`):** 3 temiz sekme — `Karakter Sayfası` (orijinal çizim + 5 açı/4 yüz ifadesi yuvaları + paylaş), `Canlı Oyuncu & X-Ray` (tek zarif `X-Ray` düğmesi, 0 karmaşık parametre), `Sahne & Yönet · %0 AI` (hareket seçici, ses/metin dudak uyumu taslağı, göz takibi, sade zaman şeridi, 3 çıktı akışı).
4. **Paylaşım Vitrini (`/s/:id`):** `Orijinal Çizim ↔ Karakter Sayfası / X-Ray / Canlı Sahne` kıyaslaması ve *"Kendi çizimini canlandır →"* çağrısı.

### Boş Motor Yuvası (`src/engine-slot/` & `/api/engine/*`)
- Varsayılan adaptör (`UnconnectedStrataEngineSlot`) ve sunucu `/api/engine/*` uçları dürüstçe `disconnected` / `501` döner; **0 sahte çıktı, 0 sahte animasyon, 0 sessiz yedek (fallback)**.
- Gelecekte `STRATA 2.5D` bağlandığında yalnızca `registerStrataEngineSlot(realAdapter)` ve `/api/engine/*` yönlendirmesi takılır; arayüz sözleşmesi değişmez.
- Kilitli ürün değişmezleri: ön cephe çizimde `frontViewAiTouchPercent: 0`, sahne aşamasında `aiUsagePercent: 0`, `renderBackend: 'deterministic-cpu'`.

---

## 2. Tasarım & Erişilebilirlik Sabitleri

| Kural | Kilitli Değer |
| :--- | :--- |
| Varsayılan Tema | Aydınlık Kâğıt Atölyesi (`data-theme="paper"`: `#F5F0E6` / `#FFFDF9` / `#171513` / `#E04628` / `#2B5CE6`) |
| Alternatif Tema | Koyu Sinema Işık Masası (`data-theme="cinema"`: `#141311` / `#1D1B18` / `#F4EFE6`) |
| Yazı Boyutu Tabanı | Tüm yüzeylerde, modallarda ve statik sayfalarda **`fontSize >= 12px`** (`text-xs` tabanı) |
| Kontrast Standardı | **WCAG AA `>= 4.5:1`** (ana mürekkep, ikincil metin ve tüm düğmelerde) |
| Dokunmatik Hedef | Tüm etkileşimli düğmeler **`>= 44×44px`** (`min-h-[44px]`) |
| Üst Bildirim Kuralı | `SwUpdateBanner` ve `StorageHealthBanner` üst akışta (`shrink-0`); asla `fixed bottom-*` yok |
| İnsan Dili Kuralı | TR ve EN kullanıcı metinlerinde yasaklı mühendis jargonu `= 0`, ölü çeviri anahtarı `= 0` |
| Görsel Stil Dosyası | `src/index.css <= 250` satır |

---

## 3. Kalıcı Kurucu Kuralları (İstisnasız)

1. **Canlı Dağıtım Kilidi:** Kullanıcının açık yazılı onayı olmadan `npx wrangler deploy`, `wrangler d1 migrations apply --remote`, `wrangler queues`, `wrangler r2` veya `modal deploy` **ASLA** çalıştırılmaz. Test ve görsel doğrulama yalnızca lokal `--local --persist-to <temp-dir>` üzerinde yapılır.
2. **Sıfır Sahte Çıktı & Sessiz Fallback Yasağı:** Eksik motor veya hata asla sessizce yutulmaz ya da sahte sonuçla örtülmez (`fail-closed`).
3. **Gözle Doğrulama Zorunluluğu (`#35`, `#44`, `#51`):** Görsel çıktılar ve ekran görüntüleri bizzat `read_file` ile incelenmeden hiçbir görsel iş "tamamlandı" sayılamaz.
4. **Değişmez Veritabanı Geçmişi:** `migrations/0001..0007` dosyalarına dokunulmaz.
5. **Zorunlu İş Sonu İzinli A'dan Z'ye Denetim & Düzeltme Döngüsü:**
   - Bir iş/paket tamamlandığında yeni işe geçmeden önce kullanıcıdan açıkça denetim izni iste.
   - İzin verilince plandaki her tekil maddeyi gerçek kod, `git diff`, doğrulama komutları ve görsel kanıtla (`TAM` / `EKSİK` / `HATALI`) denetle; en ufak eksik/hata varsa düzeltme planı çıkar, düzelt ve tekrar denetim izni iste.
   - Yalnızca **0 açık madde · 0 hata · 0 atlanan şart** kanıtlandığında paket **KAPANDI** sayılır.

---

## 4. Güncel Doğrulama Komutları

```bash
npx tsc --noEmit
npm run build
npx vitest run
node scripts/verify-inktrope-visual.mjs
```

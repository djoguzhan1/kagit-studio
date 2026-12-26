# Inktrope — Çizgin Sende Kalsın. Canlanması Bizde.

**Canlı Adres:** [https://inktrope.com](https://inktrope.com/) · [Hakkında](https://inktrope.com/about) · [Kullanım Rehberi](https://inktrope.com/guide) · [Gizlilik](https://inktrope.com/privacy) · [Koşullar](https://inktrope.com/terms)

**Inktrope**, sanatçının kendi çizimini bozmadan **4 yalın adımda** 2.5D karaktere ve sahneye hazırlamak için tasarlanmış reklamsız bir tarayıcı atölyesidir:

**Çizimin → Karakter Sayfası → X-Ray İskelet → %0 AI Canlı Sahne**

## Ürün Yüzeyleri

- **Vitrin (`/`):** Çizimini bırak (PNG, JPEG, WebP), kâğıt fotoğrafı çek veya örnek çizimle başla.
- **Kadrom (`/cast`):** Yerel tarayıcı deposu + isteğe bağlı izole bulut kasa, satır içi adlandırma, silme ve taşınabilir `.inktrope.zip` yedek indir/yükle.
- **Oyuncu Stüdyosu (`/studio/:id`):**
  1. **Karakter Sayfası:** Orijinal çizim (*Birebir Senin Çizgin*), 5 açı ve 4 yüz ifadesi yuvaları, tek tık paylaşım bağlantısı.
  2. **Canlı Oyuncu & X-Ray:** Tek zarif `X-Ray` düğmesiyle sade şeffaf katman ve göz takibi görünümü.
  3. **Sahne & Yönet (`%0 AI`):** Hazır hareket seçici, ses/metin dudak uyumu taslağı, otomatik göz kırpma, göz takibi hedefi ve sade zaman şeridi.
- **Paylaşım Vitrini (`/s/:id`):** Orijinal çizim kıyaslama görünümü ve tek ana çağrı (*"Kendi çizimini canlandır →"*).

## Motor Durumu

Arayüz kabuğu, Kadrom, bulut eşitleme ve paylaşım bağlantıları çalışır durumdadır. Otomatik dönüştürme ve `MP4` / `Şeffaf Arka Planlı Video` çıktıları **`STRATA 2.5D`** motor bağlantısına hazır boş ve dürüst yuva (`src/engine-slot/` & `/api/engine/*`) olarak bekler; sahte çıktı veya gizli yedek üretilmez.

## Yerel Geliştirme ve Doğrulama

```bash
npm install
npm run dev
npx tsc --noEmit
npm run build
npx vitest run
node scripts/verify-inktrope-visual.mjs
```

> Not: Canlı dağıtım yalnızca açık onay ile yapılır; yerel doğrulama her zaman geçici lokal veri deposu üzerinde çalışır.

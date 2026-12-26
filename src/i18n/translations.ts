import type { StudioLocale } from '../types/studio';

export type { StudioLocale };

/**
 * 100% Human-Language, Zero-Dead-Key TR + EN Dictionary (Paket P3).
 * Only keys actively referenced by `src/platform/*`, `useStudioStore`, `App.tsx`,
 * and global shell/modal/error/banner components live here.
 * Surface 1–2 keys are added in P4; Surface 3–4 keys are added in P5.
 */
const TR = {
  // Brand, Navigation & Global Shell
  brandTagline: 'Çizgin sende kalsın. Canlanması bizde.',
  navMainAria: 'Ana gezinme',
  navHomeAria: 'Inktrope Vitrinine dön',
  navShowcase: 'Vitrin',
  navCast: 'Kadrom',
  themeToCinemaLabel: 'Koyu Stüdyo',
  themeToPaperLabel: 'Aydınlık Masa',
  themeToggleToCinemaAria: 'Koyu Sinema Işık Masası temasına geç',
  themeToggleToPaperAria: 'Aydınlık Kâğıt Atölyesi temasına geç',
  localeToggleAria: 'Dili İngilizceye çevir',
  toastDismissAria: 'Bildirimi kapat',
  shellStatusBadge: 'STRATA 2.5D · Bağlantı bekleniyor',

  // Showcase (Surface 1)
  showcaseStampOriginal: 'Birebir Senin Çizgin',
  showcaseStampZeroAi: '%0 AI Sahne',
  showcaseHeroLead:
    'Tek bir çizim bırak; karakter sayfan, hareket iskeletin ve canlı sahnen kendi çizgin bozulmadan hazırlansın.',
  showcaseGoToCastOne: 'Kadroma Git ({count} oyuncu)',
  showcaseGoToCastMany: 'Kadroma Git ({count} oyuncu)',
  showcaseEngineReadyBadge: 'STRATA 2.5D · Bağlantı hazır',
  showcaseEngineDegradedBadge: 'STRATA 2.5D · Geçici kesinti',
  showcaseCompareTitle: 'Neden Inktrope?',
  showcaseCompareAiTitle: 'AI Video',
  showcaseCompareAiDesc: 'Eriyen çizgi, değişen yüz, tekrar ücret',
  showcaseCompareClassicTitle: 'Klasik Kurulum',
  showcaseCompareClassicDesc: 'Günlerce süren manuel katman ve eklem ayarı',
  showcaseCompareInktropeTitle: 'Inktrope STRATA 2.5D',
  showcaseCompareInktropeDesc: 'Tek sefer hazırlık, %0 AI sınırsız sahne',

  // Hero X-Ray Sample Stage
  heroXRaySampleStamp: 'Örnek Vitrin · STRATA 2.5D Önizleme',
  heroXRayModeDrawing: '01 Çizim',
  heroXRayModeSheet: '02 Sayfa',
  heroXRayModeXRay: '03 X-Ray',
  heroXRayModeStage: '04 %0 AI',
  heroXRayModesAria: 'Örnek vitrin modu seç',
  heroXRaySliderAria: 'X-Ray tarama perdesi — karşılaştırmak için sürükle',
  heroXRayLegendCage: 'Hacim Kafesi',
  heroXRayLegendSkeleton: 'Hareket İskeleti',
  heroXRayLegendGrid: 'Esnek Yüzey Ağı',
  heroXRayLegendEye: 'Göz Takibi',
  heroXRayStagePlayBtn: 'El Salla Önizleme',
  heroXRayStageIdleBtn: 'Sakin Duruş',
  heroXRaySheetPlaceholderNote:
    'Dört ek açı ve yüz ifadesi STRATA 2.5D bağlandığında oluşur.',
  heroXRayDropOverlay: 'Çizimini sahneye bırak',

  // Drawing Dropzone
  dropzoneHeading: 'Çizimini Bırak',
  dropzoneSub:
    'PNG, JPEG veya WebP sürükle-bırak ya da kâğıt fotoğrafını çek. Çizimin cihazında güvenle saklanır.',
  dropzonePickFileBtn: 'Çizim Seç',
  dropzoneTakePhotoBtn: 'Kâğıt Fotoğrafı',
  dropzoneTrySampleBtn: "Şapkalı Baron'u Aç",
  dropzoneValidating: 'Çizim doğrulanıyor…',
  dropzoneCameraOpen: 'Kamera açılıyor…',
  dropzoneCameraCaptureBtn: 'Fotoğrafı Çek',
  dropzoneCameraCancelBtn: 'Kamerayı Kapat',
  dropzoneCameraHint: 'Çizimini düz ışıkta çerçevenin içine yerleştir.',
  dropzoneCameraPreviewAria: 'Kâğıt fotoğrafı kamera önizlemesi',
  dropzoneDragActive: 'Bırak, çizimini doğrulayıp Kadroma ekleyelim',
  dropzoneSampleLoadErr:
    'Örnek çizim yüklenemedi. Bağlantını kontrol edip tekrar dene.',
  dropzoneErrSaveFailed:
    'Çizim şu an kaydedilemedi. Lütfen tekrar dene.',
  dropzonePaperPhotoDefaultName: 'Kâğıt Çizimi',
  dropzoneErrorDismissAria: 'Hata mesajını kapat',
  dropzoneAddedToast: '{name} Kadroma eklendi.',

  // Cast Roster & Actor Cards (Surface 2)
  castTitle: 'Kadrom',
  castSubtitle: 'Kişisel çizgi film atölyende kayıtlı oyuncuların.',
  castCountEmpty: 'Henüz oyuncu yok',
  castCountOne: '{count} oyuncu',
  castCountMany: '{count} oyuncu',
  castAddDrawingBtn: 'Yeni Çizim Ekle',
  castHideDropzoneBtn: 'Paneli Kapat',
  castSyncCloudBtn: 'Bulutla Eşitle',
  castExportBackupBtn: 'Yedek İndir (.inktrope.zip)',
  castImportBackupBtn: 'Yedek Yükle (.inktrope.zip)',
  castEmptyTitle: 'İlk oyuncunu sahneye davet et',
  castEmptyDesc:
    'Dijital çizimini ya da kâğıt fotoğrafını buraya bırak; tek tıkla örnek çizimle de hemen deneyebilirsin.',
  castSourceDigital: 'Dijital Çizim',
  castSourcePaper: 'Kâğıt Fotoğrafı',
  castSourceSample: 'Örnek Çizim',
  castNoPreview: 'Önizleme bulunamadı',
  castActorReadyStamp: 'Çizim hazır · STRATA 2.5D bağlantısı bekleniyor',
  castOpenStudioBtn: 'Stüdyoda Aç',
  castRenameAria: 'Oyuncu adını düzenle',
  castRenameInputAria: 'Oyuncu adı',
  castRenamePlaceholder: 'Oyuncu adı gir…',
  castRenameSaveAria: 'Yeni adı kaydet',
  castRenameCancelAria: 'Ad düzenlemeyi iptal et',
  castDeleteBtn: 'Sil',
  castDeleteConfirmPrompt: 'Bu oyuncu silinsin mi?',
  castDeleteConfirmBtn: 'Kalıcı Sil',
  castDeleteCancelBtn: 'Vazgeç',
  castDeletedToast: '{name} Kadromdan kaldırıldı.',
  castRenamedToast: 'Oyuncu adı güncellendi.',
  castBackupEmptyToast: 'İndirilecek kayıtlı oyuncu bulunmuyor.',
  castBackupExportedOneToast: '{count} oyuncu .inktrope.zip yedeğine indirildi.',
  castBackupExportedManyToast: '{count} oyuncu .inktrope.zip yedeğine indirildi.',
  castBackupImportedOneToast: '{count} oyuncu yedekten Kadroma eklendi.',
  castBackupImportedManyToast: '{count} oyuncu yedekten Kadroma eklendi.',

  // Cast Share Action
  castShareBtn: 'Paylaş',
  castShareBusy: 'Link hazırlanıyor…',
  castShareErr: 'Paylaşım linki oluşturulamadı. Tekrar dene.',

  // Studio (Surface 3)
  studioBackToCastBtn: 'Kadroma Dön',
  studioBackToHomeBtn: 'Vitrine Dön',
  studioMissingTitle: 'Bu oyuncu bulunamadı',
  studioMissingDesc:
    'Bu bağlantıdaki oyuncu cihazında kayıtlı değil veya kaldırılmış olabilir. Diğer oyuncuların güvende.',
  studioTabsAria: 'Oyuncu stüdyosu sekmeleri',
  studioTabSheet: 'Karakter Sayfası',
  studioTabXRay: 'Canlı Oyuncu & X-Ray',
  studioTabScene: 'Sahne & Yönet',
  studioReadySlotHint: 'STRATA 2.5D motor bağlantısına hazır',

  // Studio Tab 1 — Character Sheet
  sheetOriginalTitle: 'Orijinal Çizimin',
  sheetOriginalSub: 'Ön duruşa tek bir AI pikseli dokunmaz.',
  sheetAnglesHeading: 'Karakter Açıları',
  sheetAngleFront: 'Ön',
  sheetAngleThreeQuarterLeft: '3/4 Sol',
  sheetAngleThreeQuarterRight: '3/4 Sağ',
  sheetAngleProfile90: '90° Profil',
  sheetAngleBack180: '180° Arka',
  sheetExpressionsHeading: 'Yüz İfadeleri',
  sheetExprBlink: 'Göz Kırpma',
  sheetExprTalk: 'Konuşma',
  sheetExprMouthO: 'O Harfi',
  sheetExprMouthClosed: 'Kapalı Ağız',
  sheetShareBtn: 'Karakter Sayfasını Paylaş',
  sheetShareCreating: 'Paylaşım linki hazırlanıyor…',
  sheetShareReadyLabel: 'Paylaşım linki hazır',
  sheetShareOfflineNote:
    'Çevrimdışı olduğun için doğrudan açılan yedek paylaşım linki oluşturuldu.',
  sheetShareCopyBtn: 'Linki Kopyala',
  sheetShareCopiedBtn: 'Kopyalandı',
  shareCopyManualHint:
    'Otomatik kopyalama bu tarayıcıda kullanılamıyor. Bağlantıyı yukarıdan seçip kopyalayabilirsin.',
  sheetShareOpenBtn: 'Vitrini Aç',
  sheetShareErr: 'Paylaşım linki şu an oluşturulamadı. Lütfen tekrar dene.',

  // Studio Tab 2 — Live Actor & X-Ray
  xraySwitchLabel: 'X-Ray',
  xrayStageHintOff:
    'Çizimin orijinal haliyle burada duruyor. Planlanan katman yuvalarını görmek için X-Ray düğmesini aç.',
  xrayStageHintOn:
    'Bu görünüm yalnızca STRATA 2.5D motoru bağlandığında dolacak şeffaf katman yuvalarını özetler.',
  xrayLayersHeading: 'Şeffaf Katman Yuvaları',
  xrayLayerRequiredTag: 'Zorunlu',
  xrayLayerOptionalTag: 'İsteğe bağlı',
  xrayLayerBackHair: 'Arka Saç',
  xrayLayerLeftLeg: 'Sol Bacak',
  xrayLayerRightLeg: 'Sağ Bacak',
  xrayLayerTorso: 'Gövde',
  xrayLayerLeftArm: 'Sol Kol',
  xrayLayerRightArm: 'Sağ Kol',
  xrayLayerHead: 'Baş',
  xrayLayerHeldProp: 'Elindeki Nesne',
  xrayEyeTrackTitle: 'Göz Takibi Yuvası',
  xrayEyeTrackDesc:
    'Oyuncunun bakışları sahnedeki hedefi doğal olarak takip eder.',

  // Studio Tab 3 — Scene & Director (%0 AI)
  sceneMotionHeading: 'Hazır Hareket',
  scenePresetWave: 'El Salla',
  scenePresetWalk: 'Yürü',
  scenePresetTurn360: '360° Dön',
  scenePresetIdle: 'Sakin Duruş',
  sceneSpeechHeading: 'Ses ve Metin Dudak Uyumu',
  sceneSpeechDraftNote:
    'Seçimlerin bu oyuncunun yerel taslağına anında kaydedilir.',
  sceneSpeechModeText: 'Metin Yaz',
  sceneSpeechModeAudio: 'Ses Dosyası Ekle',
  sceneSpeechTextLabel: 'Oyuncunun söyleyeceği metin',
  sceneSpeechTextPlaceholder: 'ör. Merhaba, yeni çizgi filmime hoş geldin!',
  sceneSpeechUploadAudioBtn: 'Ses Dosyası Seç',
  sceneSpeechAudioAttached: 'Ses taslağı kaydedildi',
  sceneSpeechAudioDurationFmt: 'Ses taslağı kaydedildi ({duration})',
  sceneSpeechRemoveAudioBtn: 'Sesi Kaldır',
  sceneSpeechAudioSavedToast: 'Ses dosyası sahne taslağına eklendi.',
  sceneEyeHeading: 'Göz Kırpma ve Göz Takibi',
  sceneAutoBlinkLabel: 'Doğal Göz Kırpma',
  sceneEyeFollowLabel: 'Göz Takibi',
  sceneGazePadAria: 'Bakış yönü hedef alanı',
  sceneGazePadHint:
    'Bakış noktasını seçmek için alana dokun veya aşağıdaki yön düğmelerini kullan.',
  sceneGazeDirUp: 'Yukarı',
  sceneGazeDirLeft: 'Sol',
  sceneGazeDirCenter: 'Merkez',
  sceneGazeDirRight: 'Sağ',
  sceneGazeDirDown: 'Aşağı',
  sceneGazeOffHint: 'Göz takibi kapalı; oyuncu sahnede serbestçe karşıya bakar.',
  sceneTimelineHeading: 'Sade Zaman Şeridi',
  sceneDurationLabel: 'Taslak Süresi',
  sceneDurationSecFmt: '{sec} sn',
  sceneExportHeading: 'Çıktı Aksiyonları',
  sceneExportMp4Btn: 'MP4 Video',
  sceneExportTransparentBtn: 'Şeffaf Arka Planlı Video',
  sceneExportLinkBtn: 'İnteraktif Oyuncu Linki',
  sceneExportEnginePendingNotice:
    'STRATA 2.5D motoru bağlandığında dışa aktarım açılacak.',
  sceneExportEngineReadyHint:
    'Motor bağlı; sahne taslağın dışa aktarıma hazır.',

  // Share Showcase (Surface 4 — /s/:id)
  shareLoadingTitle: 'Paylaşım vitrini yükleniyor…',
  shareLoadingDesc: 'Oyuncu önizlemesi güvenli şekilde açılıyor.',
  shareNotFoundTitle: 'Bu paylaşım bağlantısı bulunamadı',
  shareNotFoundDesc:
    'Bağlantı süresi dolmuş veya kaldırılmış olabilir. Kendi çiziminle hemen yeni bir oyuncu hazırlayabilirsin.',
  shareInvalidTitle: 'Geçersiz paylaşım bağlantısı',
  shareInvalidDesc:
    'Bağlantı eksik veya bozulmuş görünüyor. Vitrine dönüp kendi çizimini bırakabilirsin.',
  shareErrorTitle: 'Vitrin şu an açılamadı',
  shareErrorDesc:
    'Bağlantını kontrol edip biraz sonra tekrar deneyebilirsin.',
  shareRetryBtn: 'Tekrar Dene',
  shareBackHomeBtn: 'Vitrine Dön',
  shareCompareTabsAria: 'Karşılaştırma görünümü seç',
  shareCompareOriginalLabel: 'Orijinal Çizim',
  shareCompareSheetTab: 'Karakter Sayfası',
  shareCompareXRayTab: 'X-Ray İskelet',
  shareCompareSceneTab: 'Canlı Sahne',
  shareCompareSliderAria: 'Orijinal çizim ile yuva görünümü karşılaştırma kaydırıcısı',
  shareCompareDragHint: 'Karşılaştırmak için çubuğu sağa veya sola kaydır.',
  shareLegacyNotice:
    'Bu eski sürüm paylaşım bağlantısı güncel vitrin düzeniyle açıldı.',
  shareScenePresetLabel: 'Seçili hareket taslağı',
  shareSpeechDraftLabel: 'Kayıtlı söz taslağı',
  sharePrimaryCta: 'Kendi çizimini canlandır →',

  // Footer
  footerPrivacyBtn: 'Gizlilik & KVKK',
  footerTermsBtn: 'Koşullar',
  footerStorageBtn: 'Yerel Depo',

  // Top-flow Update Banner
  swUpdateReadyToast: 'Inktrope yeni iyileştirmelerle güncellendi.',
  swUpdateReloadBtn: 'Şimdi Yenile',
  swUpdateDismissAria: 'Güncelleme uyarısını kapat',

  // Legal, Privacy (KVKK), Terms & Local Storage
  legalModalTitle: 'Gizlilik, Koşullar & Yerel Depo',
  legalTabPrivacy: 'Gizlilik & KVKK',
  legalTabTerms: 'Koşullar & Telif',
  legalTabStorage: 'Yerel Depo & Temizle',
  legalZeroCloudBadge: 'İsteğe bağlı özel kasa · Sıfır reklam · Sıfır takip',
  legalPrivacyIntro:
    'Inktrope reklam göstermez, üçüncü taraf takipçi kullanmaz ve varsayılan olarak yalnızca senin cihazında çalışır. İstersen oyuncularını kaybetmemek için isteğe bağlı bulut kasasıyla cihazlar arası eşitleyebilirsin.',
  legalPrivacyPoint1Title: '1. Misafir modu yalnızca cihazında, üyelik isteğe bağlı',
  legalPrivacyPoint1Body:
    'Giriş yapmadan eklediğin tüm çizimler ve oyuncular yalnızca kendi tarayıcı yerel deposunda kalır. İsteğe bağlı olarak Google veya e-posta ile giriş yaptığında kayıtların yalnızca sana özel izole bulut kasanda saklanır; çıkış yaptığında bu cihazdaki hesap kopyası temizlenir.',
  legalPrivacyPoint2Title: '2. Kamera ve mikrofon yalnızca senin izninle',
  legalPrivacyPoint2Body:
    'Kâğıt fotoğrafı kamerası veya ses kaydı mikrofonu yalnızca sen izin verdiğinde açılır ve sadece cihazında işlenir; arka planda kayıt yapılmaz.',
  legalPrivacyPoint3Title: '3. Reklam ve takip çerezi yok',
  legalPrivacyPoint3Body:
    'Reklam, analiz veya üçüncü taraf takip çerezi kullanılmaz; yazı tipleri bile uygulama içinden yerel sunulur. Yalnızca giriş yaptığında zorunlu oturum çerezi kullanılır ve hesabını tek tıkla kalıcı olarak silebilirsin.',
  legalPrivacyPoint4Title: '4. Genç sanatçılar için güvenli alan',
  legalPrivacyPoint4Body:
    'Herkese açık galeri, yorum, sohbet veya reklam bulunmadığından ve üyelik zorunlu olmadığından genç sanatçılar ve sınıflar için güvenlidir.',
  legalTermsTitle1: '1. Telif hakkı %100 sana aittir',
  legalTermsBody1:
    'Inktrope ile hazırladığın çizimler, karakter sayfaları, oyuncular ve çıktılar tamamen sana aittir; kişisel veya ticari olarak özgürce kullanabilirsin.',
  legalTermsTitle2: '2. Yerel saklama ve yedekleme',
  legalTermsBody2:
    'Oyuncuların cihazında saklanır. Tarayıcı geçmişini temizlersen veya cihazın saklama alanını boşaltırsa yerel kayıtlar etkilenebilir; önemli işlerini .inktrope.zip yedeği olarak indirmeni öneririz.',
  legalTermsTitle3: '3. Paylaşım linkleri',
  legalTermsBody3:
    'Oluşturduğun paylaşım linkleri bağlantıyı açan herkesin ilgili önizlemeyi görmesini sağlar. Paylaştığın içerikten yalnızca sen sorumlusun.',
  legalTermsTitle4: '4. Hizmet kapsamı',
  legalTermsBody4:
    'Inktrope mevcut haliyle sunulur. İletişim ve geri bildirim için: hello@inktrope.com',
  legalStorageUsageLabel: 'Tarayıcı yerel deposu kullanımı',
  legalStoragePersisted: 'Kalıcı koruma açık',
  legalStorageStandard: 'Standart tarayıcı alanı',
  legalStorageActorsCount: '{count} oyuncu',
  legalStorageSafariTip:
    'İpucu: Önemli oyuncularını .inktrope.zip yedeği olarak indirip güvenle saklayabilirsin.',
  legalClearAllTitle: 'Tüm yerel verileri temizle (KVKK Silme Hakkı)',
  legalClearAllDesc:
    'Bu işlem cihazındaki tüm oyuncuları, ses taslaklarını ve tercihleri kalıcı olarak siler.',
  legalClearAllBtn: 'Tüm Verileri Sil',
  legalClearAllConfirm: 'Emin misin? Kalıcı Sil',
  legalClearAllCancel: 'Vazgeç',
  legalCloseAria: 'Kapat',
  legalGuideLinkLabel: 'Kılavuz',

  // Optional Account & Isolated Cloud Vault
  acctSignIn: 'Giriş Yap',
  acctVaultBtnTitle:
    'İsteğe bağlı bulut kasa — Oyuncularını eşitlemek için Google veya e-posta ile giriş yap',
  acctDefaultMember: 'Üye',
  acctStatusSynced: 'Bulut kasası güncel',
  acctStatusSyncing: 'Eşitleniyor…',
  acctStatusLocal: 'Yerelde güvende',
  acctTitlePrivate: 'Özel Bulut Kasan',
  acctTitleOptional: 'İsteğe Bağlı Bulut Yedekleme',
  acctZeroAdsBadge: 'Her hesap izole · Kimse çizimlerini göremez',
  acctCloseAria: 'Kapat',
  acctGuestGuarantee:
    'Üyelik zorunlu değildir. Oyuncularını kaybetmemek ve telefon ya da bilgisayardan erişmek istersen ücretsiz bulut kasanı açabilirsin; tüm kayıtların yalnızca sana özeldir.',
  acctGoogleBtn: 'Google ile Devam Et',
  acctGooglePending: 'Kurulum bekliyor',
  acctOrEmail: 'veya e-posta ile',
  acctCreateFreeTab: 'Ücretsiz Üye Ol',
  acctDisplayName: 'Adın veya Sanatçı Adın',
  acctNamePlaceholder: 'ör. Deniz',
  acctEmailLabel: 'E-posta',
  acctEmailPlaceholder: 'ornek@eposta.com',
  acctPasswordLabel: 'Şifre (en az 8 karakter)',
  acctCreateSubmit: 'Ücretsiz Hesap Oluştur',
  acctSignInSubmit: 'Hesabıma Giriş Yap',
  acctErrEmailPass: 'Lütfen e-posta ve şifreni gir.',
  acctErrPassLen: 'Şifre en az 8 karakter olmalı.',
  acctErrActionFailed: 'İşlem tamamlanamadı. Lütfen tekrar dene.',
  acctErrDeleteFailed: 'Hesap silinemedi. Lütfen tekrar dene.',
  acctErrGoogleUnconfigured:
    'Google giriş bağlantısı henüz hazır değil. Aşağıdaki e-posta ve şifre ile hemen üye olabilirsin.',
  acctWelcomeToast: 'Hoş geldin {name}! Özel bulut kasan oluşturuldu.',
  acctSignedInToast: 'Giriş yapıldı: {name}',
  acctSyncedAt: 'Bulutta güncel · {time}',
  acctOfflineLocal: 'Çevrimdışı — yerelde güvende',
  acctActorsLabel: 'Bulut Oyuncuların',
  acctStorageLabel: 'Bulut Kullanımı',
  acctGuestFound: 'Bu cihazda misafir olarak eklediğin {count} oyuncu bulundu.',
  acctImportGuestBtn: '{count} Oyuncuyu Bulutuma Aktar',
  acctSyncNowBtn: 'Cihazlar Arası Şimdi Eşitle',
  acctSignOutBtn: 'Çıkış Yap (Bu Cihazdaki Kopyayı Temizle)',
  acctDeleteBtn: 'Hesabı ve tüm bulut verilerini kalıcı sil',
  acctDeleteWarn:
    'Bu işlem hesabını ve buluttaki tüm oyuncularını kalıcı olarak siler. Geri alınamaz.',
  acctDeleteConfirm: 'Evet, Kalıcı Sil',
  acctDeleteCancel: 'Vazgeç',

  // Honest Cloud Sync States
  cloudStatusSynced: 'Eşitlendi',
  cloudStatusSyncing: 'Eşitleniyor…',
  cloudStatusIdle: 'Hazır',
  cloudStatusOffline: 'Çevrimdışı',
  cloudStatusOfflinePending: 'İnternet bekleniyor',
  cloudStatusAuthExpired: 'Oturum süresi doldu',
  cloudStatusQuotaExceeded: 'Bulut alanı dolu',
  cloudStatusConflictRecovered: 'Çakışma güvenle kurtarıldı',
  cloudStatusError: 'Eşitleme hatası',
  cloudErrNetworkOffline:
    'İnternete ulaşılamadı. Çizimlerin bu cihazda güvende; bağlantı dönünce eşitlenecek.',
  cloudErrAuthExpired:
    'Oturumun süresi doldu. Bulut eşitlemeye devam etmek için tekrar giriş yap.',
  cloudErrQuotaExceeded:
    'Bulut alanı sınırına ulaşıldı. Eski oyuncuları kaldır veya .inktrope.zip yedeği indir.',
  cloudErrSessionMismatch:
    'Başka bir sekmede farklı bir hesaba geçildiği için bu işlem güvenlik amaçlı durduruldu.',
  cloudErrMissingBlob:
    'Bazı çizim görselleri hâlâ hazırlanmakta olduğu için eşitleme ertelendi.',
  cloudErrServerGeneric:
    'Bulut hizmeti şu an geçici olarak ulaşılamıyor. Kayıtların bu cihazda güvende.',
  cloudOfflineForkSuffix: '(Çevrimdışı Kopya)',
  cloudSignOutGuardTitle: 'Eşitlenmemiş Değişikliklerin Var',
  cloudSignOutGuardDesc:
    'Şimdi çıkış yaparsan henüz buluta aktarılmamış son değişiklikler bu cihazdan temizlenir. İstersen önce yedek indirebilirsin.',
  cloudSignOutDownloadAndStayBtn: 'Acil Yedek İndir (.inktrope.zip)',
  cloudSignOutRetrySyncBtn: 'Önce Buluta Eşitle',
  cloudSignOutForceDiscardBtn: 'Eşitlemeden Çıkış Yap',
  cloudSignOutCancelBtn: 'Oturumda Kal',
  cloudOAuthLinkTitle: 'Bu E-posta ile Kayıtlı Bir Hesap Var',
  cloudOAuthLinkDesc:
    'Bu e-posta adresinde zaten kayıtlı oyuncular bulunuyor. Google hesabını o hesaba bağlamak için şifreni gir veya yeni temiz bir kasa başlat.',
  cloudOAuthLinkPasswordPlaceholder: 'Mevcut hesap şifren',
  cloudOAuthLinkConfirmBtn: 'Şifreyi Doğrula ve Bağla',
  cloudOAuthClaimCleanBtn: 'Benim Hesabım Değil · Temiz Kasa Aç',
  cloudOAuthLinkExpired:
    'Doğrulama süresi doldu. Lütfen Google ile girişi yeniden başlat.',

  // Local Storage Health & Recovery
  storageMemoryFallbackTitle: 'Tarayıcı deposu geçici koruma modunda',
  storageMemoryFallbackDesc:
    'Cihaz depolama alanı dolu veya kısıtlı olduğu için yeni kayıtlar geçici bellekte tutuluyor. Çalışmanı kaybetmemek için hemen yedek indir.',
  storageQuotaExceededTitle: 'Tarayıcı yerel deposu doldu',
  storageQuotaExceededDesc:
    'Yeni kayıtları saklayacak alan kalmadı. Eski oyuncuları kaldırabilir veya .inktrope.zip yedeğini indirebilirsin.',
  storageQuarantineNotice:
    'Hasarlı {count} kayıt güvenli alana ayrıldı; diğer oyuncuların korundu.',
  storageDownloadBackupBtn: 'Acil Yedek İndir (.inktrope.zip)',
  storageRetrySaveBtn: 'Kaydetmeyi Tekrar Dene',
  storageQuarantineExportBtn: 'Ayrılan Kayıtları İndir',
  storageDismissBannerBtn: 'Kapat',
  storageRecoveredToast: 'Tarayıcı yerel deposu yeniden hazır; kayıtlar güvenle yazıldı.',
  storageCorruptRecoveredName: 'Kurtarılan Oyuncu',
  actorDefaultName: 'Oyuncu',

  // Error Boundaries & Offline Recovery
  errBoundaryTitle: 'Atölyede beklenmedik bir aksaklık oldu',
  errBoundaryDesc:
    'İyi haber: tüm çizimlerin ve oyuncuların cihazında güvenle kayıtlı. Vitrine dönerek veya sayfayı yenileyerek devam edebilirsin.',
  errBoundaryHome: 'Vitrine Dön',
  errBoundaryReload: 'Sayfayı Yenile',
  errModalTitle: 'Bu pencerede bir aksaklık oldu',
  errModalDesc:
    'Oyuncuların ve ayarların güvende. Pencereyi kapatıp tekrar deneyebilirsin.',
  errModalRetryBtn: 'Tekrar Dene',
  errModalCloseBtn: 'Pencereyi Kapat',
  errWorkspaceTitle: 'Bu görünüm geçici olarak durduruldu',
  errWorkspaceDesc:
    'Kayıtların güvende. Görünümü yeniden yükleyebilir veya Vitrine dönebilirsin.',
  errWorkspaceRetryBtn: 'Yeniden Yükle',
  errWorkspaceBackDeskBtn: 'Vitrine Dön',
  errChunkOfflineTitle: 'Bu bölüm çevrimdışı açılamadı',
  errChunkOfflineDesc:
    'İnternet bağlantını kontrol edip tekrar dene; kayıtlı oyuncuların bu cihazda güvende.',

  // Archive Validation
  archiveErrInvalidFormat:
    'Seçilen dosya geçerli bir Inktrope yedeği değil veya hasarlı.',
  archiveErrTooLarge: 'Yedek dosyası 250 MB güvenlik sınırını aşıyor.',
  archiveErrEntryTooLarge: 'Yedek içindeki tek bir dosya 32 MB sınırını aşıyor.',
  archiveErrTooManyEntries:
    'Yedek dosyasında çok fazla öğe olduğu için güvenlik amaçlı durduruldu.',
  archiveErrUnsafeContent:
    'Yedek dosyasında desteklenmeyen veya güvenli olmayan içerik bulundu.',

  // Media Intake, Microphone & Camera
  intakeErrEmptyFile: 'Seçilen dosya boş görünüyor.',
  intakeErrUnsupportedFormat:
    'Bu dosya biçimi desteklenmiyor. Lütfen PNG, JPEG veya WebP görseli ya da standart bir ses dosyası seç.',
  intakeErrUnsupportedBrand:
    'HEIC veya AVIF fotoğrafları doğrudan açılamıyor. Görseli PNG veya JPEG olarak kaydedip tekrar dene.',
  intakeErrFileTooLarge:
    'Dosya boyutu çok büyük. Lütfen daha küçük bir görsel veya ses dosyası seç.',
  intakeErrDimensionsExceeded:
    'Görsel boyutları 8192 piksel güvenlik sınırını aşıyor.',
  intakeErrUnsafeMarkup:
    'Vektör veya web sayfası dosyaları güvenlik nedeniyle kabul edilmiyor. Lütfen standart bir piksel görseli yükle.',
  intakeErrCorruptDecode: 'Dosya okunamadı veya hasarlı görünüyor.',
  intakeErrAudioTooLong: 'Ses kaydı izin verilen süre sınırını aşıyor.',
  intakeErrVideoInvalid:
    'Seçilen video dosyası okunamadı veya geçerli bir görüntü içermiyor.',
  micErrPermissionDenied:
    'Mikrofon izni verilmedi. Tarayıcı adres çubuğundan izin verebilirsin.',
  micErrNotFound: 'Bu cihazda kullanılabilir bir mikrofon bulunamadı.',
  micErrBusy: 'Mikrofon şu an başka bir uygulama tarafından kullanılıyor.',
  camErrPermissionDenied:
    'Kamera izni verilmedi. Tarayıcı ayarlarından kamera iznini açabilirsin.',
  camErrNotFound:
    'Bu cihazda kamera bulunamadı; bunun yerine fotoğraf yükleyebilirsin.',
  camErrBusy: 'Kamera şu an başka bir sekme veya uygulamada kullanılıyor.',
} as const;

export type TranslationKey = keyof typeof TR;

const EN: Record<TranslationKey, string> = {
  // Brand, Navigation & Global Shell
  brandTagline: 'Keep your line. Leave the life to us.',
  navMainAria: 'Main navigation',
  navHomeAria: 'Return to Inktrope Showcase',
  navShowcase: 'Showcase',
  navCast: 'My Cast',
  themeToCinemaLabel: 'Dark Studio',
  themeToPaperLabel: 'Light Table',
  themeToggleToCinemaAria: 'Switch to Dark Cinema Lightbox theme',
  themeToggleToPaperAria: 'Switch to Light Paper Atelier theme',
  localeToggleAria: 'Switch language to Turkish',
  toastDismissAria: 'Dismiss notice',
  shellStatusBadge: 'STRATA 2.5D · Awaiting connection',

  // Showcase (Surface 1)
  showcaseStampOriginal: '100% Your Line',
  showcaseStampZeroAi: '0% AI Stage',
  showcaseHeroLead:
    'Drop a single drawing; prepare your character sheet, motion skeleton, and live stage without distorting your line.',
  showcaseGoToCastOne: 'Go to My Cast ({count} actor)',
  showcaseGoToCastMany: 'Go to My Cast ({count} actors)',
  showcaseEngineReadyBadge: 'STRATA 2.5D · Connected',
  showcaseEngineDegradedBadge: 'STRATA 2.5D · Temporarily unavailable',
  showcaseCompareTitle: 'Why Inktrope?',
  showcaseCompareAiTitle: 'AI Video',
  showcaseCompareAiDesc: 'Melted lines, drifting face, repeat fees',
  showcaseCompareClassicTitle: 'Classic Setup',
  showcaseCompareClassicDesc: 'Days of manual layer and joint setup',
  showcaseCompareInktropeTitle: 'Inktrope STRATA 2.5D',
  showcaseCompareInktropeDesc: 'One-time prep, unlimited 0% AI staging',

  // Hero X-Ray Sample Stage
  heroXRaySampleStamp: 'Sample Showcase · STRATA 2.5D Preview',
  heroXRayModeDrawing: '01 Drawing',
  heroXRayModeSheet: '02 Sheet',
  heroXRayModeXRay: '03 X-Ray',
  heroXRayModeStage: '04 0% AI',
  heroXRayModesAria: 'Select sample showcase mode',
  heroXRaySliderAria: 'X-Ray scan curtain — drag to compare',
  heroXRayLegendCage: 'Volume Cage',
  heroXRayLegendSkeleton: 'Motion Skeleton',
  heroXRayLegendGrid: 'Flexible Surface Grid',
  heroXRayLegendEye: 'Eye Tracking',
  heroXRayStagePlayBtn: 'Wave Preview',
  heroXRayStageIdleBtn: 'Idle Pose',
  heroXRaySheetPlaceholderNote:
    'Extra angles and expressions generate when STRATA 2.5D connects.',
  heroXRayDropOverlay: 'Drop your drawing onto the stage',

  // Drawing Dropzone
  dropzoneHeading: 'Drop Your Drawing',
  dropzoneSub:
    'Drag and drop PNG, JPEG, or WebP, or snap a paper photo. Your drawing stays safely saved on this device.',
  dropzonePickFileBtn: 'Choose Drawing',
  dropzoneTakePhotoBtn: 'Paper Photo',
  dropzoneTrySampleBtn: 'Open Horned Baron',
  dropzoneValidating: 'Validating drawing…',
  dropzoneCameraOpen: 'Opening camera…',
  dropzoneCameraCaptureBtn: 'Capture Photo',
  dropzoneCameraCancelBtn: 'Close Camera',
  dropzoneCameraHint: 'Place your drawing inside the frame under even light.',
  dropzoneCameraPreviewAria: 'Paper photo camera preview',
  dropzoneDragActive: 'Release to validate and add to My Cast',
  dropzoneSampleLoadErr:
    'Could not load the sample drawing. Check your connection and try again.',
  dropzoneErrSaveFailed:
    'Could not save your drawing right now. Please try again.',
  dropzonePaperPhotoDefaultName: 'Paper Drawing',
  dropzoneErrorDismissAria: 'Dismiss error message',
  dropzoneAddedToast: 'Added {name} to My Cast.',

  // Cast Roster & Actor Cards (Surface 2)
  castTitle: 'My Cast',
  castSubtitle: 'Actors saved in your personal animation studio.',
  castCountEmpty: 'No actors yet',
  castCountOne: '{count} actor',
  castCountMany: '{count} actors',
  castAddDrawingBtn: 'Add New Drawing',
  castHideDropzoneBtn: 'Close Panel',
  castSyncCloudBtn: 'Sync with Cloud',
  castExportBackupBtn: 'Download Backup (.inktrope.zip)',
  castImportBackupBtn: 'Import Backup (.inktrope.zip)',
  castEmptyTitle: 'Invite your first actor',
  castEmptyDesc:
    'Drop a digital drawing or paper photo here, or try the sample drawing in one click.',
  castSourceDigital: 'Digital Drawing',
  castSourcePaper: 'Paper Photo',
  castSourceSample: 'Sample Drawing',
  castNoPreview: 'Preview unavailable',
  castActorReadyStamp: 'Drawing ready · Awaiting STRATA 2.5D',
  castOpenStudioBtn: 'Open in Studio',
  castRenameAria: 'Rename actor',
  castRenameInputAria: 'Actor name',
  castRenamePlaceholder: 'Enter actor name…',
  castRenameSaveAria: 'Save new name',
  castRenameCancelAria: 'Cancel renaming',
  castDeleteBtn: 'Delete',
  castDeleteConfirmPrompt: 'Delete this actor?',
  castDeleteConfirmBtn: 'Delete Permanently',
  castDeleteCancelBtn: 'Cancel',
  castDeletedToast: 'Removed {name} from My Cast.',
  castRenamedToast: 'Actor name updated.',
  castBackupEmptyToast: 'No saved actors to back up yet.',
  castBackupExportedOneToast: 'Exported {count} actor to .inktrope.zip.',
  castBackupExportedManyToast: 'Exported {count} actors to .inktrope.zip.',
  castBackupImportedOneToast: 'Imported {count} actor from backup.',
  castBackupImportedManyToast: 'Imported {count} actors from backup.',

  // Cast Share Action
  castShareBtn: 'Share',
  castShareBusy: 'Preparing link…',
  castShareErr: 'Could not create share link. Please try again.',

  // Studio (Surface 3)
  studioBackToCastBtn: 'Back to My Cast',
  studioBackToHomeBtn: 'Back to Showcase',
  studioMissingTitle: 'Actor not found',
  studioMissingDesc:
    'The actor at this link is not saved on this device or may have been removed. Your other actors remain safe.',
  studioTabsAria: 'Actor studio tabs',
  studioTabSheet: 'Character Sheet',
  studioTabXRay: 'Live Actor & X-Ray',
  studioTabScene: 'Scene & Director',
  studioReadySlotHint: 'Ready for STRATA 2.5D engine connection',

  // Studio Tab 1 — Character Sheet
  sheetOriginalTitle: 'Your Original Drawing',
  sheetOriginalSub: 'Zero AI pixels touch the front pose.',
  sheetAnglesHeading: 'Character Angles',
  sheetAngleFront: 'Front',
  sheetAngleThreeQuarterLeft: '3/4 Left',
  sheetAngleThreeQuarterRight: '3/4 Right',
  sheetAngleProfile90: '90° Profile',
  sheetAngleBack180: '180° Back',
  sheetExpressionsHeading: 'Facial Expressions',
  sheetExprBlink: 'Blink',
  sheetExprTalk: 'Talk',
  sheetExprMouthO: 'O Shape',
  sheetExprMouthClosed: 'Closed Mouth',
  sheetShareBtn: 'Share Character Sheet',
  sheetShareCreating: 'Preparing share link…',
  sheetShareReadyLabel: 'Share link ready',
  sheetShareOfflineNote:
    'Because you are offline, a direct backup share link was created.',
  sheetShareCopyBtn: 'Copy Link',
  sheetShareCopiedBtn: 'Copied',
  shareCopyManualHint:
    'Automatic copying is unavailable in this browser. You can select and copy the link above.',
  sheetShareOpenBtn: 'Open Showcase',
  sheetShareErr: 'Could not create a share link right now. Please try again.',

  // Studio Tab 2 — Live Actor & X-Ray
  xraySwitchLabel: 'X-Ray',
  xrayStageHintOff:
    'Your original drawing rests here untouched. Toggle X-Ray to inspect the planned layer slots.',
  xrayStageHintOn:
    'This view summarizes the transparent layer slots that populate once the STRATA 2.5D engine connects.',
  xrayLayersHeading: 'Transparent Layer Slots',
  xrayLayerRequiredTag: 'Required',
  xrayLayerOptionalTag: 'Optional',
  xrayLayerBackHair: 'Back Hair',
  xrayLayerLeftLeg: 'Left Leg',
  xrayLayerRightLeg: 'Right Leg',
  xrayLayerTorso: 'Torso',
  xrayLayerLeftArm: 'Left Arm',
  xrayLayerRightArm: 'Right Arm',
  xrayLayerHead: 'Head',
  xrayLayerHeldProp: 'Held Prop',
  xrayEyeTrackTitle: 'Eye Tracking Slot',
  xrayEyeTrackDesc:
    'The actor naturally follows the target point on stage.',

  // Studio Tab 3 — Scene & Director (0% AI)
  sceneMotionHeading: 'Motion Preset',
  scenePresetWave: 'Wave',
  scenePresetWalk: 'Walk',
  scenePresetTurn360: 'Turn 360°',
  scenePresetIdle: 'Idle',
  sceneSpeechHeading: 'Voice and Text Lip-Sync',
  sceneSpeechDraftNote:
    'Your selections save directly to this actor’s local draft.',
  sceneSpeechModeText: 'Type Text',
  sceneSpeechModeAudio: 'Upload Audio',
  sceneSpeechTextLabel: 'Line for your actor to speak',
  sceneSpeechTextPlaceholder: 'e.g. Hello, welcome to my new cartoon!',
  sceneSpeechUploadAudioBtn: 'Choose Audio File',
  sceneSpeechAudioAttached: 'Audio draft saved',
  sceneSpeechAudioDurationFmt: 'Audio draft saved ({duration})',
  sceneSpeechRemoveAudioBtn: 'Remove Audio',
  sceneSpeechAudioSavedToast: 'Audio file saved to scene draft.',
  sceneEyeHeading: 'Auto-Blink and Eye Tracking',
  sceneAutoBlinkLabel: 'Natural Blinking',
  sceneEyeFollowLabel: 'Eye Tracking',
  sceneGazePadAria: 'Gaze target area',
  sceneGazePadHint:
    'Tap inside the frame or pick a direction button below to set where the eyes look.',
  sceneGazeDirUp: 'Up',
  sceneGazeDirLeft: 'Left',
  sceneGazeDirCenter: 'Center',
  sceneGazeDirRight: 'Right',
  sceneGazeDirDown: 'Down',
  sceneGazeOffHint: 'Eye tracking is off; the actor looks straight ahead naturally.',
  sceneTimelineHeading: 'Simple Timeline',
  sceneDurationLabel: 'Draft Duration',
  sceneDurationSecFmt: '{sec} s',
  sceneExportHeading: 'Export Actions',
  sceneExportMp4Btn: 'MP4 Video',
  sceneExportTransparentBtn: 'Transparent Video',
  sceneExportLinkBtn: 'Interactive Player Link',
  sceneExportEnginePendingNotice:
    'Exports will unlock once the STRATA 2.5D engine connects.',
  sceneExportEngineReadyHint:
    'Engine connected; your scene draft is ready to export.',

  // Share Showcase (Surface 4 — /s/:id)
  shareLoadingTitle: 'Loading showcase…',
  shareLoadingDesc: 'Opening the shared actor preview safely.',
  shareNotFoundTitle: 'Share link not found',
  shareNotFoundDesc:
    'This link may have expired or been removed. You can prepare a new actor from your own drawing right now.',
  shareInvalidTitle: 'Invalid share link',
  shareInvalidDesc:
    'This link looks incomplete or damaged. Return to the showcase to drop your own drawing.',
  shareErrorTitle: 'Could not open showcase right now',
  shareErrorDesc:
    'Check your connection and try again in a moment.',
  shareRetryBtn: 'Try Again',
  shareBackHomeBtn: 'Back to Showcase',
  shareCompareTabsAria: 'Choose comparison view',
  shareCompareOriginalLabel: 'Original Drawing',
  shareCompareSheetTab: 'Character Sheet',
  shareCompareXRayTab: 'X-Ray Skeleton',
  shareCompareSceneTab: 'Live Stage',
  shareCompareSliderAria: 'Comparison slider between original drawing and slot view',
  shareCompareDragHint: 'Drag the handle left or right to compare.',
  shareLegacyNotice:
    'This earlier share link opened inside the updated showcase layout.',
  shareScenePresetLabel: 'Selected motion draft',
  shareSpeechDraftLabel: 'Saved line draft',
  sharePrimaryCta: 'Animate your own drawing →',

  // Footer
  footerPrivacyBtn: 'Privacy & Data',
  footerTermsBtn: 'Terms',
  footerStorageBtn: 'Local Storage',

  // Top-flow Update Banner
  swUpdateReadyToast: 'Inktrope has been updated with the latest improvements.',
  swUpdateReloadBtn: 'Refresh Now',
  swUpdateDismissAria: 'Dismiss update banner',

  // Legal, Privacy, Terms & Local Storage
  legalModalTitle: 'Privacy, Terms & Local Storage',
  legalTabPrivacy: 'Privacy & Data',
  legalTabTerms: 'Terms & Rights',
  legalTabStorage: 'Local Storage & Clear',
  legalZeroCloudBadge: 'Optional private vault · Zero ads · Zero tracking',
  legalPrivacyIntro:
    'Inktrope shows no ads, uses no third-party trackers, and runs on your device by default. If you choose, you can sync your actors across devices with an optional private cloud vault.',
  legalPrivacyPoint1Title: '1. Guest mode stays on your device; accounts are optional',
  legalPrivacyPoint1Body:
    'Drawings and actors added without signing in remain strictly in your local browser storage. If you choose to sign in with Google or email, your records stay inside an isolated cloud vault private to your account, and signing out clears that copy from this device.',
  legalPrivacyPoint2Title: '2. Camera and microphone only with your permission',
  legalPrivacyPoint2Body:
    'The paper-photo camera and voice microphone open only when you grant permission and are processed on your device; nothing records in the background.',
  legalPrivacyPoint3Title: '3. No ads and no tracking cookies',
  legalPrivacyPoint3Body:
    'No advertising, analytics, or third-party tracking cookies are used, and even fonts are served locally. Only a required sign-in cookie is used when you log in, and you can permanently delete your account in one step.',
  legalPrivacyPoint4Title: '4. Safe space for young artists',
  legalPrivacyPoint4Body:
    'With no public gallery, comments, chat, or ads—and optional sign-in—Inktrope stays safe for young artists and classrooms.',
  legalTermsTitle1: '1. You own 100% of your artwork',
  legalTermsBody1:
    'Drawings, character sheets, actors, and exports you create with Inktrope belong completely to you for personal or commercial use.',
  legalTermsTitle2: '2. Local storage and backups',
  legalTermsBody2:
    'Your actors are stored on this device. Clearing browser history or device storage can remove local records, so we recommend saving backups as .inktrope.zip files.',
  legalTermsTitle3: '3. Share links',
  legalTermsBody3:
    'Share links allow anyone with the link to view that showcase preview. You remain responsible for the content you share.',
  legalTermsTitle4: '4. Service scope',
  legalTermsBody4:
    'Inktrope is provided as-is. For contact and feedback: hello@inktrope.com',
  legalStorageUsageLabel: 'Local browser storage usage',
  legalStoragePersisted: 'Persistent protection active',
  legalStorageStandard: 'Standard browser space',
  legalStorageActorsCount: '{count} actors',
  legalStorageSafariTip:
    'Tip: You can download important actors as an .inktrope.zip backup to keep them safe.',
  legalClearAllTitle: 'Clear all local data (Privacy Erasure)',
  legalClearAllDesc:
    'This permanently removes all actors, audio drafts, and preferences from this device.',
  legalClearAllBtn: 'Delete All Data',
  legalClearAllConfirm: 'Are you sure? Delete Permanently',
  legalClearAllCancel: 'Cancel',
  legalCloseAria: 'Close',
  legalGuideLinkLabel: 'Guide',

  // Optional Account & Isolated Cloud Vault
  acctSignIn: 'Sign In',
  acctVaultBtnTitle:
    'Optional cloud vault — Sign in with Google or email to sync your actors',
  acctDefaultMember: 'Member',
  acctStatusSynced: 'Cloud vault up to date',
  acctStatusSyncing: 'Syncing…',
  acctStatusLocal: 'Safe on this device',
  acctTitlePrivate: 'Your Private Cloud Vault',
  acctTitleOptional: 'Optional Cloud Backup',
  acctZeroAdsBadge: 'Isolated accounts · Nobody else can view your work',
  acctCloseAria: 'Close',
  acctGuestGuarantee:
    'An account is never required. Open a free cloud vault if you want to back up actors and access them across phone and desktop; every file remains private to you.',
  acctGoogleBtn: 'Continue with Google',
  acctGooglePending: 'Setup pending',
  acctOrEmail: 'or with email',
  acctCreateFreeTab: 'Create Free Account',
  acctDisplayName: 'Name or Artist Handle',
  acctNamePlaceholder: 'e.g. Deniz',
  acctEmailLabel: 'Email',
  acctEmailPlaceholder: 'you@example.com',
  acctPasswordLabel: 'Password (at least 8 characters)',
  acctCreateSubmit: 'Create Free Account',
  acctSignInSubmit: 'Sign In to My Vault',
  acctErrEmailPass: 'Please enter your email and password.',
  acctErrPassLen: 'Password must be at least 8 characters.',
  acctErrActionFailed: 'Could not complete that action. Please try again.',
  acctErrDeleteFailed: 'Could not delete the account. Please try again.',
  acctErrGoogleUnconfigured:
    'Google sign-in is not connected yet. You can create an account below with email and password.',
  acctWelcomeToast: 'Welcome, {name}! Your private cloud vault is ready.',
  acctSignedInToast: 'Signed in as {name}',
  acctSyncedAt: 'Synced · {time}',
  acctOfflineLocal: 'Offline — safe on this device',
  acctActorsLabel: 'Cloud Actors',
  acctStorageLabel: 'Cloud Storage',
  acctGuestFound: 'Found {count} guest actors saved on this device.',
  acctImportGuestBtn: 'Move {count} Actors to My Cloud',
  acctSyncNowBtn: 'Sync Across Devices Now',
  acctSignOutBtn: 'Sign Out (Clear Copy on This Device)',
  acctDeleteBtn: 'Permanently delete account and cloud data',
  acctDeleteWarn:
    'This permanently deletes your account and all actors in your cloud vault. This cannot be undone.',
  acctDeleteConfirm: 'Yes, Delete Permanently',
  acctDeleteCancel: 'Cancel',

  // Honest Cloud Sync States
  cloudStatusSynced: 'Synced',
  cloudStatusSyncing: 'Syncing…',
  cloudStatusIdle: 'Ready',
  cloudStatusOffline: 'Offline',
  cloudStatusOfflinePending: 'Waiting for connection',
  cloudStatusAuthExpired: 'Session expired',
  cloudStatusQuotaExceeded: 'Cloud storage full',
  cloudStatusConflictRecovered: 'Conflict safely recovered',
  cloudStatusError: 'Sync issue',
  cloudErrNetworkOffline:
    'Could not reach the internet. Your work stays safe on this device and will sync when reconnected.',
  cloudErrAuthExpired:
    'Your session has expired. Please sign in again to continue cloud syncing.',
  cloudErrQuotaExceeded:
    'Cloud storage limit reached. Remove older actors or download an .inktrope.zip backup.',
  cloudErrSessionMismatch:
    'This action was stopped for safety because another tab switched accounts.',
  cloudErrMissingBlob:
    'Cloud sync was postponed because some drawing images are still being prepared.',
  cloudErrServerGeneric:
    'Cloud service is temporarily unavailable. Your work stays safe on this device.',
  cloudOfflineForkSuffix: '(Offline Copy)',
  cloudSignOutGuardTitle: 'You Have Unsynced Changes',
  cloudSignOutGuardDesc:
    'Signing out now clears recent changes on this device that have not uploaded yet. You can download a backup first.',
  cloudSignOutDownloadAndStayBtn: 'Download Backup (.inktrope.zip)',
  cloudSignOutRetrySyncBtn: 'Sync to Cloud First',
  cloudSignOutForceDiscardBtn: 'Discard Unsynced & Sign Out',
  cloudSignOutCancelBtn: 'Stay Signed In',
  cloudOAuthLinkTitle: 'An Existing Account Uses This Email',
  cloudOAuthLinkDesc:
    'Actors already exist under this email. Enter your password to connect Google to that account, or start a clean vault.',
  cloudOAuthLinkPasswordPlaceholder: 'Your existing account password',
  cloudOAuthLinkConfirmBtn: 'Verify Password & Connect',
  cloudOAuthClaimCleanBtn: 'Not My Account · Start Clean Vault',
  cloudOAuthLinkExpired:
    'Verification timed out. Please start Google sign-in again.',

  // Local Storage Health & Recovery
  storageMemoryFallbackTitle: 'Local browser storage is in temporary protection mode',
  storageMemoryFallbackDesc:
    'Device storage is full or restricted, so new changes are held temporarily in memory. Download a backup now to keep your work safe.',
  storageQuotaExceededTitle: 'Local browser storage is full',
  storageQuotaExceededDesc:
    'There is no room left for new changes. Remove older actors or download an .inktrope.zip backup.',
  storageQuarantineNotice:
    '{count} damaged entries were moved to safe isolation; your other actors remain protected.',
  storageDownloadBackupBtn: 'Download Backup (.inktrope.zip)',
  storageRetrySaveBtn: 'Try Saving Again',
  storageQuarantineExportBtn: 'Download Isolated Entries',
  storageDismissBannerBtn: 'Close',
  storageRecoveredToast: 'Local browser storage is ready again; your work is saved.',
  storageCorruptRecoveredName: 'Recovered Actor',
  actorDefaultName: 'Actor',

  // Error Boundaries & Offline Recovery
  errBoundaryTitle: 'Something unexpected happened in the atelier',
  errBoundaryDesc:
    'Good news: your drawings and actors remain safely saved on this device. Return to Showcase or reload to continue.',
  errBoundaryHome: 'Return to Showcase',
  errBoundaryReload: 'Reload Page',
  errModalTitle: 'Something went wrong in this dialog',
  errModalDesc:
    'Your actors and settings are safe. Close or retry this dialog to keep working.',
  errModalRetryBtn: 'Try Again',
  errModalCloseBtn: 'Close Dialog',
  errWorkspaceTitle: 'This view paused unexpectedly',
  errWorkspaceDesc:
    'Your records are safe. Reload this view or return to Showcase.',
  errWorkspaceRetryBtn: 'Reload View',
  errWorkspaceBackDeskBtn: 'Return to Showcase',
  errChunkOfflineTitle: 'Could not open this section offline',
  errChunkOfflineDesc:
    'Check your internet connection and try again; your saved actors remain safe on this device.',

  // Archive Validation
  archiveErrInvalidFormat:
    'The selected file is not a valid Inktrope backup archive or is damaged.',
  archiveErrTooLarge: 'Backup archive exceeds the 250 MB safety limit.',
  archiveErrEntryTooLarge:
    'A single item inside the backup exceeds the 32 MB safety limit.',
  archiveErrTooManyEntries:
    'Backup archive contains too many items and was stopped for safety.',
  archiveErrUnsafeContent:
    'Unsupported or unsafe content was detected inside the backup archive.',

  // Media Intake, Microphone & Camera
  intakeErrEmptyFile: 'The selected file appears to be empty.',
  intakeErrUnsupportedFormat:
    'This file format is not supported. Please choose a PNG, JPEG, or WebP image, or a standard audio file.',
  intakeErrUnsupportedBrand:
    'HEIC or AVIF photos cannot be opened directly. Please save the image as PNG or JPEG and try again.',
  intakeErrFileTooLarge:
    'File size is too large. Please choose a smaller image or audio file.',
  intakeErrDimensionsExceeded:
    'Image dimensions exceed the 8192-pixel safety limit.',
  intakeErrUnsafeMarkup:
    'Vector or webpage files are blocked for safety. Please upload a standard pixel image.',
  intakeErrCorruptDecode: 'The file could not be read or appears damaged.',
  intakeErrAudioTooLong: 'Audio clip exceeds the allowed duration limit.',
  intakeErrVideoInvalid:
    'The selected video file could not be read or contains no valid picture track.',
  micErrPermissionDenied:
    'Microphone access was denied. You can allow microphone access from the browser address bar.',
  micErrNotFound: 'No microphone was found on this device.',
  micErrBusy: 'The microphone is currently in use by another app.',
  camErrPermissionDenied:
    'Camera access was denied. You can enable camera access in your browser settings.',
  camErrNotFound:
    'No camera was found on this device; you can upload a photo instead.',
  camErrBusy: 'The camera is currently busy in another tab or application.',
};

export const TRANSLATIONS: Record<StudioLocale, Record<TranslationKey, string>> = {
  tr: TR,
  en: EN,
};

let studioLocaleHook: (() => StudioLocale) | null = null;

export function registerStudioLocaleHook(hook: () => StudioLocale): void {
  studioLocaleHook = hook;
}

export function translate(locale: StudioLocale, key: TranslationKey): string {
  const dict = TRANSLATIONS[locale] ?? TR;
  return dict[key] ?? TR[key] ?? String(key);
}

export function translateFmt(
  locale: StudioLocale,
  key: TranslationKey,
  vars?: Record<string, string | number>
): string {
  let out = translate(locale, key);
  if (!vars) return out;
  for (const [k, v] of Object.entries(vars)) {
    out = out.split(`{${k}}`).join(String(v));
  }
  return out;
}

export function useT(): (key: TranslationKey) => string {
  const locale = studioLocaleHook ? studioLocaleHook() : 'tr';
  return (key: TranslationKey) => translate(locale, key);
}

export function useTFmt(): (
  key: TranslationKey,
  vars?: Record<string, string | number>
) => string {
  const locale = studioLocaleHook ? studioLocaleHook() : 'tr';
  return (key: TranslationKey, vars?: Record<string, string | number>) =>
    translateFmt(locale, key, vars);
}

export function applyDocumentLocale(locale: StudioLocale): void {
  if (typeof document === 'undefined') return;
  try {
    document.documentElement.lang = locale;
  } catch {
    // ignore restricted document environments
  }
}

export function toBcp47Locale(locale: StudioLocale): 'en-US' | 'tr-TR' {
  return locale === 'en' ? 'en-US' : 'tr-TR';
}

# SIRALAMA — K4 hipotez kartları (TUR 0 + TUR 1)

*hipotez-tasarimcisi · 2026-10-06 · kartlar koşumdan önce yazıldı (M1). Kapanmış kart yok (ilk tur).*
Arama kolu: **yalnız k=8**, dev_split (fold1–3 havuzu → sınıf başına 8 = 400 eğitim; iç-val fold4 = 400; fold5 kilitli).
Metrik: `val_acc_son_epoch` (test-seçimsiz). Seed = (alt küme s, eğitim tohumu s·1000) çifti; ebeveyn ve varyant eşleştirilmiş
(H00 "Seed tanımı"). Ebeveyn: tur 1'in bütün kartları için `H00-k8` (henüz TUT varyant yok).

## 1. Sıra ve gerekçe

Öncelik = E[Δ | TUT] × P(TUT) / maliyet (sa). Maliyet = Kaggle koşum saati (aşama 2 dahil üst sınır) + uygulama riski
(sa-eşdeğeri, yerelde harcanan geliştirme ve dumanda kırılma olasılığı). Bütün sayılar [T]; çıpalar kartlarda.

| Sıra | Kart | Değişken (tek) | Hedef | E[Δ\|TUT] | P(TUT) | Beklenen kazanç | Maliyet (sa) | Skor | Onay |
|---|---|---|---|---|---|---|---|---|---|
| 0 | **H00** | yok (taban ölçüm, k=4/8/16 × 3 seed) | MDE, k-eğrisi, Z5 tanısı | — | — | ön koşul | 1.17 (+0.60 önerilen P/E kolları) | — | Protokol kullanıcı kararıyla onaylı; P/E kolları bütçe kararı |
| 1 | **H01** | mixup 0 → 0.5 (yumuşak-hedefli CE ile) | Z1, Z2 | +2.0 | 0.30 | 0.60 | 0.67 + 0.10 | **0.78** | Gerekmez |
| 2 | **H02** | init: AST-P → EAT-base (AS-2M SSL + AS-2M denetimli) | tez değişkeni; Z1 | +3.0 | 0.25 | 0.75 | 0.67 + 0.35 | **0.74** | Protokol değişmez; **şef kod/ağırlık incelemesi zorunlu** (dış ağırlık + dış model kodu) |
| 3 | **H03** | freqm 24 → 48 | küçük veri düzenlileştirme; Z1 [T]; Z3-güvenli | +1.0 | 0.15 | 0.15 | 0.62 + 0 | **0.24** | Gerekmez |

**Neden bu sıra:**
- **H01 birinci:** En büyük hata kütlesini (Z1: post-hoc sürekli-gürültü kümesi hataların %34.6'sı; en çok karışan 10 çift
  %37.6) ve Z2'yi (hataların %100'ü > 0.9 güven) aynı anda hedefleyen, ESC-50'de sınıflar-arası karıştırmanın en büyük
  etkileri bildirdiği aile (BC learning +6…+7.4, zayıf tabanda). Uygulama tek satırlık bir çalışma-zamanı yaması ve
  ön-kayıtlı bir eşdeğerlik kapısı. Bu kart ayrıca bir **tekrarlanabilirlik bulgusu** taşıyor: AST kodunda CE + mixup > 0
  karışık örnekleri "dog" (indeks 0) olarak etiketliyor (`traintest.py:129`, `labels.long()` → tüm-sıfır → `argmax` = 0).
  Bu yüzden naif `--ayar mixup=0.5` yasak.
- **H02 ikinci (skor farkı küçük; tez değeri sırayı belirlemiyor ama aynı turda koşmasını zorunlu kılıyor):** Kazanç
  potansiyeli en yüksek kart bu. Aralığın üst yarısı yer tutucu MDE₃'ü aşıyor. Çıpa: SSL ile ek denetimli AudioSet
  ailesi, tam veride AST-P'den +1.8…+2.5 önde. Uygulama riski de en yüksek:
  - Adaptör gerekiyor.
  - EAT'in kendi tarifi (4000 güncelleme, lr 5e-5, warmup) ile AST-P tarifi (225 adım, lr 1e-5) arasında büyük fark var.

  Konu başlığının ikinci yarısı ("Self-Supervised Ön-eğitim") bu karta bağlı. Negatif sonuç da makalede bir satır olur.
  Bellek riski düşük: 257 belirteç, AST'de 602.
- **H03 üçüncü:** Kod gerektirmiyor ve değer rakibin kendi AudioSet/SC tariflerinden alındı. Ama taban zaten maskeli,
  beklenen etki marjinal (+0.3) ve MDE₅'in bile altında. Tez başlığının ilk yarısını ("SpecAugment") ucuza sınıyor.
  Kuyrukta **ilk koşar**, böylece tur 1 kuyruğunun akış sağlaması da olur.

**Koşum sırası (sıralamadan farklı):** Kuyruk A: H03 → H01. H01 önce yamalı + mixup=0 eşdeğerlik dumanını koşar, sonra
tam koşuma geçer. Kuyruk B: H02, ayrı tutulur. Adaptör dumanı İHLAL verirse kademeli kuyruk durur; ayrı kuyruk
sayesinde A etkilenmez. İki kuyruk aynı Kaggle oturumunda sırayla koşar, oturum kurulum yükü (~15–20 dk) bir kez ödenir.

## 2. Elenen / ertelenen adaylar

| Aday | Karar | Neden |
|---|---|---|
| (a′) timem 96 → küçük (Z3) | **Elendi** | Mekanizma doğru, ama tavan çok düşük. Kısa olay ve yüksek sessizlik gruplarındaki fazla hatanın tamamı giderilse toplam kazanç ≈ 0.18 + 0.10 puan (hata-analizi §3.1). k=8'de iki katına çıksa bile ≈ 0.5 puan, MDE'nin çok altında. Ana metrikle karar verilemez. Z3 grupları H03'te ikincil metrik olarak izleniyor |
| (a″) SpecAugment ×2 ölçek (freqm 48 + timem 192) | **H03 lehine elendi** | timem 192 (≈ 1.9 s) Z3'ü kötüleştirir ve iki mekanizma birbirine karışır. Frekans-yalnız artış tek parametre, rakibin kendi değeri (48) ve Z3-güvenli. timem ölçeklemesi yalnız H03 TUT alırsa ayrı kart olur |
| (c′) SSAST init | **Ertelendi** (H02 ablasyonu (a) tercih edilir) | Yalnız SSL init (denetimli AudioSet adımı yok). ESC-50 tam veride 88.8, AST-P'nin 6.8 puan altında; k=8'de beklenen yön güçlü negatif. Ağırlıklar Dropbox'ta; AST'nin Dropbox bağlantıları 2026-10-05'te kapalıydı. "SSL-only" satırı için EAT'in yalnız ön-eğitimli checkpoint'i aynı mimaride daha adil bir kıyas sağlar |
| (c″) BEATs init | **Yedek** | iter3+ AS2M en güçlü çıpa (98.1). Ama ağırlıklar OneDrive'da (Kaggle'dan erişim kırılgan), ön-uç ölçeği farklı ve model kodu ayrı. Yalnız H02 *uygulama* nedeniyle düşerse ayrı kart olur |
| (d) Adım-eşit çizelge (Z5) | **Tur 2'ye ertelendi, H00 tetikleyicisi T1'e bağlı** | Gerekçe güçlü: k=8'de lr-integrali tam verinin ≈ %26'sı. Ama k=8 kolu 95 ep, `lrscheduler_start` 19, `lrscheduler_step` 4 ve **26.7 dk/seed** demek. 3 seed 80 dk, aşama 2 ile 133 dk; bu K4 bütçesinin %35–60'ı. H00'ın ücretsiz epoch eğrisi kazanç payını zaten gösterecek. T1 tetiklenirse tur 2'nin 1. kartı olur. Ayrıca TUT alırsa sonraki bütün kartların ebeveyni olur ve her biri 4× pahalılaşır. Bu bütçe sonucu kullanıcıya bildirilir |
| (e) TTA (zaman kaydırma, logit ortalaması) | **K5 / son tura ertelendi** | A8 "son itme" ailesi, makale katkısı değil (kütüphane sıralama ilkesi). Beklenen etki +0.2…+0.8 [T]. Ağırlık kaydı gerektiriyor: `save_model=False` ve Y3b son epoch dışındaki model dosyalarını siliyor, yani ek çıkarım betiği lazım. Eğitimsiz olduğu için kazanan varyanta sonradan uygulanabilir |
| AST `noise=True` (yerleşik gürültü + ±10 kare kaydırma) | Tur 2+ adayı | Tek bayrak ama iki mekanizma; yorum karışır. Hedef zayıflık belirsiz |
| Label smoothing (A5; Z2) | Tur 2+ adayı | Kalibrasyonu hedefler, doğruluk etkisi küçük. Kayıp yaması gerekir. H01 Z2'yi zaten kısmen sınıyor |
| Seed ensemble (A9) | K5 | Tablo kapatıcı; rakibe de aynı hak verilmeli |

## 3. Bütçe (Kaggle oturum saati; hata-analizi §5.3 modeli `8.8 + E·(N·0.02374 + 7.26)` sn)

| Kalem | Süre | Hangi bütçe |
|---|---|---|
| H00 çekirdek (k=4/8/16 × 3 seed) | 70.1 dk | Tur 0 (≈ 1.2 sa, ayrı) |
| H00 P kolu (k=8 plasebo, 3 koşum) — **önerilir** | 21.4 dk | K4 (tur 0 oturumunda koşulursa kurulum yükü yok) |
| H00 E kolu (k=8 s3, s4) — **önerilir** | 14.3 dk | K4 (aşama 2'de ebeveyn hazır olur) |
| Tur 1 oturum kurulumu (+ EAT ağırlık indirme) | ~20–25 dk | K4 |
| H03 (duman + 3 seed) | ~23 dk | K4 |
| H01 (eşdeğerlik + mixup dumanı + 3 seed) | ~25 dk | K4 |
| H02 (duman + 3 seed, üst sınır) | ~23 dk | K4 |
| Aşama 2 (koşullu, kart başına +2 seed) | 0–44 dk | K4 |
| **K4 toplamı tur 1 sonunda** | **beklenen ≈ 2.2 sa, en kötü ≈ 2.9 sa** (P+E dahil; P+E olmadan beklenen ≈ 1.6 sa) | K4 ≈ 3–4 sa |

Tur 1 sonunda tur 2'ye ≈ 1–2 sa kalır. Bu, 25 epoch'luk 3 kart ya da tek bir adım-eşit kartı karşılar. Final rezervi
(11.7 sa, K5) bu tabloya girmez ve dokunulmaz.

## 4. Karar kuralları (kartlarda ön-kayıtlı; betikle kontrol edilebilir)
- **Aşama 1 (n=3):**
  - Δ̄ ≤ 0 → ÖLDÜR.
  - Eşik aşımı → İNCELE. Eşikler: H01 +5.0, H02 +7.0, H03 +3.0. Ayrıca mutlak değer: H01 ve H03 için val_acc ≥ 0.956, H02 için ≥ 0.960.
  - Δ̄ ≥ +0.5 ve p < 0.05 → TUT.
  - Bunların dışındaki durumlar → aşama 2 (s3, s4).
- **Aşama 2 (n=5):** Δ̄ ≥ +0.5 ve p < 0.05 → TUT; değilse ÖLDÜR.
- **MDE:** H00 Sonuç bölümünde güncellenir. Kartların üst tablosu değişmez.
  - P kolu koşulduysa: MDE₃ = 3.09·σ_d, MDE₅ = 1.66·σ_d.
  - P kolu koşulmadıysa: √2·σ_seed (muhafazakâr).
- **Durma kuralı (konu.md):** Ardışık 2 turda en iyi Δ < 0.5 puan ise → K5.
- **M3 notu:** H01 ve H03, rakibin kendi tarifinin değişiklikleridir. Kazanırlarsa makale karşılaştırmayı "varsayılan
  AST-P tarifine karşı, k-örnekli rejimde" diye yazar. Ayrı bir `baseline_tuned` kolu açılmaz, çünkü kazanan zaten
  AST-P'nin kendisidir. Arama bütçesi de (deneme × seed) beyan edilir.
- **Test kilidi:** Hiçbir kart fold5'i yüklemez, hiçbir seçim test fold'larına dayanmaz. Hata-analizi sayıları test
  fold'larından geldiği için yalnız hipotez hammaddesi olarak kullanıldı (Z1 kümesi post-hoc tanımlı ve iç-val'de yalnız
  betimsel olarak raporlanır).

## 5. Tur 2 için ön-kayıtlı yönlendirme (H00 ve tur 1 sonuçlarına göre; yeni kartlar o zaman yazılır)
- **T1 tetiklenirse:** adım-eşit çizelge kartı 1. sıraya geçer. Tur 1'de "yetersiz uyum" etiketiyle ÖLDÜR alan kart
  varsa (H01/H02), "b" kartı olarak adım-eşit ebeveyn üzerinde yeniden denenebilir.
- **H02 tarif-uyumsuzluğu etiketiyle düşerse:** "her init kendi tarifiyle" kartı (A12) yazılır. Bu bir protokol
  kartıdır → **KULLANICI ONAYI GEREKİR**.
- **H01 ve H03'ün ikisi de TUT alırsa:** birleşim kartı yazılabilir (açıkça "birleşim" olarak).
- **H02 TUT alırsa:** ablasyon (a), yani EAT'in yalnız SSL checkpoint'i tur 2'nin ilk kartı olur (tezin "SSL-only"
  satırı).
- **T3 (k=8 tabanı ≥ 0.94):** aramanın k=4'e taşınması önerilir → **KULLANICI ONAYI GEREKİR**.

---

# TUR 2 (eklendi; yukarıdaki §1–§5 değiştirilmedi)

*hipotez-tasarimcisi · 2026-10-06 · H04 ve H05 koşumdan önce yazıldı (M1). Bu bölüm eklendiği için `ONKAYIT.sha256`'daki
SIRALAMA satırı yenilenmeli; H04 ve H05 satırları eklenmeli (şef).*

**Kapsam (kullanıcı kararı):** (i) **kapanış işleri.** Bunlar yeni kart değil; mevcut kartların ön-kayıtlı aşamaları.
(ii) **İki yeni kart, H04 ve H05**; tur başına ≤ 3 kart sınırının içinde.
**Ebeveyn:** `H02` (TUT, aşama 1). Değerler 0.9458 ± 0.0029, n=3. Run'lar: `20261006-111700_H02_onucus_s0`,
`20261006-112156_H02_onucus_s1`, `20261006-112701_H02_s2`.
**Kapanmış kart:** henüz yok. H01 ve H03 YETERSİZ durumda, bu turda kapanıyor. Kart id'leri ardışık: H04, H05.
**Gerçek gürültü (tahlil-tur1 §1.2):** σ_d 1.13 puan → **MDE₃ 3.48 · MDE₅ 1.87 puan**.

## T2.1 Kapanış işleri: hangi ön-kayıtlı kurala bağlı (yeni kural konmadı)

| İş | Bağlı olduğu kural (kaynak) | Ebeveyn eşleşmesi | Ön-kayıtlı dallar | Maliyet (ölçülen) |
|---|---|---|---|---|
| **H01 s2** | `H01.md` "Öldürme kuralı" **aşama 1 (n=3)**: Δ̄ ≤ 0 → ÖLDÜR · Δ̄ > +5.0 veya seed ≥ 0.956 → İNCELE · Δ̄ ≥ +0.5 ve p < 0.05 → TUT · aksi → aşama 2 (n=5) | H00-k8 s2 `20261006-095334_H00-k8_s2` (aşama 2: s3 `…102245`, s4 `…103106`) | tahlil-tur1 §2.2: n=3'te Δ̄ > 0 için s2 farkı ≥ +2.5 puan gerekiyor, olasılık < %1 [kestirim]. **Beklenen: ÖLDÜR** | 509.7 s ≈ 8.5 dk |
| **H03 s2** | `H03.md` **aşama 1 (n=3)**: Δ̄ ≤ 0 → ÖLDÜR · Δ̄ > +3.0 veya seed ≥ 0.956 → İNCELE · Δ̄ ≥ +0.5 ve p < 0.05 → TUT · aksi → aşama 2. **Aşama 2 (n=5)**: Δ̄ ≥ +0.5 ve p < 0.05 → TUT, aksi ÖLDÜR | H00-k8 s2 (aşama 2: H00-k8 s3, s4, hazır) | tahlil-tur1 §2.3: s2 farkı ≤ −0.25 → Δ̄ ≤ 0 → ÖLDÜR. Δ̄ > 0 olursa n=3'te p < 0.05 pratikte imkânsız → **koşullu H03 s3, s4** (aşama 2) | 496.1 s ≈ 8.3 dk; koşullu +16.5 dk |
| **H02 s3, s4** | `H02.md`: TUT **aşama 1'de** verildi. Kartta n=5 sonrası karar kuralı yok, dolayısıyla s3/s4 TUT'u değiştirmez (tahlil-tur1 §5). Kartın İNCELE koşulu "Δ̄ > +7.0 veya **herhangi bir seed'de** val_acc ≥ 0.960" diye yazılmış; s3/s4'te de denetlenir | H00-k8 s3 (0.915), s4 (0.930) | **Önceden uyarı (kural değil):** H00-k8 s4 = 0.930 ve ortalama Δ +3.92 → H02 s4 ≈ 0.969 beklenir. Yani 0.960 koşulu sızıntı olmadan tetiklenebilir. Tetiklenirse kartın gereği İNCELE: tahlil-tur1 §3 denetimi (veri yolu, ağırlık kaynağı) s3/s4'e uygulanır, sonucu tahlilci yazar. **Amaç:** H04 (B) ve H05 aşama-2 eşleşmesi | 2 × 293.4 s ≈ 9.8 dk |

**Kuyruk kapıları (kartın kuralı değil, kuyruk ayarı; şef uygular):**
- H01 s2: tahlil-tur1 §5 önerisi geçerli. Aralık kapısı yalnız sonlu/bellek olur, yönlü `yon_vs` kapısı konmaz.
- H04: yönlü kapı yok (kartta yazılı).
- H05: yönlü kapının alt sınırı ≤ −2.0 (kartta yazılı).

## T2.2 Sıra ve gerekçe (yeni kartlar)

Öncelik formülü tur 1 ile aynı: E[Δ | TUT] × P(TUT) / maliyet. H04 bir **ayrıştırma kartı** olduğu için ayrıca
"bilgi değeri" sütunu var. Bütün sayılar [T]; çıpalar kartlarda.

| Sıra | Kart | Değişken (tek) | Hedef | E[Δ\|TUT] | P(TUT) | Beklenen kazanç | Maliyet (sa) | Skor | Bilgi değeri | Onay |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **H04** | init ckpt `EAT-base_epoch30_finetune_AS2M@60d61e8b` → `EAT-base_epoch30_pretrain@6eb95936` (SSL-only) | iddia sınırı (tahlil §3.4 I-grubu); tezin "SSL-only" satırı | +1.0 | 0.03 | 0.03 | 0.46 + 0.15 (yeni pin, imza, anahtar raporu) | **0.05** | **Yüksek.** Ayrıştırma etiketi L1–L3 (belirgin) olasılığı ~0.7. Makalenin "SSL ön-eğitim" cümlesinin biçimini belirler; K5'teki SSL-only cv5 kararına girdi | Protokol değişmez. **Şef ağırlık incelemesi zorunlu.** (C) etiketi çıkarsa takip kartı A12 → **KULLANICI ONAYI GEREKİR** |
| 2 | **H05** | `dataset_mean/std` −4.268/4.569 → −6.627/5.359 | ön-uç tanımı (§3.4 (iv)) | +1.2 | 0.07 | 0.08 | 0.43 + 0.05 | **0.18** | **Orta.** Final EAT kolunun ön-ucunu ön-kayıtlı kuralla sabitler | Gerekmez. Sarı not: sabit rakibin sabitiyle aynı, makalede beyan |

**Neden bu sıra (skor tersini söylese de H04 birinci):**
1. **Ön-kayıtlı yönlendirme.** Tur 1 §5: "H02 TUT alırsa ablasyon (a) … tur 2'nin ilk kartı olur".
2. **H04'ün değeri E[Δ|TUT] × P(TUT) ile ölçülmez.** Kart kazanç aramıyor. Tez başlığının ikinci yarısı ("SSL
   ön-eğitim veri-verimliliği sağlar mı") bugün H02'nin init-paketi karışıklığı nedeniyle yazılamıyor (tahlil §3.4). Bu
   cümleyi yazılabilir ya da yazılamaz kılan tek ölçüm bu.
3. **K5 kararı H04'e bağlı.** SSL-only kolunun cv5'e (+~1.2–3.9 sa) girip girmeyeceği (tahlil §5) H04'ün sonucuna göre
   tur 2 sonunda verilecek.

H05 ucuz ve neredeyse kodsuz; aynı oturuma sığıyor. Oturum yarıda kalırsa düşecek olan o olsun diye sona konuldu
(sonraki oturuma taşınır).

**Koşum sırası (tek Kaggle oturumu, ayrı kuyruklar):**
1. **Kuyruk K (AST, kapanış):** H03 s2 → H01 s2 → [koşullu] H03 s3, s4.
2. **Kuyruk E1a (EAT):** H02 s3, s4. Önce koşar, çünkü H04 (B) ve H05 aşama 2 buna bağlı; yeni oturumda EAT akışının
   sağlaması da olur.
3. **Kuyruk E2 (EAT, ayrı):** H04 indirme + sha256 + anahtar raporu → duman → s0–s2 → s3, s4 (kartın (B) kuralı gereği
   sabit). İndirme ya da eşleme DUR verirse diğer kuyruklar etkilenmez.
4. **Kuyruk E1b (EAT):** H05 duman → s0–s2 → [koşullu] s3, s4.

## T2.3 Bu turda yazılmayan / bekleyen adaylar

| Aday | Durum | Neden |
|---|---|---|
| **H06 adım-eşit çizelge (Z5), ebeveyn H02** | **Bekliyor; kart yazılmadı** | T1 tetiklendi (yalnız train_loss koşuluyla) ve §5 bu kartı 1. sıraya koyuyordu. Tur 2 kapsamı **kullanıcı kararıyla** H04 + H05 oldu. Ön-kayıtlı yönlendirmeden bu sapma kullanıcı kararıdır ve günlüğe yazılmalıdır. Gerekçeler tahlil-tur1 §5 madde 3'te: doğruluk eğrisi ep 12–15'te doyuyor; ~18 dk/seed; TUT alsa bile finale taşınamıyor (rezerv). Tur 3+ mı, K5 mi, kapsam dışı mı: kullanıcı karar verir |
| A12 "her init kendi tarifiyle" | Koşullu | Yalnız H04 (C) "tarif uyumsuzluğu" etiketi alırsa gündeme gelir. Protokol kartı → **KULLANICI ONAYI GEREKİR**. M3: H02 ve AST-P'ye aynı tarif hakkı verilmeli |
| H02 + lr 5e-5 (H02 ablasyon (b)) | Bekliyor | M3 riski: kazananın lr'si ayarlanırsa rakibe de aynı arama hakkı gerekir |
| H02 + freqm 48 (birleşim) | **Yasak** (M2) | H03 TUT almadı. Birleşim için iki bileşenin de tek başına TUT alması gerekir |
| TTA, seed ensemble (A8/A9) | K5 | Tur 1 §2 ile aynı gerekçe |

**Tavan notu (bilgi, kural değil):**
- H02'nin k=8 iç-val değeri 0.946, yani 400 klipte ~21.7 hata. MDE₅ = 1.87 puan = 7.5 klip, kalan hatanın ~%35'i. H02
  üstüne kurulan kazanç kartlarının görünür etki alanı dar.
- H00'ın T3 tetikleyicisi ("k=8 tabanı ≥ 0.94 → aramayı k=4'e taşı, KULLANICI ONAYI") H00 tabanı için yazılmıştı ve
  tetiklenmedi. H02 tabanı bu eşiği aşıyor.
- Aramayı k=4'e taşımak, tur 3 öncesi kullanıcıya sorulacak bir **protokol seçeneğidir**. Bu tur kural koymuyor.

## T2.4 Eşik değerlendirmesi: k=8'de 0.960 mutlak tavanı

- Tur 1 kartlarının mutlak tavanları (H01/H03 0.956, H02 0.960) **değiştirilmedi**; o kartların kuralı aynen uygulanır.
- H02 üstüne kurulan kartlarda 0.960 artık ayırt edici değil:
  - H02 s0–s2 maksimumu 0.9475; H02 s4 için beklenen değer ≈ 0.969.
  - ±1 puanlık olağan bir varyant σ_d 1.13 ile her seed'de %6–13 olasılıkla 0.960'ı geçer.
- Bu yüzden H04 ve H05 için **0.975** ve **seed başına eşleştirilmiş fark > +4.0 puan** konuldu. Gerekçe kartlarda:
  0.975 = tam-veri AST-P fold4 0.9583 + 1.7 puan ≈ Audio-MAE SSL+denetimli tam-veri 97.4 [L].
- Ortalama eşikleri: H04 D̄ > +2.0 (literatürde SSL-only ckpt, SSL + denetimli eşini hiç geçmemiş; tersine −2.5…−3.3
  geride). H05 Δ̄ > +2.5.

## T2.5 Bütçe (Kaggle oturum saati; ölçülmüş süreler, tahlil-tur1 §4 ve sayılar json'u)

| Kalem | Süre | Dayanak |
|---|---|---|
| Oturum kurulumu (H02 ckpt'inin yeniden indirilmesi dahil) | 0.1–0.4 sa | tahlil §4 (görünmeyen kurulum kestirimi) |
| K: H03 s2 + H01 s2 | 8.3 + 8.5 = **16.8 dk** | duvar 496.1 / 509.7 s |
| K koşullu: H03 s3, s4 | **16.5 dk** | 2 × 496 s |
| E1a: H02 s3, s4 | **9.8 dk** | 2 × 293.4 s |
| E2: H04 (indirme ~2 + duman ~1 + 5 × 4.9) | **27.5 dk** | H02 süresi; aynı mimari |
| E1b: H05 (duman ~1 + 3 × 4.9) | **15.7 dk** | H02 süresi |
| E1b koşullu: H05 s3, s4 | **9.8 dk** | |
| **Tur 2 toplamı** | **sabit ≈ 1.3–1.6 sa; koşullularla en çok ≈ 2.0 sa** | koşum 69.8 dk sabit + 26.3 dk koşullu + kurulum |

- **Yerel hazırlık (Kaggle saati dışı):** H04 için ckpt indirme, sha256, anahtar eşleme raporu, CPU akış testi ve
  donuk-kNN tanısı. H05 için köprü argümanı ve imza testi.
- **Tur 2 sonrası kalan arama/ablasyon havuzu:** 4.9–5.3 − (1.3–2.0) ≈ **2.9–4.0 sa**. Final rezervi 11.7 sa
  **dokunulmaz**.
- Tur sayısı tur 2 sonunda **3 / 5**.
- **Durma kuralı (konu.md):** ardışık 2 turda en iyi Δ < 0.5 → K5. Tur 1'in en iyisi +3.92. Tur 2'nin "en iyi Δ"
  hesabına hangi kartların gireceği kural metninde belirsiz: ayrıştırma kartı H04 mü, AST ebeveynli kapanışlar mı? Bu
  tasarımcı kararı değil, şef ya da tahlilci belirler.

## T2.6 Tur 2 karar kuralları özeti (kartlarda ön-kayıtlı; betikle kontrol edilebilir)

- **H04 (A) ebeveyn kararı, D = H04 − H02:**
  - Aşama 1: D̄ > +2.0, seed farkı > +4.0 ya da seed ≥ 0.975 → İNCELE · D̄ ≤ 0 → ÖLDÜR · D̄ ≥ +0.5 ve p < 0.05 → TUT ·
    aksi → aşama 2.
  - Aşama 2: D̄ ≥ +0.5 ve p < 0.05 → TUT, aksi ÖLDÜR.
- **H04 (B) ayrıştırma ölçümü:** n=5 sabit. D_den = H02 − H04 ve D′ = H04 − H00-k8 için eşleştirilmiş %95 GA (df=4)
  hesaplanır, etiket L1–L4 verilir. π = D′ / (H02 − H00-k8) betimsel olarak raporlanır.
- **H04 (C) "tarif uyumsuzluğu" etiketi:** ort son train_loss ≥ 0.348, **veya** acc(25) − acc(20) ≥ +0.75, **veya**
  "0.5 puan içine ilk epoch" ≥ 20.
- **H04 yorum kuralı:** her cümle "AST-P tarifinde" nitelemesini taşır; "SSL işe yaramıyor" yasak.
- **H05, Δ = H05 − H02:**
  - Aşama 1: Δ̄ > +2.5, seed farkı > +4.0 ya da seed ≥ 0.975 → İNCELE · Δ̄ ≤ 0 → ÖLDÜR · Δ̄ ≥ +0.5 ve p < 0.05 → TUT ·
    aksi → aşama 2.
  - Aşama 2: TUT ya da ÖLDÜR.
  - Sonuç kuralı: TUT ise finalde EAT ön-ucu ESC-50 normalizasyonu olur; ÖLDÜR ise H02 normalizasyonu kalır.
- **Test kilidi:** iki kart da fold5'i yüklemez. H04'ün donuk-kNN tanısı yalnız eğitim kliplerini (fold1–3) kullanır.

---

# Test sonrası tanısal (H06) (eklendi 2026-10-08; yukarıdaki bölümlerin hiçbiri değiştirilmedi)

*hipotez-tasarimcisi · 2026-10-08 · H06 koşumdan önce yazıldı (M1). Bu bölüm eklendiği için `ONKAYIT.sha256`'daki
SIRALAMA satırı yenilenmeli. `hipotezler/ONKAYIT-H06.sha256` ilk koşumdan önce yazılmalı (şef).*

**Statü ve sapma kaydı (D1):**
- K5 test kilidi bir kez açıldı (k=4 D +8.23, k=8 +4.40, k=16 +2.78; hepsi GEÇTİ).
- Hakem bulguları:
  - review B4 (bloklayıcı): k=4'te iki kol 25 epoch'ta yakınsamamış.
  - review M3: adım-eşit kontrol yok.
- Bu bulgular üzerine **kullanıcı kararıyla** (2026-10-08) dev'de bir tanısal kontrol açıldı. Bu, şu iki kayda göre
  ön-kayıtlı plandan bir sapmadır ve günlüğe yazılır:
  - T2.3: "H06 … bekliyor".
  - K5-final §10: "Kapsam dışı: … H06 adım-eşit".
- **K5 sonucu değişmez.** Test tekrar açılmaz. H06 yalnız k=4 test farkının **yorum çerçevesini** belirler.
- Makale bu kontrolü "test seti bu kararda görüldü" diye beyan eder.

**Kart id notu:**
- T2.3'teki "H06 adım-eşit (k=8, ebeveyn H02, tek kol)" adayı için kart yazılmadı ve koşulmadı. Kapanmış bir id
  değildir.
- H06 id'si bu k=4 iki-kollu tanısal karta verildi. Eski k=8 adayı bu kartla kapsanmaz; ayrı bir karar konusudur.

| Kart | Soru | Değişken (tek; iki kola birden) | Kollar (dev k=4 × s0–s2) | Bilgi değeri | Maliyet | Onay |
|---|---|---|---|---|---|---|
| **H06** | Adım-eşit eğitimde k=4 farkı (H02 − AST-P) korunur mu, küçülür mü? | Çizelge uzunluğu: `n-epochs` 25 → 170 (125 → 850 adım), `lrscheduler_start` 5 → 34, `lrscheduler_step` 1 → 7 | H02-25 (zorunlu), AST-P-SE, H02-SE, AST-P-25 (aynı oturum yeniden ölçüm) | **Yüksek:** başlık sonucunun en büyük farkının (+8.23) yorumunu ve review B4/M3'ün kapanışını belirler | A: 3.6–4.4 sa (seçenekler aşağıda) | Tasarım **onaylı**; bütçe aşımı **KULLANICI ONAYI GEREKİR** |

**Neden skor formülü uygulanmıyor:**
- H06 kazanç aramıyor. E[Δ|TUT] × P(TUT) tanımsız.
- Önceliği, makalenin başlık sonucunun B4 tarafından bloklanmış olmasından geliyor.
- Beklenen etiket olasılıkları [T]: (i) KORUNDU 0.55 · (iii) BELİRSİZ 0.35 · (ii) KÜÇÜLDÜ 0.10.

**Kol önceliği (bütçe kesilirse düşme sırası tersten):**
1. H02-k4-25: zorunlu; aynı oturumda 25-ep farkını ölçer.
2. AST-P-SE.
3. H02-SE: olmadan C hesaplanamaz ve (ii) etiketi üretilemez.
4. AST-P-25 yeniden ölçüm: ilk düşen; yedeği `H00-k4`, ama farklı oturum ve girdi.

**Bütçe seçenekleri** (ölçülmüş birimler; ayrıntı H06 §6). Kalan havuz plan sayacıyla 3.05 sa, alt-sınır sayaçla
4.55 sa.

| Seçenek | Kollar | Süre | 3.05 sa'e göre | Etiket kapsamı |
|---|---|---|---|---|
| **A (önerilen)** | 4 kol | 3.6–4.4 sa | **+0.55 … +1.35 sa aşım → KULLANICI ONAYI** | (i) / (ii) / (iii) |
| A− | 1 + 2 + 3 | 3.4–4.1 sa | +0.3 … +1.0 sa → onay | Tam; d25 oturumlar arası |
| B | A + değerlendirme seyreltme yaması | ≈ 2.5–2.9 sa [T] | sığar | Tam; **şef kod incelemesi** + eşdeğerlik dumanı |
| C | 1 + 2 + 4 | 2.5–3.03 sa | sığar (marj ≈ 0) | yalnız (i\*) / (iii) |
| D | 1 + 2 | 2.25–2.7 sa | sığar | yalnız (i\*) / (iii) |

- Kullanıcının söylediği "~34 dk AST" tahmini model formülünden geliyor. Ölçülmüş epoch başına ek yük ~2.9 sn
  (k=8 duman ↔ 25 ep uyumu); bununla AST-P-SE 42.6 dk/seed oluyor. Bu yüzden 4 kol 3.05 sa'e **hiçbir kestirimle**
  sığmıyor.
- Hakem M3'ün "425 güncelleme / ~85 epoch, ~1.5–1.8 sa" önerisi bu kartın tanımından farklıdır. Bu kart kullanıcı
  kararı ve §2 aday (d) tanımı gereği **tam-veri adımına (850)** eşitler.

**Yorum kuralları (özet; bağlayıcı metin H06 §5'te):**
- Tanımlar: D25 = ort(H02-25 − AST-P-25), DSE = ort(H02-SE − AST-P-SE), C = DSE − D25 (seed başına), ρ = DSE / D25.
- **X = max(D25 − MDE₃, 0.5·D25)**, MDE₃ = 3.48 (σ_d 1.127).
- Değerlendirme sırası:
  1. Geçerlilik.
  2. Kırmızı bayrak → İNCELE.
  3. D25 < +3.48 → ÇERÇEVE YOK.
  4. **(ii) KÜÇÜLDÜ:** [C ≤ −3.48 ve GA_üst(C) < 0] **veya** [ρ ≤ 0.5 ve 3/3 seed c_s < 0] → makalede sınırlılık; k=4
     iddiası "25-epoch tarifinde" diye nitelenir.
  5. **(i) KORUNDU:** DSE ≥ X **ve** GA_alt(dSE) ≥ +1.0 **ve** 3/3 seed dSE_s > 0 → "k=4 kazancı kısa eğitim artefaktı
     değil" (dev, n=3).
  6. **(iii) BELİRSİZ:** yalnız beyan; review B4'ün Sınırlılıklar cümlesi aynen girer.
- Seçenek C/D: yalnız **(i\*)** (alt sınır; "H02 adım-eşitte gerilemez" varsayımı beyan edilir) ya da (iii).
- **Güç:** n=3 ile C = −4.0 için ≈ %50, C = −4.9 için ≈ %80. (iii), küçülme olmadığının kanıtı sayılmaz.

**Yasaklar:**
- H06 sonucuna göre yeni varyant, final tarifi, test koşumu ya da k=8/16 adım-eşit kolu açılmaz. Açılırsa yeni kart,
  kullanıcı onayı ve ikinci D1 beyanı gerekir.
- Review B4 metin düzeltmesi H06'nın etiketinden bağımsız olarak **zorunlu** kalır.

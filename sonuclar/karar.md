# K5 Karar Taslağı — AST-P vs H02 (EAT-AS2M init), k ∈ {4, 8, 16}, resmî 5-fold test

*deney-tahlilci · mod 3 (karar) · 2026-10-07.* Bu bir **taslaktır**; çıkışı kullanıcı seçer (konudan-makale K5 adım 4).
Bağlayıcı ön-kayıt: `hipotezler/K5-final.md` (hash `3eded005…`, `ONKAYIT-K5.sha256`; yerel dosya ve 18 koşumun
`kosum_bilgi.json → k5.onkayit_k5_tutan` kaydı 6/6 eşit). Birincil sayılar: `sonuclar/k5-analiz.json` (hash'li
`scripts/k5_analiz.py`, şef koştu, 2026-10-07T22:48). Denetim ve ikincil sayılar: `scripts/k5_ikincil.py` →
`sonuclar/k5-ikincil.json` / `k5-ikincil.md`. Burada yeni bir sayı üretilmedi; her sayının kaynağı yanında yazılı.
Test sonucuna bakarak yeni arama ya da yeniden analiz **önerilmez** (K5-final §9).

---

## 0. Özet

| | |
|---|---|
| **Önerilen çıkış** | **A — GEÇTİ** (k = 4, 8, 16'nın üçünde de; tez üç k'yi kapsar) |
| Birincil | D₄ **+8.23**, D₈ **+4.40**, D₁₆ **+2.78** puan; p_Holm 0.0031 / 0.0175 / 0.0175; 3/3 seed ve 15/15 fold pozitif (her k) |
| Kırmızı bayrak (§6 R-a…R-g) | **0 açık.** "H02 k16 ≥ AST-P tam veri" gözlemi için ayrıca veri yolu denetimi yapıldı (§4): temiz |
| B / C | B desteklenmiyor (TERS yok, AYRIM YOK yok). C uygulanmıyor (replikasyon YEŞİL, kurulum hatası kanıtı yok) |

---

## 1. Ön-kayıtlı ölçütün harfiyen kontrolü (K5-final §5)

GEÇTİ koşulu: Holm-düzeltilmiş p_k < 0.05 **ve** D_k ≥ +1.0 puan **ve** o k'de açık kırmızı bayrak yok.

| k | AST-P acc5 ort ± sd (s0/s1/s2) | H02 acc5 ort ± sd (s0/s1/s2) | d_s (puan) | D_k | %95 GA (t, df=2) | p | p_Holm | p_Holm < .05 | D ≥ +1.0 | bayrak yok | **Karar** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.7845 ± 0.0056 (.7905/.7835/.7795) | 0.8668 ± 0.0021 (.8675/.8685/.8645) | +7.70/+8.50/+8.50 | **+8.23** | [+7.09, +9.38] | 0.00105 | **0.0031** | ✔ | ✔ | ✔ | **GEÇTİ** |
| 8 | 0.8953 ± 0.0084 (.8935/.9045/.8880) | 0.9393 ± 0.0021 (.9370/.9410/.9400) | +4.35/+3.65/+5.20 | **+4.40** | [+2.47, +6.33] | 0.0102 | **0.0175** | ✔ | ✔ | ✔ | **GEÇTİ** |
| 16 | 0.9327 ± 0.0045 (.9355/.9275/.9350) | 0.9605 ± 0.0010 (.9615/.9605/.9595) | +2.60/+3.30/+2.45 | **+2.78** | [+1.66, +3.91] | 0.0087 | **0.0175** | ✔ | ✔ | ✔ | **GEÇTİ** |

- Holm (m=3): sıralı p'ler 0.00105 × 3 = 0.0031 < 0.0167; 0.0087 × 2 = 0.0175 < 0.025; 0.0102 × 1 → monotonluk
  kuralıyla 0.0175 < 0.05. Üç adımın üçü de reddediyor. `k5-analiz.json` ile aynı.
- %95 GA alt uçlarının hepsi (+7.09 / +2.47 / +1.66) pratik marjın (+1.0) üstünde. Yani karar marjın sınırında değil.
- **Genel kural (§5):** en az bir k GEÇTİ ✔, hiçbir k TERS değil ✔, açık kırmızı bayrak yok ✔ → **A**.
- İkincil (karar dışı, §4.3): fold düzeyinde 15 eşleşmenin 15'i pozitif (her k). Bootstrap GA k4 [6.85, 9.67],
  k8 [3.70, 5.13], k16 [2.35, 3.17]. Fold düzeyi p iyimserdir, çünkü fold'lar seed'ler arasında paylaşılıyor; bu yüzden
  verilmedi.
- Literatür ölçütü (`test_acc_ast_protokol`, test-seçimli): Δ +8.23 / +4.45 / +2.77. Birincil ölçütle aynı yön ve
  büyüklükte (k5-ikincil §6).
- Güç notu (§4.5): ön-kayıttaki MDE₃(α/3) 2.53 puandı. D₁₆ = 2.78 bu değerin yalnızca biraz üstünde. Buna rağmen GEÇTİ,
  çünkü gözlenen seed farkı varyansı (sd 0.45–0.78 puan) planlanandan küçük çıktı.

## 2. Beklenen aralıklarla karşılaştırma (K5-final §3, sonuç görülmeden yazılmış [T])

| k | AST-P beklenen (aralık) → ölçülen | H02 beklenen (aralık) → ölçülen | Δ beklenen (aralık) → ölçülen |
|---|---|---|---|
| 4 | 0.78 (0.70–0.85) → **0.7845** ✔ | 0.86 (0.78–0.92) → **0.8668** ✔ | +6 (+2…+11) → **+8.23** ✔ (noktanın 2.2 puan üstü) |
| 8 | 0.905 (0.85–0.935) → **0.8953** ✔ | 0.94 (0.90–0.96) → **0.9393** ✔ | +3.5 (+1…+6) → **+4.40** ✔ |
| 16 | 0.93 (0.89–0.95) → **0.9327** ✔ | 0.95 (0.92–0.965) → **0.9605** ✔ (üst uca 0.45 puan) | +2 (0…+4) → **+2.78** ✔ |

- 9/9 değer ön-kayıtlı aralığın içinde.
- Betimsel sıralama Δ₄ ≥ Δ₈ ≥ Δ₁₆ tuttu. Bu sıralama test edilmedi (§3); makalede "k küçüldükçe kazanç büyür" diye
  **test edilmiş bir iddia** olarak yazılmaz, "gözlendi" diye yazılır.
- Hata oranı modeli: §3'te dev k=8'den H02/AST-P hata oranı oranı 0.59 çıkarılmıştı. Ölçülen oranlar k4 0.62, k8 0.58,
  k16 0.59 (`k5-analiz.json` ortalamalarından hesaplandı). Model tuttu. Bu da betimsel bir gözlemdir.
- Kol içi monotonluk (k4 < k8 < k16) iki kolda da var.
- Dev → test (§4.6): Δ₈ dev'de +3.60 (n=5), test'te +4.40. Test dev'den **0.80 puan yüksek**, yani seçim iyimserliği
  işareti yok. Kol başına dev − test düşüşü 0.40–1.13 puan; K3'teki fold4 → 5-fold kayması (≈ 0.8) ile aynı ölçekte
  (k5-ikincil §6).

## 3. Üç çıkışın kanıt tablosu

| Çıkış | Gerekli kanıt | Durum | Değerlendirme |
|---|---|---|---|
| **A. GEÇTİ** ★ önerilen | anlamlı (Holm) + pratik (≥ +1.0) + bayraksız + ablasyonla tutarlı + literatür ölçeğinde | 3/3 k anlamlı ve pratik; bayrak 0 (§4); ablasyon tutarlı (H02 = tek değişiklik; AST-P kolu ablasyonun kendisi; §5); büyüklük literatürle uyumlu (§4.3) | **Tam karşılandı** |
| B. ANLAŞILDI-GEÇEMEDİ | hiç GEÇTİ yok veya TERS var; mekanizma açıklaması | Hiçbir k'de AYRIM YOK ya da TERS yok | **Desteklenmiyor.** B'nin tek dayanağı K4 seviyesindeki negatif sonuçlar olabilir (H01, H03, H05, H04). Bunlar A makalesinde "başarısız denemeler" bölümüne girer |
| C. TEKRARLANAMADI | replikasyon SARI/KIRMIZI veya kurulum hatası kanıtı | K3 YEŞİL: acc_ast_protokol 0.952 [0.948, 0.9655]; K5 denetimi 90/90 fold temiz | **Uygulanmıyor** |

### Tez cümlesi taslakları

**A (önerilen; K5-final §1 A dalından, GEÇEN k'ler = {4, 8, 16}):**
> "AST'nin resmî ESC-50 ince ayar tarifi (lr 1e-5, 25 epoch, batch 48, SpecAugment, warmup yok) sabit tutulduğunda,
> ön-eğitimli init paketini AST-P'den (ImageNet + AudioSet denetimli AST) EAT-base AS-2M'ye (AS-2M öz-denetimli +
> AS-2M denetimli) değiştirmek, sınıf başına k ∈ {4, 8, 16} etiketli örnek rejiminde ESC-50 resmî 5-fold test
> doğruluğunu sırasıyla +8.2, +4.4 ve +2.8 puan artırır (3 seed, eşleştirilmiş t, Holm düzeltmeli p ≤ 0.018); eğitim
> süresi %35–47, GPU belleği %64 azalır."

Zorunlu kapsam ve sınır cümleleri (tezle aynı paragrafta yazılmalı):
- Kazanç **"AST-P ince ayar tarifinde, EAT-AS2M (SSL + denetimli AS-2M) init paketine"** aittir. **"SSL ön-eğitimin
  etkisi" diye yazılmaz.** Gerekçe: H04 ayrıştırmasında (dev, k=8, n=5) SSL-only EAT init H02'nin 28.6 puan, AST-P'nin
  25.0 puan gerisinde kaldı. Bu L1 "denetimli adım baskın" etiketidir. Bu sonuç (C) "tarif uyumsuzluğu olası" etiketi
  taşır; o yüzden "SSL işe yaramıyor" da yazılmaz.
- Tarif AST-P'ye göre ayarlıdır, EAT'e göre değil. "Her init kendi tarifiyle" karşılaştırması (A12) gelecek çalışmadır.
- Süre ve bellek ifadesindeki sayılar ön-kayıttaki "~%40 / ~%64" tahmininin yerine ölçülmüş değerlerdir
  (k5-ikincil §5: k4 −35%, k8 −42%, k16 −47%; GPU0 13.21 → 4.75 GiB).

**B (desteklenmiyor; yalnız eksiksizlik için):** "Dev'de +3.6 puan olan init-paketi kazancı resmî test fold'larında ayrım
üretmedi…" Bu cümle ölçümle çelişiyor; kullanılamaz.

**C (uygulanmıyor):** "AST-P'nin ESC-50 sonucu bu protokolde tekrarlanamadı…" Bu cümle replikasyon YEŞİL olduğu için
geçersiz.

### Katkı adayları (A)

1. **Literatür boşluğunu dolduran k-örnekli taban.** Standart AST-P'nin k-örnekli ESC-50 sonucu literatürde yok
   (literatür-çıpa §4). Bu çalışma resmî 5-fold × 3 seed ölçümünü veriyor: k4 0.7845, k8 0.8953, k16 0.9327, test
   5-fold. Aynı protokolde tam veri replikasyonu 0.9503 (acc_son_epoch) / 0.952 (AST protokolü).
2. **Ön-kayıtlı, test-kilitli init-paketi karşılaştırması ve veri-verimlilik eğrisi.** D₄/D₈/D₁₆ = +8.23/+4.40/+2.78,
   15/15 fold pozitif (`k5-egri.csv`). Betimsel gözlem: H02 k=8 (0.9393), AST-P k=16'nın (0.9327) üstünde. Bu ≈ 2×
   etiket verimliliğine **işaret eder**, ama k'ler arası test ön-kayıtlı değil; "sinyal" diye yazılmalı.
3. **Kazancın kaynağına dair ayrıştırma (dev).** AST-P tarifinde kazanç denetimli AS-2M adımına bağlı (H04: L1, (C)).
   Init normalizasyonu ayırt edici değil (H05: Δ̄ −0.50).
4. **Ucuzluk ve kalibrasyon (M7, ödünleşimsiz).** Süre −35…−47%, bellek −64%. ECE ve NLL iki görünümde de 9/9
   eşleşmede iyileşti. Z1 (sürekli gürültü) kümesinde kazanç Z1 dışının 1.5–2 katı (k5-ikincil §1–§2).
5. **Başarısız denemeler (negatif sonuç).** k=8'de MixUp 0.5 (H01, Δ̄ −1.00, n=3) ve SpecAugment freqm 48 (H03,
   Δ̄ +0.10, n=5) AST-P tarifinde ayrım yaratmadı. Ayrıca AST kodunda CE + mixup > 0 karışık örnekleri "dog" (indeks 0)
   olarak etiketliyor; bu bir tekrarlanabilirlik yan bulgusu.
6. **Protokol ve tekrarlanabilirlik katkısı.** Kaggle oturumları arasında sox dither'ının 16 kHz girdiyi bit düzeyinde
   değiştirdiği bulundu (R3). Çözüm olarak girdi bir kez üretilip donduruldu (parmak izi b9956353…, 18/18 koşum).
   Ön-kayıt hash'leri her koşumda doğrulandı. Test-seçimli (acc_ast_protokol) ile seçimsiz (son epoch) metrikler ayrı
   raporlandı.

## 4. Bayrak denetimi ayrıntısı

### 4.1 Ön-kayıtlı bayraklar (K5-final §6)

| # | Koşul | Ölçülen | Durum |
|---|---|---|---|
| R-a | herhangi kol/seed acc5 ≥ 0.975 | en yüksek H02 k16 s0 0.9615 | tetiklenmedi |
| R-b | H02 k=4 seed ≥ 0.940 | en yüksek 0.8685 | tetiklenmedi |
| R-c | bit-bit aynı tahmin (seed'ler arası veya AST-P = H02) | 0 eşleşme (k5-ikincil.json `bitbit_ayni` = []; 90 seed-arası + 45 kol-arası karşılaştırma) | tetiklenmedi |
| R-d | D_k > tavan (+13 / +7 / +5) | +8.23 / +4.40 / +2.78 | tetiklenmedi |
| R-e | AST-P < .60/.75/.82 veya D_k < −5 | en düşük .7795 / .8880 / .9275 | tetiklenmedi |
| R-f | kol içi monotonluk ihlali > 1 puan | ihlal yok | tetiklenmedi |
| R-g | birden fazla ses16 parmak izi | tek: b9956353f6c2f647 | tetiklenmedi |

### 4.2 Ön-kayıt dışı gözlem: H02 k=16 (0.9605) > AST-P tam veri (0.9503) — sızıntı mı?

Bu gözlem bir bayrak eşiğini aşmıyor (R-a eşiği 0.975). Yine de rol gereği "görülmemiş kadar iyi" şüphesiyle denetlendi.
`scripts/k5_ikincil.py` 18 koşum × 5 fold = **90 fold** üzerinde şunları kontrol etti:

| Denetim | Sonuç |
|---|---|
| Eğitim datafile'ı (`datafiles/esc_train_data_fold{F}.json`) = `data/splits/lowres_k{K}_s{S}_fold{F}.csv` | 90/90 eşit |
| Yerel csv sha256 = koşumun kaydettiği `k5.lowres_csv_sha256` | 90/90 eşit |
| Eğitim fold'ları test fold'u F'yi içermiyor | 90/90 |
| Değerlendirme kümesi = resmî fold F (400 klip, envanterle) | 90/90 |
| Eğitim ∩ test **klip** kesişimi | **0** (toplam) |
| Sınıf başına tam K eğitim klibi; eğitim n = 50·K | 90/90 |
| npz `dosya`/`hedef` = değerlendirme listesi / envanter etiketi | 90/90 |
| npz'den yeniden hesaplanan fold acc = `metrics.json` | en büyük fark 0.0 |
| `test_kilidi = 1` | 18/18 (m4_testsiz = 0, beklenen) |
| K4 koşumlarında test anahtarı (`"test_`) | 0/76 koşum (M4 temiz; test yalnız K5'te açıldı) |
| H02 ckpt sha256 = pin `5fa59385…` (HF `worstchan/EAT-base_epoch30_finetune_AS2M@60d61e8b`: AS-2M ince ayarlı, **ESC-50 ince ayarlı değil**) | 9/9 |
| AST-P ckpt sha256 `94a55347…` (K3 ile aynı HF ters dönüşüm) | 9/9 |
| Ön-kayıt hash'leri (6 dosya) koşum içinde = yerel | 18/18 |
| src_file düzeyi: kaynağı eğitimde de bulunan test klibi (ESC-50 çok-fold kaynakları) | koşum başına 0–7 klip; çıkarıldığında D değişimi ≤ 0.02 puan, H02 k16 0.9604 (k5-ikincil §7) |

**Literatürle tutarlılık.** H02'nin checkpoint'i "SSL + ek denetimli AudioSet" ailesinden. Bu ailenin ESC-50 tam veri
değerleri 96.5–98.1 aralığında: Audio-MAE 97.4, BEATs iter3+ 98.1, HTS-AT 97.0, PaSST-S 96.8 (literatür-çıpa §4).
EAT'in kendi değeri 95.9 (makale) / 96.0 (repo). Bu değer **SSL ön-eğitim + ESC-50 ince ayarı**, kendi tarifiyle
(H02 kartı, Chen ve ark. 2024). H02'nin 16 klip/sınıf ile verdiği 0.9605, aynı ailenin tam veri aralığının altında ve
EAT'in kendi tam veri değeriyle aynı düzeyde. Bu, init paketinin AST-P'den güçlü olduğu (hata oranı oranı ≈ 0.59)
yorumuyla tutarlı; "görülmemiş" bir değer değil.

Kıyas uyarısı: AST-P'nin 0.9503'ü ayrı bir oturumdan geliyor (K3, dondurulmamış girdi). H02'nin tam veri koşumu yok.
Bu yüzden "H02 k=16, AST-P tam veriyi geçer" cümlesi eşleştirilmiş bir iddia değildir. Yazılacaksa betimsel ve bu
uyarıyla yazılmalı.

**Ön-eğitim–test örtüşmesi.** AudioSet (YouTube) ile ESC-50 (Freesound) arasında klip düzeyinde belgelenmiş bir
örtüşme bulunamadı; anlamsal sınıf örtüşmesi var (literatür-çıpa §5.4). H02 (AS-2M) ve AST-P (AudioSet denetimli)
**aynı risk sınıfında**. Risk eşleştirilmiş farkı açıklamaz; makalede "ön-eğitim verisi beyanı" olarak yazılır.

**Sonuç:** sızıntı kanıtı yok; İNCELE açılmaz. **Açık kırmızı bayrak: 0.**

### 4.3 Mekanik ve beklenti kapıları
`beklenti-k5-{A,B}-asama{1,2,3}.md`: 6/6 GEÇTİ. Kuyruklar k5-A 10/10, k5-B 16/16 rc=0. Devam oturumu ve yinelenen
koşum yok (`k5-analiz.json → hatalar` = []).

## 5. Ablasyon (`sonuclar/ablasyon.csv`)

Zincir **AST-P → H02**, tek değişiklik: init paketi ve onun zorunlu ön-ucu (K5-final §10). Finaldeki ablasyon AST-P
kolunun kendisidir (H02'den değişiklik geri alınmış hali). Ayrıştırmalar dev'de yapıldı (iç-val fold4, k=8):

| satır | değişiklik | ebeveyn | n | ort ± std | Δ (puan) | p | karar |
|---|---|---|---|---|---|---|---|
| H00-k8 | AST-P tarifi (taban) | — | 5 | 0.9130 ± 0.0141 | — | — | TABAN |
| **H02** | init → EAT-base AS-2M | H00-k8 | 5 | 0.9490 ± 0.0055 | **+3.60** [2.31, 4.89] | 0.0015 | TUT |
| H04 | SSL-only EAT (denetimli adım geri alındı) | H02 | 5 | 0.6630 ± 0.0230 | −28.60 [−31.96, −25.24] | 2e-5 | ÖLDÜR + L1 + (C) |
| H05 | ön-uç → ESC-50 normalizasyonu | H02 | 3 | 0.9408 ± 0.0052 | −0.50 | 0.37 | ÖLDÜR |
| H01 | MixUp 0.5 + soft-CE | H00-k8 | 3 | 0.8967 ± 0.0184 | −1.00 | 0.12 | ÖLDÜR |
| H03 | freqm 24 → 48 | H00-k8 | 5 | 0.9140 ± 0.0154 | +0.10 | 0.65 | ÖLDÜR (aşama 2) |

Test satırları (AST-P/H02 × k) §1 ile aynıdır. **Tutarlılık:** dev'de seçilen tek değişiklik, test'te üç k'de aynı
yönde ve dev'den küçük olmayan büyüklükte tekrarlandı.

## 6. Sınırlılıklar (taslak)

1. **3 seed** (küçük veri için ≥ 5 kuralından sapma; kullanıcı kararı 2026-10-05). Birincil test df = 2. GA'lar geniş;
   en geniş olanı k8'de [+2.47, +6.33].
2. **Tek tarif.** AST-P'nin `run_esc.sh` tarifi kullanıldı: lr 1e-5, 25 epoch sabit; küçük k'de toplam adım az (k4'te 125).
   Tarif EAT'e göre ayarlanmadı. A12 ("her init kendi tarifiyle") gelecek çalışmadır. Adım-eşit çizelge (H06) de
   koşulmadı.
3. **Dev'de seçim fold4 iç-val üzerinde yapıldı** (400 klip; 1 klip = 0.25 puan). Kazanan tek fold'dan seçildi. Test bu
   seçimi doğruladı, ama arama uzayı küçüktü: 5 kart, 3 tur.
4. **k-alt kümeleri tek havuzdan.** Her (k, s, F) için tek bir alt küme var; alt küme seçimi ile eğitim tohumu seed
   içinde birbirinden ayrılmıyor. Test fold'ları seed'ler arasında paylaşılıyor, bu yüzden fold düzeyi istatistik
   yalnız betimsel.
5. **R3, tur-arası girdi farkı.** K4'te sox dither'ı nedeniyle oturumlar arası 16 kHz girdi bit düzeyinde farklıydı;
   oturum aşan dev eşleşmeleri daha gürültülü. K5'te girdi donduruldu, 18/18 koşum tek parmak izi kullandı.
6. **Tam veri finali yok.** H02'nin tam veri değeri ölçülmedi. AST-P tam veri değeri K3'ten geliyor (ayrı oturum,
   dondurulmamış girdi).
7. **Kapsam:** yalnız ESC-50. Tek rakip (AST-P). H02'nin kazancı "SSL etkisi" olarak genellenemez (H04). Başarısız
   denemeler (H01, H03, H04, H05) yalnız k=8 dev'de ve AST-P tarifinde ölçüldü.
8. **Ön-eğitim örtüşme riski:** AudioSet–ESC-50 arasında klip düzeyinde belgelenmiş örtüşme yok, anlamsal örtüşme var.
   H02 ve AST-P aynı risk sınıfında (§4.2). ESC-50 README'deki "class dependent information leakage" uyarısı da beyan
   edilir.
9. **Checkpoint yolu:** AST-P checkpoint'i Dropbox kapalı olduğu için HF aynasından kayıpsız ters dönüşümle elde edildi
   (P6). Replikasyon YEŞİL.
10. **Donanım ve test kilidi:** Kaggle 2×T4, fp16 autocast. Test kilidi bir kez açıldı (oturum A + B tek açılış; ikinci
    açılış yok).
11. **Kalibrasyon:** iki kol da küçük k'de belirgin biçimde az-güvenli. H02 k4'te ECE(softmax) 0.54. Kalibrasyon
    iyileşmesi göreli bir iyileşmedir.

## 7. Deney kanıt paketi kontrolü (D5)

| Öğe | Durum | Eksik / kim |
|---|---|---|
| Günlük | Tur 0–2 + K5 hazırlık satırları var; K5 sonuç satırları §9'da önerildi | şef günlüğe işler |
| Replikasyon tablosu | `replikasyon.md` YEŞİL | — |
| Ablasyon | `ablasyon.csv` (bu tur) | — |
| ≥ 3 seed istatistik | `k5-analiz.json` (3 seed; sapma beyanlı) | — |
| Başarısız denemeler tablosu | günlükteki "Başarısız denemeler — tur 2 kapanış" | — |
| Test leaderboard'u | yalnız `k5-analiz.md` var; `leaderboard.csv` yalnız dev | şef: `leaderboard.py` test sürümü (K6 girdisi "validation+test") |
| Ad uyumu | K5-final ön-kaydı `sonuclar/k5-final.md` adını veriyor, betik `k5-analiz.md` yazıyor | makalede/brief'te tek ad kullanılır; içerik aynı |
| Figür verileri | `k5-egri.csv` (veri-verimlilik eğrisi), `tur-butce.csv` (orkestrasyon) | kanit-cikarici |
| Hata analizi önce/sonra | sınıf/kategori/ECE/Z1 kırılımı `k5-ikincil.json`'da | isteğe bağlı: `hata_analizi.py --runs` (K6 figürü 2) |

## 8. Bütçe

| Oturum | Kuyruk duvarı (baslat.json → KUYRUK.done) | Kurulum/dondurma | Toplam | Plan (§8) |
|---|---|---|---|---|
| K5-A (dondurma + k16) | 21:59:11 → 02:44:56 = **4.763 sa** | 0.45 sa (plan payı; görünür damga ≥ 0.03 sa) | **≈ 5.21 sa** | 5.35 |
| K5-B (k4 + k8) | 11:21:04 → 17:29:23 = **6.139 sa** | 0.35 sa (plan payı; görünür damga ≥ 0.025 sa) | **≈ 6.49 sa** | 6.35 |
| **K5 toplam** | 10.90 sa (alt sınır) | 0.80 | **≈ 11.70 sa** | 11.70 |

Kurulum süresi ölçülmedi. Görünür damgalar: A'da `data_manifest_kaggle` 21:57:18, B'de `ortam-kaggle` 11:19:35.
Pip/ckpt indirme bunlardan önce. Bu yüzden günlükteki uygulamayla aynı şekilde plan payı kullanıldı.
**K4 + K5 harcanan: 5.25 + 11.70 = 16.95 / 20 sa** (alt sınır 4.55 + 10.90 = 15.45). Kalan 3.05 sa (alt sınır 4.55)
kullanılmadı. Test kilidi açık olduğu için bu bütçe yeni arama için kullanılmamalı (K5-final §9).

## 9. Günlüğe girecek K5 satırları (öneri; şef işler)

**Tur tablosu:**

| Tur | Tarih | Hipotez | Ebeveyn → Varyant | Koşum id'leri | Ana metrik (ort±std, n) | Δ vs ebeveyn | Karar | Öğrenilen |
|---|---|---|---|---|---|---|---|---|
| K5-A | 2026-10-06/07 | K5-final (test kilidi açıldı) | AST-P-k16-test → H02-k16-test | `221910_AST-P-k16-test_s0`, `230837_H02-k16-test_s0`, `233451_…s1`, `003659_…s1`, `011018_…s2`, `021225_…s2` (+ duman `215911/215955`, ön-uçuş `220028/221237`) | AST-P 0.9327±0.0045 (3); H02 0.9605±0.0010 (3) | **+2.78** (p=0.0087, p_Holm=0.0175, GA [1.66, 3.91]) | **GEÇTİ** | 15/15 fold pozitif; dondurulmuş 16 kHz b9956353 |
| K5-B | 2026-10-07 | K5-final (aynı açılışın devamı) | AST-P-k{4,8}-test → H02-k{4,8}-test | k4: `113328/120008` s0, `121723/125046` s1, `131227/134531` s2; k8: `140653/144942` s0, `151424/155700` s1, `162202/170435` s2 (+ duman `112104/112148`, ön-uçuş `112222/112900`) | k4: AST-P 0.7845±0.0056, H02 0.8668±0.0021; k8: AST-P 0.8953±0.0084, H02 0.9393±0.0021 (n=3) | k4 **+8.23** (p_Holm=0.0031); k8 **+4.40** (p_Holm=0.0175) | **GEÇTİ / GEÇTİ** | Dev Δ₈ +3.60 → test +4.40 (seçim iyimserliği yok); bayrak 0; sızıntı denetimi 90/90 temiz |
| K5 karar | 2026-10-07 | — | — | `sonuclar/karar.md`, `k5-ikincil.md`, `ablasyon.csv` | — | — | Öneri **A** (k=4,8,16); kullanıcı seçer | Kazanç = "AST-P tarifinde EAT-AS2M init paketi"; SSL'e atfedilmez (H04) |

**Bütçe sayacı (ek satırlar):**
- K5 oturum A (2026-10-06/07): kuyruk 4.763 sa + kurulum/dondurma (plan payı 0.45) → **≈ 5.21 sa** (alt sınır 4.76)
- K5 oturum B (2026-10-07): kuyruk 6.139 sa + kurulum (plan payı 0.35) → **≈ 6.49 sa** (alt sınır 6.14)
- **K4 + K5 harcanan: 16.95 / 20 sa** (alt sınır 15.45). Test kilidi bir kez açıldı; kalan 3.05 sa yeni arama için kullanılmaz.


## 10. KULLANICI KARARI (2026-10-07)
**Seçilen çıkış: A — İyileştirme makalesi** (k = 4, 8, 16 GEÇTİ). Tez cümlesi §3 'A (önerilen)' taslağı; zorunlu kapsam/sınır cümleleri aynen geçerli.


## 11. Düzeltme notu (şef, 2026-10-07, makale-uret Faz 1 bulgusu)
§4.2'deki "AST-P checkpoint 94a55347… 9/9" ifadesi K5-B için yanlıştır: K5-B'deki AST-P koşumları (12) Dropbox bağlantısı yeniden erişilebilir olduğu için resmî dosyayı (`dfc313e5…`, kaynak "dropbox (resmi)") kullandı; K3, K4 ve K5-A HF ters dönüşümünü (`94a55347…`) kullandı. İki dosyanın **tensör parmak izi aynıdır** (`ee86fe1c…`; env/kaggle/ast_ckpt_kaynak.json `dropbox_tensor_parmakizi_kullanilan`, runs/*/kosum_bilgi.json) → ağırlıklar özdeş, sonuçlar etkilenmez. Bu, HF ters dönüşümünün resmî ağırlıkları bit-düzeyinde yeniden ürettiğinin bağımsız kanıtıdır. Ön-kayıt `hipotezler/K5-final.md` §2'deki "HF ters dönüşüm" ifadesi değiştirilmedi (ön-kayıt); makalede "resmî AST-P ağırlıkları (Dropbox veya tensör-özdeş HF dönüşümü)" diye yazılır.

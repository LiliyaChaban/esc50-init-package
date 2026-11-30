# K5 ikincil metrikler — AST-P vs H02, test (resmî 5-fold), k ∈ {4, 8, 16} × 3 seed

*deney-tahlilci · mod 3 (karar) eki · 2026-10-07.* Betik `scripts/k5_ikincil.py` → `sonuclar/k5-ikincil.json`
(komut: `PYTHONIOENCODING=utf-8 python scripts/k5_ikincil.py`). Koşumlar: `k5-analiz.json → kosumlar` (18 tam koşum).

**Statü.** Bu dosyadaki her şey **karar dışı ve betimseldir** (K5-final §11, M7). p değeri üretilmedi. Seed başına
eşleştirilmiş farklar ve ortalamaları verildi. Liste yalnız §11'de sayılan kalemlerden oluşur:
`egitim_sure_sn`, `mem_tepe_gib_gpu0`, `param_sayisi`, `egitim_kaybi_son_epoch`, sınıf başına doğruluk (`alt_grup`),
softmax-NLL/ECE, Z1 kümesi, `test_acc_ast_protokol`, dev → test düşüşü. Ayrıca ESC-50 üst kategori toplamı
(target // 10) verildi; bu, sınıf doğruluğunun toplamıdır, yeni bir analiz değildir. §11 dışındaki tek satır §7'dedir
ve ayrıca işaretlidir.

**Tanımlar** (`hata_analizi.py` ile birebir aynı): 2000 test klibi/seed (5 fold × 400), son epoch (25).
AST `validate()` sigmoid yayar. ECE 15 kutuyla iki görünümde hesaplandı: (a) max-sigmoid, (b) logit → softmax
(p, [1e-4, 1−2⁻¹¹] aralığına kırpılır). Tavana değen pay ≤ %0.74 olduğu için (b) görünümü geçerli.
Z1 = {helicopter, airplane, washing_machine, engine, chainsaw, vacuum_cleaner, wind, sea_waves, train, hand_saw}.
Bu küme K3.5'te post-hoc tanımlandı ve K5 için ikincil olarak ön-kayda girdi. 400 klip/seed.

**Tutarlılık:** npz'den yeniden hesaplanan sınıf doğruluğu ile `metrics.json → alt_grup` arasındaki en büyük fark
18/18 koşumda **0.0**. npz'den hesaplanan acc5 ile `test_acc_son_epoch` farkı da **0.0**.

---

## 1. Doğruluk ve kalibrasyon (3 seed ortalaması; Δ = H02 − AST-P, seed başına eşleştirilmiş)

| k | kol | acc5 | ECE softmax | ECE max-sigmoid | NLL softmax | ort. güven (softmax) | hata (klip/seed) |
|---|---|---|---|---|---|---|---|
| 4 | AST-P | 0.7845 | 0.574 | 0.127 | 1.870 | 0.210 | 431.0 |
| 4 | H02 | 0.8668 | 0.536 | 0.084 | 1.354 | 0.331 | 266.3 |
| 4 | **Δ** | **+8.23 puan** | −0.038 (−0.052/−0.022/−0.041) | −0.043 | −0.516 | +0.121 | −164.7 |
| 8 | AST-P | 0.8953 | 0.365 | 0.083 | 0.847 | 0.531 | 209.3 |
| 8 | H02 | 0.9393 | 0.239 | 0.052 | 0.477 | 0.701 | 121.3 |
| 8 | **Δ** | **+4.40 puan** | −0.126 (−0.121/−0.126/−0.130) | −0.031 | −0.370 | +0.170 | −88.0 |
| 16 | AST-P | 0.9327 | 0.144 | 0.062 | 0.371 | 0.789 | 134.7 |
| 16 | H02 | 0.9605 | 0.083 | 0.037 | 0.207 | 0.878 | 79.0 |
| 16 | **Δ** | **+2.78 puan** | −0.061 (−0.060/−0.051/−0.072) | −0.025 | −0.164 | +0.089 | −55.7 |

- Kalibrasyon ölçütlerinin hepsi (ECE iki görünümde, NLL) **9/9 seed eşleşmesinde H02 lehine**. Kalibrasyonda ödünleşim yok.
- **Her iki kol da az-güvenli** (softmax görünümünde ortalama güven < doğruluk), özellikle küçük k'de. Örnek: k=4'te
  AST-P güveni 0.21, doğruluğu 0.78. Bu, tahlil-tur1 §1.4'teki dev bulgusunu (k=8 AST-P ECE 0.37) test'te tekrarlıyor.
  Tam verideki aşırı güven (hata-analizi Z2) k-örnekli rejimde ters yönde. Makale bunu "kalibrasyon iyi" diye yazmamalı:
  k=4'te H02'nin ECE'si de 0.54.

## 2. Z1 kümesi (sürekli/geniş bantlı gürültü; 400 klip/seed)

| k | Z1 acc AST-P → H02 | Δ Z1 (seed) | Z1 dışı acc AST-P → H02 | Δ Z1 dışı | Z1 içi hata (klip/seed) AST-P → H02 |
|---|---|---|---|---|---|
| 4 | 0.676 → 0.786 | **+11.00** (+11.5/+9.0/+12.5) | 0.812 → 0.887 | +7.54 | 101.3 → 69.3 |
| 8 | 0.800 → 0.872 | **+7.17** (+7.75/+3.75/+10.0) | 0.919 → 0.956 | +3.71 | 70.3 → 46.0 |
| 16 | 0.872 → 0.915 | **+4.33** (+4.0/+6.25/+2.75) | 0.948 → 0.972 | +2.40 | 45.3 → 29.3 |

- Kazanç her k'de Z1'de, Z1 dışına göre yaklaşık 1.5–2 kat büyük. Bunun nedenini bu tasarım ayırmıyor: Z1'in tabanı daha
  düşük olduğu için mutlak puanda daha fazla yer var. Yalnız betimsel.
- Z1 yine de en zor küme olarak kalıyor. H02'de bile en kötü sınıf helicopter: k4 0.475, k8 0.583, k16 0.683.

## 3. Üst kategori (ESC-50 README; acc, 3 seed ort.)

| k | kol | Animals | Natural & water | Human non-speech | Interior/domestic | Exterior/urban |
|---|---|---|---|---|---|---|
| 4 | AST-P / H02 | 0.847 / 0.932 | 0.791 / 0.838 | 0.748 / 0.854 | 0.778 / 0.848 | 0.759 / 0.863 |
| 8 | AST-P / H02 | 0.956 / 0.980 | 0.899 / 0.923 | 0.883 / 0.948 | 0.877 / 0.928 | 0.862 / 0.918 |
| 16 | AST-P / H02 | 0.978 / 0.991 | 0.942 / 0.947 | 0.921 / 0.966 | 0.926 / 0.957 | 0.898 / 0.943 |

- Kazanç 15/15 (k × kategori) hücrede pozitif. En büyük kazanç Human non-speech ve Exterior/urban kategorilerinde
  (k16'da +4.5 ve +4.5 puan). En küçük kazanç Natural soundscapes kategorisinde (k16'da +0.5 puan).

## 4. Sınıf başına (50 sınıf; 3 seed ortalaması, 1 klip = 0.83 puan)

| k | iyileşen / kötüleşen / değişmeyen | en çok kötüleşen (puan) | en çok iyileşen (puan) |
|---|---|---|---|
| 4 | 47 / 2 / 1 | chirping_birds −4.17, door_wood_knock −1.67 | hen +21.7, footsteps +21.7, helicopter +20.0 |
| 8 | 42 / 4 / 4 | door_wood_knock −3.33, crickets −2.50, chirping_birds −2.50, sneezing −1.67 | footsteps +23.3, airplane +19.2, washing_machine +14.2 |
| 16 | 38 / 4 / 8 | sneezing −4.17, cat −3.33, crickets −3.33, chirping_birds −0.83 | footsteps +15.0, airplane +11.7, drinking_sipping +8.3 |

- Kötüleşmelerin hepsi ≤ 5 klip (3 seed × 40 klip/sınıf × 0.83 puan ölçeğinde). Hiçbir sınıfta çöküş yok. M7 notu:
  chirping_birds/crickets/sneezing gibi sınıflarda küçük ama birden fazla k'de tekrar eden kötüleşme var. Bu bulgu
  tablo olarak verilir, yorumlanmaz.
- footsteps (hata-analizi Z3: kısa/seyrek olay) her k'de en çok iyileşen sınıflar arasında.

## 5. Hesap profili (3 seed ortalaması)

| k | kol | eğitim süresi (`egitim_sure_sn`, dk) | koşum duvarı (dk) | süre oranı H02/AST-P | GPU0 tepe (GiB) | param toplam / eğitilebilir | son epoch train_loss |
|---|---|---|---|---|---|---|---|
| 4 | AST-P | 33.1 | 31.0 | — | 13.213 | 87.30 M / 87.30 M | 0.752 |
| 4 | H02 | 21.4 | 20.1 | **0.65 (−35%)** | **4.750 (−64%)** | 90.01 M / 85.29 M | 0.684 |
| 8 | AST-P | 42.5 | 42.6 | — | 13.213 | 87.30 M / 87.30 M | 0.226 |
| 8 | H02 | 24.7 | 24.8 | **0.58 (−42%)** | 4.750 | 90.01 M / 85.29 M | 0.179 |
| 16 | AST-P | 61.8 | 57.9 | — | 13.213 | 87.30 M / 87.30 M | 0.075 |
| 16 | H02 | 32.7 | 30.6 | **0.53 (−47%)** | 4.750 | 90.01 M / 85.29 M | 0.060 |

- `egitim_sure_sn`, s0 koşumlarında önbellekten devralınan ön-uçuş fold'unun özgün süresini de içerir (K3 ile aynı
  kural). Duvar sütunu yalnız o koşumun süresidir. İki kolda da aynı kural geçerli olduğu için oran etkilenmez.
- Adım sayısı iki kolda aynı (aynı epoch/batch/küme). Süre farkı, model ileri/geri geçişinden kaynaklanıyor. Kaynak T4 × 2.
- H02'nin GPU0 bellek tepesi 4.75 GiB. Bu değer 9/9 koşumda ve dev'deki değerle (tahlil-tur1 §2.1) aynı.

## 6. Literatür ölçütü ve dev → test

**`test_acc_ast_protokol`** (5-fold ortalama eğrisinde en iyi epoch; test-seçimli, yalnız literatür kıyası için):

| k | AST-P | H02 | Δ (puan) | seçilen epoch (s0/s1/s2) AST-P · H02 |
|---|---|---|---|---|
| 4 | 0.7845 | 0.8668 | +8.23 | 24/25/25 · 25/25/25 |
| 8 | 0.8957 | 0.9402 | +4.45 | 25/21/25 · 20/22/24 |
| 16 | 0.9333 | 0.9610 | +2.77 | 25/24/11 · 25/22/10 |

Test-seçim iyimserliği ≤ 0.09 puan ve iki kolda benzer. Birincil ölçütle (`test_acc_son_epoch`) sonuç aynı.

**Dev (iç-val fold4, k-alt kümeleri dev havuzundan) → test (cv5):**

| | dev (s0–s2 ort.) | test (s0–s2 ort.) | dev − test (puan) |
|---|---|---|---|
| AST-P k4 | 0.7908 | 0.7845 | +0.63 |
| AST-P k8 | 0.9067 | 0.8953 | +1.13 |
| AST-P k16 | 0.9367 | 0.9327 | +0.40 |
| H02 k8 | 0.9458 | 0.9393 | +0.65 |
| **Δ₈ (H02 − AST-P)** | +3.60 (n=5) / +3.92 (n=3) | **+4.40** | **−0.80** (test > dev) |

- Kol başına dev → test düşüşü 0.4–1.1 puan. Bu, K3'teki fold4 → 5-fold kaymasıyla (≈ 0.8 puan, hata-analizi §2) aynı
  büyüklükte. **Seçim iyimserliği işareti yok.** k=8'de seçilen kazanancın test Δ'sı dev Δ'sından 0.8 puan büyük.
- Uyarı: dev ve test alt kümeleri farklı havuzlardan çekildi (dev: iç-val dışı eğitim havuzu; test: fold F dışı 4 fold).
  Bu nedenle satırlar eşleştirilmiş değildir.

## 7. [ÖN-KAYIT DIŞI — K3.5'te planlanmış duyarlılık satırı] Çok-fold'lu kaynak klipler

Bu kalem K5-final §11 listesinde **yok**. Ancak hata-analizi §3.2, "K5'te duyarlılık satırı olarak aynen raporlanmalı"
diye bu satırı test açılmadan önce planladı. Bayrak denetiminin (karar.md §4) parçası olarak verildi.

ESC-50'de birkaç kaynak kayıt (src_file) iki fold'a yayılıyor. Bir koşumda bu türden 0–7 test klibinin kaynağı eğitim
alt kümesinde de var: k4 0–3, k8 3–5, k16 6–7 klip/koşum. Bu klipler çıkarıldığında:

| k | D (tam) | D (bu klipler hariç) | H02 acc5 hariç (s0/s1/s2) |
|---|---|---|---|
| 4 | +8.23 | +8.22 | 0.8675 / 0.8685 / 0.8643 |
| 8 | +4.40 | +4.42 | 0.9368 / 0.9414 / 0.9399 |
| 16 | +2.78 | +2.79 | 0.9614 / 0.9604 / 0.9594 |

Etki ≤ 0.02 puan. Etkilenen klipler iki kolda da hemen hemen hep doğru: toplam 34 klip × koşum içinde H02'de 33/34, AST-P'de 33/34 doğru.

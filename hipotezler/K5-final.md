# K5-final — Ön-kayıt: AST-P vs H02 (EAT-AS2M init), k ∈ {4, 8, 16} × 3 seed × resmî 5-fold — TEST KİLİDİ

*Ön-kayıt tarihi: 2026-10-06 (deney-yurutucu; saat = dosya mtime). Bu dosya K5 final koşumlarından (kuyruk `k5-A`,
`k5-B`) ÖNCE yazıldı ve sonradan DEĞİŞTİRİLMEZ. Hash'i `hipotezler/ONKAYIT-K5.sha256`'dadır; aynı dosya beklenti
dosyalarını, kuyruk satırlarını ve analiz betiğini (`scripts/k5_analiz.py`) de kapsar. `rakip_kos.py --test-kilidi`
her koşumun başında bu hash'leri doğrular; biri tutmazsa koşum başlamaz (rc=2). Düzeltme gerekirse yeni dosya
(K5-final-v2) açılır ve makalede beyan edilir. Sonuçlar bu dosyaya değil `sonuclar/k5-final.md` (betik) ve
`sonuclar/karar.md`'ye (deney-tahlilci) yazılır.*

## 0. Bağlayıcı kullanıcı kararları (2026-10-06)
- K4 kapandı (erken geçiş; durma sayacı 1/2). TUT zinciri: AST-P → **H02**. Final = **AST-P (baseline) vs H02**.
- Kollar k ∈ {4, 8, 16} sınıf başına; her biri **3 seed (s0–s2) × resmî 5-fold CV** (test fold'ları açılır).
  Eğitim = `data/splits/lowres_k{K}_s{S}_fold{F}.csv`; dev/iç-val YOK; **seçim yok, son epoch (25) raporlanır.**
- Ana metrik `acc_son_epoch` (5-fold ortalaması) → test kilidinde anahtar **`test_acc_son_epoch`**.
  `acc_ast_protokol` (→ `test_acc_ast_protokol`) yalnız literatür kıyası için ikincil (test-seçimli epoch).
- Tam veri finali YOK. A12 ("her init kendi tarifiyle") kapsam dışı.
- **16 kHz girdi bir kez üretilip dondurulur** (oturum A; `scripts/ses16_donuk.py`, sha256 manifest + toplam parmak
  izi); oturum B aynı paketi Kaggle Dataset'ten okur ve pin ile doğrular (tutmazsa DUR). Oturum A da kendi ürettiği
  zip'ten okur → iki oturumun girdisi bit-bit aynı.
- **Her k kolunda AST-P ve H02 aynı oturumda** koşar (eşleştirme aynı-oturum).

## 1. Tez cümlesi taslağı (sonuç görülmeden; iki dal)
- **A dalı (GEÇTİ, §5):** "AST'nin resmî ESC-50 ince ayar tarifi (lr 1e-5, 25 epoch, batch 48, SpecAugment, warmup yok)
  sabit tutulduğunda, ön-eğitimli init paketini AST-P'den (ImageNet + AudioSet denetimli AST) EAT-base AS-2M'ye (AS-2M
  öz-denetimli + AS-2M denetimli) değiştirmek, sınıf başına k ∈ {…GEÇEN k'ler…} etiketli örnek rejiminde ESC-50 resmî
  5-fold test doğruluğunu +X puan artırır (3 seed, eşleştirilmiş, Holm düzeltmeli p < 0.05); eğitim süresi ~%40, GPU
  belleği ~%64 azalır." Zorunlu sınır: kazanç **init paketine** aittir; "SSL ön-eğitimin etkisi" diye yazılmaz (H04: L1,
  "denetimli adım baskın"; tarif AST-P'nin, EAT'e göre ayarlanmamış).
- **B dalı (GEÇEMEDİ):** "dev (iç-val, k=8) üzerinde +3.6 puan olan init-paketi kazancı resmî test fold'larında
  [k'ler]de ayrım üretmedi / tersine döndü; nedeni …" (mekanizma analizi: seçim iyimserliği, fold zorluğu, k-bağımlılık).

## 2. Kollar, protokol, eşleştirme
| Alan | AST-P (baseline) | H02 |
|---|---|---|
| Köprü komutu | `rakip_kos.py --protokol cv5 --lowres-k K --seed S --folds 1-5 --test-kilidi --ses16-donuk-zorunlu --adim-fold-basi` | aynı + `--varyant h02_eat` |
| Init | `audioset_10_10_0.4593.pth` (HF `MIT/ast-finetuned-audioset-10-10-0.4593@f826b80d` ters dönüşüm; K3 replikasyonu YEŞİL) | HF `worstchan/EAT-base_epoch30_finetune_AS2M@60d61e8b`, sha256 `5fa59385…` (pin), 527-sınıf baş atılır, yeni 50-sınıf baş |
| Ön-uç normalizasyon | −6.6268 / 5.3585 (run_esc.sh) | **as2m −4.268 / 4.569** (H05 ÖLDÜR → as2m) |
| Tarif | `run_esc.sh @31088be` birebir: lr 1e-5, 25 ep, batch 48, freqm 24, timem 96, mixup 0, MultiStepLR 5/1/0.85, warmup yok, Adam | **aynı** (tek değişken: init paketi + zorunlu ön-ucu; H02 kartı) |
| Kimlik (kuyruk varyantı) | `AST-P-k{K}-test` | `H02-k{K}-test` |

- **Veri:** fold F için eğitim = `lowres_k{K}_s{S}_fold{F}.csv` (fold F dışındaki 4 fold'dan sınıf başına K klip; 50·K
  klip), değerlendirme = resmî test fold'u F (400 klip). Köprü her fold'da denetler: alt küme ⊂ cv5 eğitim kümesi, fold F
  yok, sınıf başına tam K, csv `k/seed` sütunları tutarlı.
- **Seed s** = (alt küme `lowres_k{K}_s{s}_fold{F}`, eğitim tohumu `s·1000+F`); s ∈ {0, 1, 2}.
- **Eşleştirme:** AST-P ve H02 aynı (k, s, F) → aynı eğitim alt kümesi, aynı test fold'u, aynı tohum, aynı dondurulmuş
  girdi, **aynı Kaggle oturumu**. Eşleşme sayısı: seed düzeyinde 3, fold düzeyinde 15 (her k için).
- **Seçim yok:** her koşumun 25. epoch'u raporlanır. Erken durdurma/epoch seçimi yok.
- **Girdi:** dondurulmuş 16 kHz paketi (sox, resmî `prep_esc50.py` yolu); kosum başına 2000 dosyanın sha256'sı
  manifest + pin ile doğrulanır; parmak izi `metrics.json → ses16_parmakizi`'nde. Bütün K5 koşumlarında **tek** parmak izi.

## 3. Beklenen yön ve büyüklük (her k için) — [T] tahmin, sonuç görülmeden
Kaynaklar: H00 dev k-eğrisi (fold4 iç-val; tahlil-tur1 §1.1), H02 dev k=8 (n=5; tahlil-tur2 §1.3), K3 tam veri
(fold4 0.9583 vs 5-fold 0.9503 → dev'den teste **≈ −0.8 puan** kayma; hata-analizi §2), EAT tam-veri kendi tarifiyle
0.959–0.960 [L] (tavan). H02/AST-P **hata oranı oranı** dev k=8'de (1−0.949)/(1−0.913) = 0.59; k=4/16'ya taşındı [T].

| k | AST-P test acc5 (beklenen; aralık) | H02 test acc5 (beklenen; aralık) | Δ = H02 − AST-P (puan; nokta; aralık) | gerekçe |
|---|---|---|---|---|
| 4 | 0.78 (0.70–0.85) | 0.86 (0.78–0.92) | **+6** (+2 … +11) | dev H00-k4 0.791 − 0.8; hata-oranı modeli +9'u verir, ancak 125 güncelleme ile EAT'in uyum riski (H02 kartı aşağı risk) noktayı aşağı çeker |
| 8 | 0.905 (0.85–0.935) | 0.94 (0.90–0.96) | **+3.5** (+1 … +6) | dev Δ +3.60, GA [+2.31, +4.89] (n=5); seçim iyimserliği (H02 k=8 dev'de seçildi) küçük bir düşüş getirebilir |
| 16 | 0.93 (0.89–0.95) | 0.95 (0.92–0.965) | **+2** (0 … +4) | hata-oranı modeli 0.959 → EAT tam-veri tavanı (0.96) ile sınırlı |

- Yön: üç k'de de **H02 > AST-P**; büyüklük k küçüldükçe artar (Δ₄ ≥ Δ₈ ≥ Δ₁₆) [T]. Bu sıralama **test edilmez**
  (betimsel; k'ler arası kıyas ön-kayıtlı hipotez değildir).
- Kol içi monotonluk (her kol için k4 < k8 < k16, ortalamada) beklenir.

## 4. Birincil karşılaştırma ve test (bağlayıcı; `scripts/k5_analiz.py` bu kuralı uygular)
1. **Birincil (her k ayrı):** d_s = acc5(H02, k, s) − acc5(AST-P, k, s), s ∈ {0, 1, 2}; acc5 = `test_acc_son_epoch`
   (5 test fold'unun ortalaması, son epoch). **D_k = ort(d_s)**, **eşleştirilmiş t testi, iki yönlü, n = 3 (df = 2)**,
   %95 GA (t).
2. **Çoklu karşılaştırma:** 3 k kolu → **Holm** (m = 3, aile hatası 0.05). Eksik k'nin p'si 1 sayılır (m küçülmez).
3. **İkincil (karar dışı):** fold düzeyi 15 eşleşme (s, F): ort, eşleştirilmiş t p (aynı test fold'u 3 seed'de
   paylaşıldığı için bağımsızlık varsayımı ihlal edilir → p iyimser, yalnız betimsel), yüzdelik bootstrap %95 GA
   (10 000, rng 0), pozitif/negatif eşleşme sayısı.
4. **Literatür kıyası (ikincil):** `test_acc_ast_protokol` (5-fold ortalama eğrisinde en iyi epoch; AST
   `get_esc_result.py`) — test-seçimli olduğu için yalnız "literatürle aynı ölçüt" satırı; karar dışı.
5. **Güç (bilgi):** dev'de tek fold'luk eşleştirilmiş gürültü σ_d = 1.13 puan (H00 plasebo) → 5-fold ortalamasında
   σ_d ≈ 1.13/√5 ≈ 0.50 puan [T, fold'lar arası bağımsızlık varsayımı]. n=3 için MDE (güç 0.80): α=0.05 → **1.56**,
   α=0.05/2 → 2.11, α=0.05/3 → **2.53** puan. Beklenen D_k ile güç (merkezî-olmayan t): +3.6 → 0.92 (α/3);
   +2.0 → 0.55 (α/3) / 0.90 (α=0.05, Holm'un son adımı). k=4'te σ_d daha büyük olabilir [T].
6. Dev → test düşüşü (k=8; seçim iyimserliği) raporlanır: (dev Δ +3.60) − D₈; kol başına dev−test farkı K3'ün
   fold4−5-fold kayması (≈ 0.8 puan) ile kıyaslanır. Betimsel.

## 5. Başarı ölçütü ("A. GEÇTİ", konudan-makale K5) ve pratik marj
- **k başına GEÇTİ:** Holm-düzeltilmiş p_k < 0.05 **ve** D_k ≥ **+1.0 puan** (pratik marj) **ve** o k'de açık kırmızı
  bayrak yok. **TERS:** Holm p_k < 0.05 ve D_k ≤ −1.0. **YETERSİZ:** n < 3. Aksi: **AYRIM YOK**.
- **Genel karar önerisi:** **A** = en az bir k GEÇTİ, hiçbir k TERS değil, açık kırmızı bayrak yok → tez yalnız GEÇEN
  k'lere daraltılır (üçü de GEÇTİ ise "k ∈ {4, 8, 16}"). **B** = hiç GEÇTİ yok veya TERS var → analiz/negatif-sonuç
  makalesi. Kırmızı bayrak açıksa karar denetim bitene kadar **İNCELE**. (C: replikasyon YEŞİL olduğu için yalnız
  kurulum hatası kanıtlanırsa.) Kararı `deney-tahlilci` önerir, **kullanıcı seçer**.
- **Pratik marj = +1.0 puan (gerekçe):**
  1. **Dev etkisinden bağımsız ve muhafazakâr:** dev Δ +3.60, %95 GA [+2.31, +4.89]; marj GA alt ucunun yarısından
     küçük → marj sonuca göre "ayarlanmadı", beklenen etkiyi kendisi elemez.
  2. **Gürültü birimi:** tek fold'luk eşleştirilmiş seed gürültüsü σ_d = 1.13 puan (H00 plasebo). 1 puanın altındaki bir
     fark tek bir eğitimin RNG farkı kadardır; uygulayıcı için ayırt edici değildir.
  3. **Tam veri ölçeği:** ESC-50 tam veride 3×5-fold MDE 1.06–1.42 puan (hata-analizi §2) ve tam veride "görülmemiş
     kadar iyi" eşiği +1.5 (literatür-çıpa §4). Düşük-kaynak rejiminde 1 puandan küçük bir kazanç, doygun tam-veri
     farklarıyla aynı büyüklüktedir; "iyileştirme" iddiasını taşımaz.
  4. **Somut büyüklük:** +1.0 puan = 2000 test klibinde ~20 klip net fark (fold başına ~4).
  5. Marj, istatistiksel eşikten (MDE₃ 1.56–2.53) **küçük** → bağlayıcı kısıt anlamlılıktır; marj yalnız "anlamlı ama
     önemsiz" (çok düşük varyanslı küçük fark) durumunu eler. K4'teki TUT eşiği +0.5 idi; final iddia daha güçlü
     olduğu için marj ikiye katlandı.

## 6. Kırmızı bayraklar (koşum sonrası; tetiklenirse İNCELE = sızıntı/protokol/kurulum denetimi)
| # | Koşul | Eylem |
|---|---|---|
| R-a | Herhangi kol/seed, **k ≤ 8'de 5-fold ort. ≥ 0.975** (kullanıcı); aynı eşik k=16'ya da uygulanır (EAT tam-veri kendi tarifiyle 0.96 [L]) | sızıntı denetimi (eğitim ∩ test klip/src_file, datafile yolları, önbellek imzası, ckpt kaynağı) |
| R-b | **H02 k=4** herhangi seed 5-fold ort. **≥ 0.940** (AST-P tam veri cv5 0.9503'ün 1 puan yakını/üstü) | sızıntı denetimi + ckpt kaynağı (ESC-50 ile ince ayarlı ckpt mi; sha256) |
| R-c | Aynı kol/k'da iki seed'in tahmin tensörleri **bit-bit aynı** (R5) veya bir (k, s) için AST-P ve H02 tahminleri bit-bit aynı | seed bağlanmamış / kol devrede değil → mekanik; o k geçersiz |
| R-d | D_k > tavan: k4 **+13**, k8 **+7.0** (H02 kartı), k16 **+5** puan | "görülmemiş kadar iyi" → İNCELE |
| R-e | Aşağı (kurulum): AST-P seed 5-fold ort. k4 < 0.60, k8 < 0.75, k16 < 0.82; veya D_k < −5 puan | kurulum denetimi (etiket eşlemesi, egitim-csv, ckpt, normalizasyon) |
| R-f | Kol içi monotonluk ihlali > 1 puan (ortalamada k4 > k8 veya k8 > k16) | İNCELE |
| R-g | K5 koşumlarında birden fazla `ses16_parmakizi` | dondurma bozulmuş → eşleştirme geçersiz sayılmaz (aynı-oturum) ama beyan |

İNCELE sonucu **değiştirmez**: ölçülen değerler yazılır. Denetim somut bir hata (kanıtıyla) bulursa düzeltme +
yeniden koşum = **test kilidinin ikinci açılışı** → makalede beyan zorunlu (deney-sözleşmesi D1).

## 7. Kuyruklar ve aşamalar (ön-kayıtlı; beklentiler `kuyruk/k5-A.beklenti.json`, `kuyruk/k5-B.beklenti.json`)
| Kuyruk | Oturum | Aşama 1 duman | Aşama 2 ön-uçuş | Aşama 3 tam | Satır |
|---|---|---|---|---|---|
| `k5-A` | A | k=4 s0 fold1, 2 ep, **iki kol** | k=16 s0 fold1, 25 ep, **iki kol** (önbellekle tam koşuma devredilir) | k=16 s0–s2 × 5 fold, satırlar (s, kol) çiftleri ardışık | 2 + 2 + 6 = 10 |
| `k5-B` | B | k=4 s0 fold1, 2 ep, iki kol (yeni ortam + Dataset okuma yolu) | k=4 s0 fold1, 25 ep, iki kol (devredilir) | k=4 s0–s2, sonra k=8 s0–s2 (çiftler ardışık) | 2 + 2 + 12 = 16 |

- **Kapılar yalnız mekaniktir** (çökme, sonlu, seed/kol farklı, bellek ≤ 14.0 GiB, epoch/fold/k/klip sayısı, ckpt
  yükleme raporu, normalizasyon, dondurulmuş girdi, test kilidi anahtarları) ve **kurulum hatası / sızıntı** sınırları
  (aşağı: şans/kurulum; yukarı: kırmızı bayrak). **Test verisinde yön kapısı yoktur**: H02'nin AST-P'den kötü çıkması
  kuyruğu durdurmaz (yalnız ≥ 10 puanlık, kurulum hatası düzeyindeki ters fark durdurur). Gerekçe: test sonucuna göre
  durdurmak test'e bakarak karar vermek olur.
- Aşama 2'de **iki kol** (kullanıcı metni "bir kolun tek fold'u"; sapma): ek maliyet 0 — fold1 sonuçları önbellekten
  aşama 3'ün s0 satırına devredilir; kazanç: iki kolun 25-epoch yolu ve `kollar_farkli` mekanik kapısı tam koşumdan önce.
- Canlı erken durdurma (`--kural`): NaN, takılma (900 s), progress yok (1200 s), `acc_epoch < 0.10` yalnız fold başına
  45. adımdan sonra (`--adim-fold-basi`; k=4'te AST ep1 0.06–0.08 olduğu için fold başı korunur).
- Satır zaman sınırları ölçülmüş sürelerin ~1.6 katı; 12 sa koruması `K3_SON_TARIH` (başlangıç + 11.4 sa) → fold
  başlamadan süre yetmezse rc=75, tamamlanan fold'lar önbellekte, **devam oturumu aynı satırları** koşar
  (`kaggle_k5.py kos` devam deseni). Devam, yeni arama değildir; komutlar birebir.

## 8. Oturum planı ve bütçe (ölçülmüş sürelerle; tahlil-tur1 §4, tahlil-tur2 §6–§7.4)
Fold başına duvar süresi (dev ile aynı boyut: 50·K eğitim, 400 değerlendirme): AST-P k4 6.4 / k8 8.3 / k16 12.1 dk;
H02 k8 4.8 dk (ölçülen), k4 3.7 / k16 7.0 dk (AST k-oranlarıyla; kötümser ×1.14).
| Oturum | İş | Kuyruk süresi | + kurulum/dondurma | Toplam (kötümser) |
|---|---|---|---|---|
| A | dondurma + k=16 iki kol (30 fold) | ≈ 4.9 sa | ≈ 0.45 sa | **≈ 5.35 sa** (5.6) |
| B | k=4 + k=8 iki kol (60 fold) | ≈ 6.0 sa | ≈ 0.35 sa | **≈ 6.35 sa** (6.65) |
| Toplam | | | | **≈ 11.7 sa** (12.25); rezerv 11.7 + tampon 3.05 = 14.75 |

## 9. Test kilidi beyanı ve yasaklar
- Test kilidi **K5'te bir kez** açılır; açılış = oturum A'nın ilk `--test-kilidi` koşumu; oturum B aynı açılışın
  devamıdır (plan bu dosyada sabit).
- **Test sonucuna bakıp geri dönüp arama YASAKTIR:** tarif, kol, k, seed, epoch, normalizasyon, metrik, eşik, analiz
  kuralı değiştirilmez; yeni varyant/kart açılmaz. Bundan sonra yapılan her ek koşum/arama makalede "test seti şu kararda
  görüldü" diye beyan edilir (D1).
- Eksik/çöken koşumların **aynı komutla** tamamlanması (devam) arama sayılmaz. Bir koşum iki kez başarıyla biterse
  ilk biten kullanılır (analiz betiği yineleneni hata olarak listeler).
- Oturum içinde kuyruk sonuçları yalnız mekanik kapı için okunur; analiz (`k5_analiz.py`) iki oturum bittikten sonra
  yerelde bir kez koşulur.

## 10. Ablasyon ve kapsam
- H02, AST-P'ye göre **tek** değişiklik (init paketi + zorunlu ön-ucu) → finaldeki ablasyon = AST-P kolunun kendisi.
- Ayrıştırmalar dev'de (iç-val) raporlanır, cv5'e taşınmaz: H04 SSL-only (L1, (C) tarif uyumsuzluğu, "AST-P tarifinde"),
  H05 normalizasyon (Δ̄ −0.50). Başarısız denemeler: H01, H03, H04, H05.
- Kapsam dışı: tam veri finali, A12, H06 adım-eşit, ESC-50 dışı veri.

## 11. İkincil metrikler (M7; karar dışı, betimsel)
`egitim_sure_sn`, `mem_tepe_gib_gpu0`, `param_sayisi`, `egitim_kaybi_son_epoch`, sınıf başına doğruluk (`alt_grup`),
softmax-NLL/ECE ve Z1 kümesi (tahlilci; `preds_fold*.npz`), `test_acc_ast_protokol`, dev → test düşüşü.

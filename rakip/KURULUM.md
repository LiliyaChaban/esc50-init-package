# KURULUM — Rakip: AST-P (Audio Spectrogram Transformer, ImageNet + AudioSet init) · ESC-50

*rakip-kurucu · K3 · 2026-10-05*

## 1. Künye (R1)
| | |
|---|---|
| Makale | Gong, Chung, Glass. *AST: Audio Spectrogram Transformer.* Interspeech 2021, doi:10.21437/Interspeech.2021-698 |
| Resmî kod | https://github.com/YuanGongND/ast (BSD-3-Clause; tag veya release yok) |
| **Pinli commit** | `31088be8a3f6ef96416145c4b8d43c81f99eba7a` (2023-05-21, "release demo", master'ın son commit'i) → `rakip/ast/` |
| Tarif | `egs/esc50/run_esc.sh` (AST-P: `imagenetpretrain=True`, `audiosetpretrain=True`, `lr=1e-5`) |
| Özet betiği | `egs/esc50/get_esc_result.py` (değiştirilmeden çalıştırılır) |
| ESC-50 verisi | karolpiczak/ESC-50 commit `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6`; `scripts/veri_hazirla.py` içerik ve split parmak izini doğrular |
| AudioSet checkpoint | `audioset_10_10_0.4593.pth` (0.4593 mAP, ağırlık ortalamalı). Kaynak sırası ve kanıt için §6 |
| Resmî log (çıpa) | `rakip/ast/egs/esc50/exp/test-esc50-f10-t10-pTrue-b48-lr1e-5/`: 25 epoch; 5-fold son epoch ortalaması **0.956**; get_esc_result en iyi epoch (22) **0.9575**; epoch süresi 79–89 s (4× TITAN) |
| Rakibe dokunma (R2) | Kaynak değişikliği yok. Çalışma zamanı müdahaleleri → `rakip/YAMALAR.md` (Y1–Y5; Y5 = bellek, 2026-10-05 teşhis iadesi) |

## 2. Dosya haritası
| Yol | Görev |
|---|---|
| `rakip/ast/` | Resmî kod, pinli, **dokunulmaz**. `pretrained_models/audioset_10_10_0.4593.pth` README'nin tarif ettiği yerdir (`*.pth` depo `.gitignore`'unda) |
| `scripts/rakip_kos.py` | Metrik köprüsü: pin/temizlik denetimi, 16 kHz, AST json datafile'ları, fold başına alt süreç, `result.csv` + tahmin ayrıştırma, `get_esc_result.py`, `metrics.json` / `preds*.npz` / `preds.csv` / `egriler.json` / `kosum_bilgi.json`, fold önbelleği, son tarih |
| `scripts/ast_baslat.py` | `src/run.py`'yi `runpy` ile değiştirmeden çalıştırır; Y1–Y5 müdahaleleri, `progress.json` (Y5: epoch başına GPU tepe belleği) |
| `scripts/ast_ckpt_hazirla.py` | AudioSet checkpoint'i: Dropbox (resmî) → HF aynasından kayıpsız ters dönüşüm (yedek) |
| `scripts/kaggle_k3.py`, `colab/k3_baseline_kaggle.ipynb`, `colab/KAGGLE-TALIMAT.md` | Kaggle 2×T4 akışı |
| `scripts/ws_kod_paketle.py` → `colab/ws_kod.zip` | Kaggle Dataset paketi (kod, split, kuyruk, SK betikleri; ses ve ağırlık yok) |
| `kuyruk/k3-baseline.jsonl`, `kuyruk/k3-baseline.beklenti.json` | v1 kademeli kuyruk. Kaggle'da koşuldu, aşama 2'de OOM ile durdu (§10). **Yeniden koşulmaz** |
| `kuyruk/k3-baseline-v2.jsonl`, `kuyruk/k3-baseline-v2.beklenti.json` | **Geçerli** kuyruk (6 satır): duman 2 epoch (epoch geçişi) + Y5. Beklenti koşumdan önce yazıldı; aşama 2 ve 3 kuralları v1 ile birebir aynı |

## 3. Kurulum komutları (kopyala-çalıştır)

### 3a. Ölçüm ortamı — Kaggle 2×T4 (öğrenci)
Adım adım anlatım `colab/KAGGLE-TALIMAT.md`'de. Defter (`colab/k3_baseline_kaggle.ipynb`) şunları yapar:
```bash
git clone -q https://github.com/YuanGongND/ast.git ws/rakip/ast && git -C ws/rakip/ast checkout -q 31088be8a3f6ef96416145c4b8d43c81f99eba7a
python scripts/kaggle_k3.py ortam    # 2 GPU assert; pip install --no-deps timm==0.4.5 wget==3.2; apt-get install sox; ortam raporu; pip freeze
python scripts/kaggle_k3.py veri     # veri_hazirla.py --hedef /tmp/esc50_veri --zip-sil (rc!=0 → DUR); ast_ckpt_hazirla.py; 16 kHz (sox)
python scripts/kaggle_k3.py kos      # _sk/kuyruk.py --kok . kos $K3_KUYRUK --kademeli  (vars. k3-baseline-v2; devam: k3-baseline-v2-devamN)
python scripts/kaggle_k3.py paketle  # kosum.py durum + /kaggle/working/runs_k3v2.zip
```
Kaggle'da torch ve torchaudio **imajda ne varsa o** kullanılır (sürümler `env/kaggle/requirements-kaggle.lock`'a ve
her koşumun `kosum_bilgi.json`'una yazılır). Yalnız `timm==0.4.5` (AST kodu bu sürümü assert ediyor) ve `wget==3.2`
pinlenir.

### 3b. Yerel akış testi ortamı (yalnız kod doğruluğu; ÖLÇÜM DEĞİL)
```bash
cd <WS>
git clone https://github.com/YuanGongND/ast.git rakip/ast && git -C rakip/ast checkout 31088be8a3f6ef96416145c4b8d43c81f99eba7a
python -m venv env/.venv          # Python 3.14.3 (Windows); torch 2.11 cp314 CPU tekerleği var
env/.venv/Scripts/python -m pip install torch==2.11.0 torchaudio==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
env/.venv/Scripts/python -m pip install timm==0.4.5 wget==3.2 scikit-learn scipy soundfile safetensors
env/.venv/Scripts/python -X utf8 scripts/ast_ckpt_hazirla.py
env/.venv/Scripts/python -X utf8 scripts/rakip_kos.py --seed 0 --yerel-akis --cikti <scratch>/metrics.json
```
`pip freeze` çıktısı: `env/requirements.lock`.

### 3c. Köprünün kullanımı
```bash
python scripts/rakip_kos.py --seed S --folds 1-5 --protokol cv5 --cikti {RUN_DIR}/metrics.json   # replikasyon (aşama 3)
python scripts/rakip_kos.py --seed S --duman  --cikti {RUN_DIR}/metrics.json                     # fold1, 1 epoch (v1)
python scripts/rakip_kos.py --seed S --duman --duman-epoch 2 --cikti {RUN_DIR}/metrics.json      # fold1, 2 epoch (v2: epoch geçişi)
python scripts/rakip_kos.py --seed S --onucus --cikti {RUN_DIR}/metrics.json                     # fold1, 25 epoch
python scripts/rakip_kos.py --seed S --protokol dev [--egitim-csv data/splits/lowres_k8_s0_dev.csv] --cikti ...  # K4
python scripts/rakip_kos.py ... --ayar freqm=48 --ayar timem=192    # K4 varyantı: tarif sapması, metrics.tarif_sapmasi=1
python scripts/rakip_kos.py ... --deg-batch 48                      # Y5d YEDEK (varsayılan KAPALI; açılırsa P11, metrics.deg_batch_sapmasi=1)
```

## 4. Tarif eşleme (R3) — `run_esc.sh` → köprü (`TARIF` sözlüğü, birebir)
| Parametre | run_esc.sh / kod | Köprü |
|---|---|---|
| model / dataset / n_class | ast / esc50 / 50 | aynı |
| imagenet_pretrain / audioset_pretrain | True / True | aynı |
| lr | 1e-5 (AudioSet init) | aynı |
| n-epochs | **25** | **25** (duman: v1'de 1, v2'de 2 epoch; yalnız aşama 1) |
| batch-size | 48 (4 GPU DataParallel) | **48** (2 GPU DataParallel, 24/GPU) |
| freqm / timem / mixup | 24 / 96 / 0 | aynı |
| fstride / tstride / audio_length | 10 / 10 / 512 → 600 yama | aynı (log: `number of patches=600`) |
| dataset_mean / dataset_std | −6.6268077 / 5.358466 | aynı |
| noise / warmup / bal | False / False / none | aynı |
| loss / metrics | CE / acc | aynı |
| lrscheduler start/step/decay | 5 / 1 / 0.85 (MultiStepLR) | aynı |
| optimizer | Adam, wd 5e-7, betas (0.95, 0.999); AMP | aynı (kod değişmedi) |
| save_model | False | aynı |
| ortam | `CUDA_CACHE_DISABLE=1` | aynı |
| değerlendirme | her epoch test fold'u (`--data-val`) | aynı |
| özet | get_esc_result.py (5-fold ortalamasında en iyi epoch) | aynı betik çalıştırılır; köprü hesabıyla eşitliği denetlenir (`acc_ast_protokol_get_esc_result_esit=1`) |
| parametre sayısı | log: 87.295 M | yerel akış testinde 87.295 M (87 295 234) |

## 5. Protokol farkları (yalnız gerçekten var olanlar)
| # | Kalem | Resmî | Bizim | Gerekçe | Beklenen etki / kayıt |
|---|---|---|---|---|---|
| P1 | Epoch | makale metni **20**; run_esc.sh ve resmî log **25** | **25** | Repo tarifi ve 95.75 logu 25 epoch'la üretilmiş (çıpa §1) | Makaledeki 95.6 değeri 20 epoch'la elde edilmişse küçük fark olabilir. Kapı üst sınırı 25 epoch'luk resmî log |
| P2 | Donanım ve paralellik | 4× GTX TITAN 12 GB, DataParallel (12/GPU) | Kaggle 2× T4 16 GB, DataParallel (24/GPU) | Kullanıcı kararı (orkestrasyon Kararlar); global batch 48 korunur | ViT'te BatchNorm yok → gradyan matematiksel olarak aynı, yalnız kayan nokta sırası değişir; ≈0. `metrics.gpu_sayisi`, `cihaz` |
| P3 | Yazılım sürümleri | torch 1.8.1, torchaudio 0.8.1, numpy 1.20.3, sklearn 0.24.2 (requirements.txt) | Kaggle imajındaki torch/torchaudio/numpy/sklearn; **timm 0.4.5 aynı** | torch 1.8.1 güncel Python/CUDA'da kurulamaz | AMP ve cuDNN çekirdek farkları seed gürültüsü düzeyinde. Sürümler `kosum_bilgi.json → fold_bilgi.*.surumler` |
| P4 | 16 kHz'e indirme aracı | `sox <wav> -r 16000` (prep_esc50.py) | Önce **sox** (apt ile kurulur → birebir). Kurulamazsa `torchaudio.functional.resample` + PCM16 yuvarlama | Aynı aracı kullanmak | sox kullanılırsa fark yok. Yedekte filtre farkı 8 kHz yakınında ve sox'un otomatik dither'ı yok; çok küçük. `metrics.resample_sox`, `audio_16k/.hazir.json` |
| P5 | Wav okuma | `torchaudio.load` (sox_io) | Aynı; torchaudio ≥2.9'da torchcodec yoksa `soundfile` (Y1) | torchaudio API değişikliği | PCM16'da değerler aynı (int16/32768). `metrics.ses_shim` |
| P6 | AudioSet checkpoint kaynağı | Dropbox (kod içi bağlantı) | Dropbox çalışırsa resmî dosya. **2026-10-05'te iki Dropbox bağlantısı da "Link Temporarily Disabled" döndürdü** → HF aynası `MIT/ast-finetuned-audioset-10-10-0.4593@f826b80d`'den kayıpsız ters dönüşüm | Resmî bağlantı erişilemiyor | Kullanılan tüm tensörler aynı (§6). `metrics.ckpt_hf_ters_donusum` |
| P7 | Tohum | Hiç ayarlanmıyor | `seed*1000+fold` (random/numpy/torch/cuda) | R5; seed tekrarları kontrollü olsun | Dağılım aynı; tekrarlanabilirlik artar |
| P8 | DataLoader işçi sayısı | `-w` geçilmez → 32 | `min(8, CPU)` (Kaggle'da 4) | Kaggle'da 4 vCPU var; 32 işçi bellek riski taşır | Yalnız artırma RNG akışının işçilere dağılımı değişir; protokol aynı |
| P9 | Veri indirme ve datafile | prep_esc50.py pinsiz `master.zip` indirir ve json yazar | ESC-50 `33c8ce9` (veri_hazirla.py hash doğrulamalı); json'u köprü yazar: aynı etiket haritası (`esc_class_labels_indices.csv`), aynı sıra (dosya adı = esc50.csv sırası), aynı `/m/07rwjNN` biçimi | Veri pini (R1) | Yok. `33c8ce9` sonrası master'da yalnız README değişti |
| P10 | Model dosyaları | Her epoch `audio_model.N.pth` diske yazılır ve kalır | Yazılır; bir sonraki epoch'ta silinir (Y3b) | Disk (44 GB) | Yok (`wa=False`, dosya okunmaz) |
| P11 | Değerlendirme batch'i (**KOŞULLU — varsayılan KAPALI, hiçbir kuyruk satırında açık değil**) | `batch_size*2` = 96 | Yalnız `--deg-batch N` / `K3_DEG_BATCH=N` verilirse N | Y5d yedeği. Yalnız Y5a/b'ye rağmen değerlendirme sonrası OOM sürerse ve şef karar verirse açılır | `acc`, `mAUC` ve tahminler değişmez (eval modunda örnek başına; yerel ölçüm: en büyük olasılık farkı 1.8e-7, argmax aynı). `valid_loss` sütunu değişir (batch ortalamalarının ortalaması). `metrics.deg_batch`, `deg_batch_sapmasi` |

**Y5 bir protokol farkı değildir (yalnız not).** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` ve
değerlendirme sonrası `gc.collect()` + `torch.cuda.empty_cache()` yalnız belleğin yerleşimini değiştirir. Hesap,
veri sırası ve RNG akışları aynı kalır (gerekçe ve yerel kanıt: YAMALAR.md Y5). Batch 48 ve değerlendirme batch'i
96 resmî tarifle aynıdır. Resmî 4×TITAN ortamında bu ayar yoktu. Orada 12 GB kartta GPU başına 12 örnek vardı;
bizde 16 GB kartta GPU başına 24 örnek var. Bu durum zaten P2'de kayıtlı.

Farklı OLMAYANLAR (sessizce kalmasın diye açıkça yazıldı): lr ve çizelgesi, epoch (25), batch (48), SpecAugment
(24/96, yalnız eğitimde), mixup kapalı (tarifte de 0), normalizasyon istatistiği (resmî sabitler; tüm ESC-50'den
hesaplandığı varsayılır, literatur-cipa §5.6 — replikasyon için korunur), AMP, Adam, değerlendirme kümesi, fold
tanımları (resmî; 4 src_file / 9 klip fold-arası durumu resmî veride de var), 3 tekrar × 5 fold.

## 6. AudioSet checkpoint kanıtı
- Resmî bağlantılar (2026-10-05 20:16): `dropbox.com/s/cv4knew8mvbrnvq/audioset_0.4593.pth` ve
  `dropbox.com/s/ca0b1v2nlxzyeb4/audioset_10_10_0.4593.pth` → ~199 kB HTML, başlık
  "Dropbox - Link Temporarily Disabled". `ast_ckpt_hazirla.py` torch arşivi olmayan yanıtı reddeder.
- Yedek: HF `MIT/ast-finetuned-audioset-10-10-0.4593`, revizyon `f826b80d28226b62986cc218e5cec390b1096902`,
  `model.safetensors` sha256 `ae0c1e2a…924d` (HF API lfs.oid ile eşleşti). Bu dosya transformers'ın resmî
  `convert_audio_spectrogram_transformer_original_to_pytorch.py` betiğiyle **aynı Dropbox .pth'den** üretilmiştir.
  Betik ad değiştirir, qkv'yi q/k/v'ye böler ve `module.v.head*`/`module.v.head_dist*` anahtarlarını atar.
  `ast_ckpt_hazirla.py` bunu tersine çevirir ve AST'nin kendi iç modeliyle (`ASTModel(label_dim=527, input_tdim=1024)`)
  anahtar/şekil denetimi yapar: eksik yalnız bu 4 anahtar, artan 0. Bu 4 tensör forward'da kullanılmaz;
  AST zaten `strict=False` ile yüklüyor.
- Kurulan dosya: sha256 `5deb90af…c07d`, tensör parmak izi `ee86fe1c…5c86`. İki kurulumda bayt bayt aynı çıktı.
- Sağlık kontrolü (yerel, 527 sınıflı AudioSet başlığı, AudioSet normalizasyonu): `1-100032-A-0` (dog) → Bark/Animal/Dog;
  `1-100038-A-14` (chirping_birds) → Bird; `1-115545-A-48` (fireworks) → Explosion; `1-17367-A-10` (rain) → Rain.
- Kaggle'da Dropbox yeniden açılmışsa resmî dosya kullanılır. `python scripts/ast_ckpt_hazirla.py --karsilastir`
  HF ters dönüşümüyle bit-bit eşitliği `env/ast_ckpt_kaynak.json → dropbox_hf_bitbit_ayni` alanına yazar.

## 7. Metrikler ve test kilidi
- **cv5 (bu replikasyon):** Değerlendirme kümesi resmî CV test fold'udur. AST ve literatür buna "validation" der.
  Bu bir baseline replikasyonudur: tarif sabit, hiçbir seçim yapılmıyor (AST'nin kendi epoch seçimi hariç).
  `metrics.json`: `acc_ast_protokol` (get_esc_result.py; **test-seçimli**, yalnız replikasyon kapısı ve literatür kıyası),
  `acc_ast_protokol_epoch`, `acc_son_epoch` (25. epoch; temiz, ana metrik), fold başına `acc_son_epoch_foldF` ve
  `acc_ast_protokol_foldF`, `acc_son_epoch_fold_std`, `egitim_sure_sn`, `cihaz`, `param_sayisi`, `alt_grup`
  (sınıf başına son epoch doğruluğu). `val_` öneki **yoktur**, çünkü bu küme iç-validation değil, resmî test fold'udur.
  Kapı `--metrik acc_ast_protokol` ile koşar.
- **dev (K4):** eğitim fold 1–3, `val_*` = fold 4. Fold 5 (`kilitli_test`) köprü tarafından **hiç yüklenmez**,
  `test_kilitli.json` da üretilmez (K5'te ayrı koşum).
- Yan dosyalar: `preds_foldF.npz` (25 epoch × 400 × 50 sigmoid çıktısı, hedef, dosya), `preds.csv` (K3.5 için
  son epoch ve AST-epoch tahmini, satır başına), `egriler.json` (epoch başına `result.csv` sütunları),
  `ast_cikti/` (get_esc_result.py çıktıları), `kosum_bilgi.json` (tarif, tohumlar, sürümler, müdahaleler, ckpt, 16 kHz).

## 8. Duman ve akış testleri (yerel, CPU; ölçüm DEĞİL)
| Test | Sonuç |
|---|---|
| `--yerel-akis` (cv5 fold1, 8+8 klip, batch 2, 1 epoch) | rc 0, 50 s; parametre 87 295 234 (resmî log 87.295 M); 600 yama; Y1 (torchcodec yok) ve Y2 devrede; `progress.json`, `preds.csv`, `egriler.json` yazıldı |
| `--yerel-akis --folds 1-5 --ayar n-epochs=2 --yerel-onbellek` | rc 0, 4 dk 16 s; `get_esc_result.py` = köprü (`acc_ast_protokol_get_esc_result_esit=1`); 2. çalıştırmada 5/5 fold önbellekten geldi |
| `K3_SON_TARIH=now+60s` | rc 75 ERTELENDİ, `ertelendi.json` yazıldı |
| `--protokol dev --yerel-akis` | rc 0; `val_acc*` anahtarları; kilitli fold yüklenmedi |
| Beklenti kuralları (sahte damgalarla) | Aşama 1–3 kuralları `beklenti_kontrol.py` ile ayrıştı |
| Kaggle devam mantığı (sahte damgalarla) | Kalan seed → `k3-baseline-devam1` (yalnız aşama 3 satırları birebir) |
| Y5, 2026-10-05: `--yerel-akis --duman --duman-epoch 2` (8+8 klip, batch 2) | rc 0, 1.6 dk. **Epoch 1 → değerlendirme → epoch 2 geçişi tamam.** `result.csv` 2 satır, `egriler.json` 2 epoch. Y5 env (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) alt sürece geçti. CUDA yokken empty_cache ve ölçüm sessizce atlandı (`mem_*` anahtarı yok, `y5.cuda=false`) |
| Y5d yedeği: aynı komut + `--deg-batch 3` | rc 0. `train_loss` iki epoch'ta da bit-bit aynı. Olasılık farkı en çok 1.8e-7, argmax aynı. Yalnız `valid_loss` farklı. `deg_batch_sapmasi=1` |
| Y5c ölçüm dalı (sahte `torch.cuda`, 2 GPU) | `bellek_epoch`, `mem_tepe_gib_gpu0/1`, `mem_rezerve_*`, `mem_toplam_*` ve `y5_expandable_dogrulandi` alanları doğru yazıldı. `[Y5]` log satırı düştü |

Asıl duman testi Kaggle'da kuyruğun 1. aşamasıdır. v1'de bu 2× T4'te tam batch 48 ile fold1'de 1 epoch'tu
(seed 0 ve 1; geçti: 0.7725 / 0.77). Ancak epoch geçişini kapsamıyordu. v2'de fold1'de **2 epoch** koşulur.
GPU0 tepe belleği ≤ 14.0 GiB şartı aranır.

## 9. Süre ve donanım (R6)
- Tahmin (kuyruk süresi): duman 2 × ~3 dk; ön-uçuş 1 fold × 25 epoch ≈ 20–35 dk; tam koşum 3 seed × 5 fold
  (seed 0'ın fold1'i ön-uçuştan önbellekle gelir; 14 fold) × 25 epoch × 45–90 s ≈ **4.5–8.5 sa**.
  Kurulum (pip, sox, ESC-50 616 MB, HF 346 MB, 16 kHz) ≈ 15–20 dk. Toplam ≈ **5–9 saat oturum süresi**.
  Not: 2 GPU kullanıldığı için cihaz-saati bunun iki katıdır (≈10–18 T4-saati). Bütçe hesabı için şefe bildirildi.
- **v1 oturumu (Kaggle, 2026-10-05):** Kurulum ve ardından kuyruk 174 s sürdü (duman 2 × ~54 s, ön-uçuş 59 s,
  sonra OOM). Ölçülen epoch süresi **~45 s** (eğitim + değerlendirme, 2×T4). Resmî 4×TITAN'da bu süre 79–89 s.
- **v2 tahmini (ölçülen 45 s/epoch ile):** duman 2 × ~2.5 dk, ön-uçuş ~20 dk. Tam koşum 14 fold × 25 × 45 s
  ≈ 4.4 sa; fold başına başlatma payıyla **≈ 4.5–5 sa**. Kurulumla birlikte toplam **≈ 5–6 sa**
  (≈ 10–12 T4-saati), tek oturumda 11.4 sa sınırının altında.
- **Gerçekleşen toplam süre:** _Kaggle v2 dönüşünde doldurulacak_ (`kosum.py durum`, `metrics.egitim_sure_sn`,
  `runs/kuyruklar/*.KUYRUK.done → sure_sn`).

## 10. Bilinen riskler
- **Bellek (GERÇEKLEŞTİ, v1):** Batch 48 / 2×T4 epoch 1'de sığdı. Ön-uçuşta epoch 2'nin ilk backward'ında GPU0'da
  parçalanma kaynaklı OOM oluştu (ayrılmış ama boş 1.51 GiB, istenen 400 MiB). Kök neden ve düzeltme için
  YAMALAR.md Y5 ve `gunluk/deney-gunlugu.md` arıza tablosuna bakın. Y5 sayısal olarak nötrdür, batch 48/96 korunur.
  Marj artık ölçülüyor (`mem_tepe_gib_gpu0`, `mem_marj_gib_gpu0`), v2 dumanı da ≤ 14.0 GiB şartı koyuyor.
  Y5'e rağmen OOM sürerse sıradaki seçenekler şunlardır: önce Y5d (değerlendirme batch'i; yalnız `valid_loss`
  sütununu etkiler, P11). O da yetmezse gerçek bir protokol kararı gerekir (eğitim batch'i veya gradyan biriktirme;
  kodda yok). Bu karar kullanıcıya gider.
- **Dropbox:** bağlantı geçici olarak kapalı. HF yedeği bağımsız bir kaynaktır.
- **Kaggle 12 sa sınırı:** son tarih koruması (`K3_SON_TARIH` = oturum başı + 11.4 sa) yeni fold başlatmaz (rc 75).
  Tamamlanan fold'lar `onbellek/` altında kalır. Devam oturumu kalan seed'leri `k3-baseline-devamN` kuyruğuyla bitirir.

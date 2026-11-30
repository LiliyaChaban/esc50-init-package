# YAMALAR — AST (YuanGongND/ast @ 31088be8a3f6ef96416145c4b8d43c81f99eba7a)

**Kaynak dosya değişikliği: YOK.** `rakip/ast/` içinde hiçbir izlenen dosya değiştirilmedi.
`scripts/rakip_kos.py` her koşumun başında `git -C rakip/ast rev-parse HEAD` komutunun pin'e eşit
olduğunu ve `git status --porcelain --untracked-files=no` çıktısının boş olduğunu denetler.
İkisinden biri tutmazsa koşum başlamaz (R1/R2). `rakip/ast/pretrained_models/` altına konan
`audioset_10_10_0.4593.pth`, resmî README'nin tarif ettiği yerdir ve depo `.gitignore`'unda `*.pth` kapsamındadır.

Aşağıdaki müdahalelerin hepsi **çalışma zamanında** ve **kaynak dosyanın dışında** uygulanır:
`scripts/ast_baslat.py`, resmî `src/run.py`'yi `runpy` ile aynı süreçte çalıştırır ve müdahaleleri
`run.py` başlamadan önce kurar. Her müdahale için kaynak dosyada aynı etkiyi verecek diff ve gerekçe aşağıda.
Y5 (bellek) için alt sürecin ortamı da `scripts/rakip_kos.py` tarafından kurulur. Hangi müdahalenin devreye girdiği her fold için `runs/<id>/kosum_bilgi.json → fold_bilgi.<fold>.mudahaleler`
alanına, metrik düzeyindeki bayraklar da `metrics.json`'a (`ses_shim`) yazılır.

---

## Y1 — `torchaudio.load` → `soundfile` (KOŞULLU: yalnız `torchaudio.load` çalışmıyorsa)

**Belirti (yerelde ölçüldü, 2026-10-05):** torchaudio 2.11.0'da `torchaudio.load(...)` şu hatayı veriyor:
`ImportError: TorchCodec is required for load_with_torchcodec`. torchaudio 2.9'dan beri yükleme torchcodec'e devredildi.
**Davranış:** `ast_baslat.py --ses-shim oto` ilk test klibinde `torchaudio.load`'u yoklar. Çalışıyorsa
müdahale yapılmaz ve iki yükleyicinin maksimum farkı kaydedilir (`torchaudio_load_vs_soundfile_maks_fark`).
Çalışmıyorsa `torchaudio.load` aşağıdaki fonksiyonla değiştirilir.
**Sayısal eşdeğerlik:** ESC-50 klipleri 16-bit PCM'dir. torchaudio 0.8.1 `sox_io` (`normalize=True`) ve
`soundfile.read(dtype='float32')` ikisi de `int16/32768` float32 döndürür, şekil `[C, T]`. AST yalnız
`filename` argümanını kullanır.

```diff
--- a/src/dataloader.py
+++ b/src/dataloader.py   (çalışma zamanı eşdeğeri; dosya DEĞİŞMEZ)
@@ class AudiosetDataset._wav2fbank
-            waveform, sr = torchaudio.load(filename)
+            veri, sr = soundfile.read(filename, dtype="float32", always_2d=True)   # [T, C]
+            waveform = torch.from_numpy(veri.T)                                     # [C, T]
```

## Y2 — `os.uname` (YALNIZ Windows yerel akış testi)

`run.py` ilk satırında `os.uname()[1]` ile makine adını yazdırır. Windows'ta `os.uname` yoktur.
Bu müdahale tüm import'lardan sonra, `run.py`'den hemen önce ve yalnız `os.uname` yoksa yapılır.
Linux/Kaggle'da hiç devreye girmez.

```diff
--- a/src/run.py   (çalışma zamanı eşdeğeri)
-print("I am process %s, running on %s: starting (%s)" % (os.getpid(), os.uname()[1], time.asctime()))
+print("I am process %s, running on %s: starting (%s)" % (os.getpid(), platform.node(), time.asctime()))
```

## Y3 — Enstrümantasyon (sayısal etkisi yok)

`traintest` modülü içe aktarıldıktan sonra üç ad değiştirilir. `run.py`, `from traintest import train, validate`
ile bu sarmalanmış adları alır. `train()` ise `validate`'i modül genelinden çağırdığı için sarmalayıcıya ulaşır.

(a) **Kayıp kaydı:** `traintest.nn` bir vekil nesneyle değiştirilir. Bu nesnenin `CrossEntropyLoss` özelliği
`torch.nn.CrossEntropyLoss`'un bir alt sınıfıdır. `forward` aynı sonucu döndürür ve yalnız
`torch.is_grad_enabled()` iken (yani eğitim adımında) kaybı `{RUN_DIR}/progress.json`'a yazar.
`kosum.py --kural` canlı NaN ve şans düzeyi denetimini bu dosyadan yapar. AST zaten her adımda
`loss.item()` çağırdığı için ek eşitleme maliyeti yok. `isinstance(loss_fn, torch.nn.CrossEntropyLoss)` doğru kalır.
Diğer bütün `nn.*` erişimleri `torch.nn`'e yönlendirilir.

(b) **Tahmin kopyası ve disk:** `validate(epoch=e)` döndükten sonra `predictions/predictions_e.csv` kopyalanır.
AST bu dosyayı bir sonraki epoch'ta `validate_ensemble` içinde siliyor. Kopyalama K3.5 hata analizi ve
epoch eğrisi için gerekiyor. Ayrıca `models/audio_model.<e-1>.pth` silinir. `wa=False` olduğu için bu dosya
hiç okunmaz. Silinmezse 25 epoch × 5 fold × ~350 MB ≈ 44 GB birikir ve Kaggle'ın 20 GB çıktı sınırını aşar.
`best_audio_model.pth` ve `best_optim_state.pth` fold bitince köprü tarafından silinir. Raporlama `result.csv`
ve tahminlerden yapılır.

(c) **Kayıt:** `train()` sarmalanır ve parametre sayısı, örnek/adım sayısı, GPU adları ve süre kaydedilir.

```diff
--- a/src/traintest.py   (çalışma zamanı eşdeğeri)
@@ def train(...)
+    bilgi.update(param_sayisi=..., gpu_adlari=..., adim_per_epoch=len(train_loader))
@@
-        loss_fn = nn.CrossEntropyLoss()
+        loss_fn = KayitCE()            # class KayitCE(nn.CrossEntropyLoss): forward = super().forward + progress kaydı
@@ while epoch < args.n_epochs + 1:
         stats, valid_loss = validate(audio_model, test_loader, args, epoch)
+        copy(f"{exp_dir}/predictions/predictions_{epoch}.csv", tahmin_dizini)
+        os.remove(f"{exp_dir}/models/audio_model.{epoch-1}.pth")      # wa=False: hiç okunmaz
+        yaz_progress(epoch, acc=stats[0]['acc'])
```

## Y4 — Tohum bağlama

Resmî kodda hiçbir yerde tohum ayarlanmıyor (`run.py`, `traintest.py`; literatur-cipa.md §5.8). Bu durumda seed
tekrarları kontrolsüz kalır ve R5 sağlanamaz. Fold F ve koşum seed'i s için alt süreç tohumu `s*1000+F`'dir.
torch ≥1.9'da DataLoader işçileri `random`/`torch`/`numpy` tohumlarını ana süreçteki torch RNG'sinden türetir.
Bu sayede maskeleme (`FrequencyMasking`/`TimeMasking`, torch RNG) ve karıştırma da bağlanmış olur.
`cudnn.deterministic` açılmadı: resmî kod açmıyor, açmanın hız bedeli var ve GPU atomik işlemleri yüzünden
bit-bit tekrarlanabilirlik hedeflenmiyor.

```diff
--- a/src/run.py   (çalışma zamanı eşdeğeri; argparse'tan önce)
+random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
```

## Y5 — Bellek: allocator ayarı, değerlendirme sonrası önbellek boşaltma, ölçüm (sayısal etkisi yok)

*Eklendi: 2026-10-05, K3 teşhis iadesi 1/2. Kuyruk `k3-baseline-v2`'den itibaren her koşumda devrede.*

**Belirti (Kaggle 2×T4, `runs/20261005-181817_baseline_onucus_s0/stdout.log`):** Ön-uçuşta epoch 1 eğitim ve
değerlendirme bitti (acc 0.7725). Epoch 2'nin **ilk** adımının `scaler.scale(loss).backward()` çağrısında
`torch.OutOfMemoryError` oluştu: GPU0 toplam 14.56 GiB, PyTorch'un ayırdığı 12.47 GiB, **ayrılmış ama boş 1.51 GiB**,
istenen 400 MiB, serbest 382 MiB (`progress.json`: adim 35 = epoch 1'in 34 adımı + 1). Hata mesajı da
`expandable_segments:True` öneriyor. Aynı tarifle epoch 1'in 34 adımı (33 tam batch) sorunsuz geçmişti.

**Kök neden:** Bellek parçalanması (fragmentation). Toplam bellek yetiyor, ama tek parça 400 MiB'lık boş blok yok.
- Epoch 1'in 34 adımı aynı çalışma kümesiyle (parametre, gradyan, Adam durumu, aktivasyonlar) geçti.
  Epoch 2'nin ilk adımı aritmetik olarak epoch 1'in 2.–34. adımlarıyla aynı belleği ister.
  Aradaki tek fark, araya giren değerlendirmenin allocator'da bıraktığı blok düzenidir. Bu durumda ne sızıntı vardır
  ne de çalışma kümesi büyümüştür.
- `run.py:129-131` değerlendirme loader'ını `batch_size*2` = 96 ile kurar (GPU başına 48 örnek). `ASTModel.forward`
  `@autocast()` ile sarılıdır (`models/ast_models.py:164`), `validate` de `no_grad` altında çalışır. Bu yüzden
  değerlendirmenin tepe noktası eğitimden **düşüktür**, OOM'un kendisi değerlendirmede oluşmaz. Ancak eğitimden
  farklı boyutlarda bloklar (48 örneklik attention/MLP tamponları) önbellekte kalır. Epoch 2'nin aktivasyonları bu
  blokları bölerek yerleşir. Backward'daki 400 MiB'lık istek (≈ 24×12×602²×4 B, eğitimdeki attention-skor gradyanı)
  bitişik yer bulamaz. Allocator yeniden denemeden önce yalnız **tamamen boş** segmentleri bırakabilir.
  Kısmen dolu segmentlerdeki 1.51 GiB'a ulaşamaz.
- GPU0'daki fazla yükün kaynağı DataParallel'de çıktıların toplanması **değildir** (24×50 logit, ihmal edilebilir).
  Fazla yük, ana parametreler (fp32 ~0.33 GiB), indirgenmiş gradyanlar (~0.33 GiB) ve Adam durumudur (~0.65 GiB).
  Bunlar yalnız GPU0'da durur. Bu ~1.3 GiB'lık asimetri yüzünden marj ilk GPU0'da biter.
- v1 dumanı 1 epoch'tu. Epoch geçişi (eğitim → değerlendirme → eğitim) hiç sınanmadı. Bu bir duman tasarım açığıdır;
  v2'de duman 2 epoch'tur.

**Müdahale (kaynak dosyası değişmez):**
(a) `scripts/rakip_kos.py` alt sürecin ortamına `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` yazar.
Kullanıcının mevcut ayarı korunur, eksikse bu değer eklenir. `PYTORCH_ALLOC_CONF` tanımlıysa ona da aynı değer eklenir.
`K3_Y5_KAPALI=1` ile kapatılabilir, ama bu yalnız teşhis içindir. Böylece allocator tek bir sanal segmenti sayfa sayfa
büyütür ve boşalan sayfalar her boyuttaki isteğe yeniden verilebilir.
(b) Y3b `validate` sarmalayıcısı, resmî `validate` döndükten sonra `gc.collect()` ve `torch.cuda.empty_cache()`
çağırır. Değerlendirmenin bloklarıyla dolu ama artık boş olan segmentler sürücüye geri verilir. Epoch 2 eğitimi,
epoch 1'deki gibi eğitim boyutlarında yeni bloklarla başlar.
(c) Ölçüm: her epoch'ta (eğitim + değerlendirme) GPU başına `torch.cuda.max_memory_allocated(i)` ve
`max_memory_reserved(i)` okunur, ardından `reset_peak_memory_stats(i)` çağrılır. Değerler `progress.json`
(`mem_tepe_gib_gpu0/1`, `mem_rezerve_tepe_gib_gpu0/1`), fold bilgisi (`bellek_epoch`) ve `metrics.json`'a yazılır.
`metrics.json`'daki anahtarlar: `mem_tepe_gib_gpuN` (koşumdaki tüm fold/epoch'ların tepesi), `mem_rezerve_tepe_gib_gpuN`,
`mem_toplam_gib_gpuN`, `mem_marj_gib_gpu0` (= toplam − rezerve tepe), `y5_bellek`.
`stdout.log`'a her epoch bir `[Y5] epoch N bellek tepe` satırı düşer. Allocator'ın gerçekten expandable segment
kullandığı `torch.cuda.memory_snapshot()` üzerinden `bilgi.y5_expandable_dogrulandi` alanına yazılır.
Alt süreç hatayla biterse `ckpt/bilgi_<fold>.json`, `runs/<id>/hata_bilgi_<fold>.json` olarak dışarı kopyalanır
(`ckpt/` paketlenmediği için). Bu kopyada `bellek_son_kesit` (hata anındaki tepe, ayrılmış ve rezerve bellek) bulunur.
(d) **YEDEK — varsayılan KAPALI:** `--deg-batch N` veya `K3_DEG_BATCH=N` verilirse değerlendirme aynı dataset
üzerinde batch N ile koşulur (shuffle=False, aynı işçi sayısı, pin_memory). Kuyruk satırları bu bayrağı **kullanmaz**.
Defter `K3_DEG_BATCH`'i temizler. v2 beklentisi aşama 1'de `deg_batch_sapmasi = 0` şartı koyar.

```diff
--- a/src/traintest.py   (çalışma zamanı eşdeğeri; dosya DEĞİŞMEZ)
@@ def train(...)  while epoch < args.n_epochs + 1:
         stats, valid_loss = validate(audio_model, test_loader, args, epoch)
+        bellek_kaydet(epoch, [torch.cuda.max_memory_allocated(i) for i in range(n_gpu)]); torch.cuda.reset_peak_memory_stats()
+        gc.collect(); torch.cuda.empty_cache()                         # Y5b
--- a/egs/esc50/run_esc.sh   (çalışma zamanı eşdeğeri)
-CUDA_CACHE_DISABLE=1 python -W ignore ../../src/run.py ...
+CUDA_CACHE_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -W ignore ../../src/run.py ...   # Y5a
--- a/src/run.py   (YALNIZ Y5d yedeği açılırsa; varsayılan kapalı)
-        batch_size=args.batch_size*2, shuffle=False, num_workers=args.num_workers, pin_memory=True)
+        batch_size=K3_DEG_BATCH, shuffle=False, num_workers=args.num_workers, pin_memory=True)
```

**"Sayısal etki yok" argümanı:**
- (a) ve (b) yalnız belleğin *nereye* yerleştiğini değiştirir. Hangi çekirdeğin hangi veriyle koşacağını değiştirmez.
  Hesap grafiği, veri sırası, artırma, kayıp, optimizer, AMP ölçekleyici ve lr çizelgesi aynı kalır.
  `gc.collect()`, `empty_cache()`, `max_memory_*` ve `reset_peak_memory_stats()` hiçbir RNG'yi tüketmez.
  Bu yüzden torch, numpy ve random akışları ve DataLoader işçi tohumları aynıdır. Expandable segment'ler de
  512 B hizalamayı korur. Kalan tek fark, zaten var olan GPU atomik işlemleri ve cuDNN seçim gürültüsüdür
  (cudnn.deterministic resmî kodda da kapalı).
- (c) salt okumadır.
- (d) kapalıdır. Açılsaydı: eval modunda (dropout yok, BatchNorm yok; LayerNorm ve attention örnek başına çalışır)
  her örneğin çıktısı batch'ten bağımsızdır. `acc`, `mAUC` ve tahmin dosyaları kayan nokta yuvarlaması dışında
  aynı kalır. Değişen tek şey `valid_loss` sütunudur: resmî kod bu değeri batch ortalamalarının ortalaması olarak
  hesaplar, son eksik batch'in ağırlığı da batch boyuna bağlıdır. İterator kurulumu torch RNG'sinden yine tek örnek
  çeker, dolayısıyla eğitim RNG akışı değişmez.
- **Yerel ölçüm (CPU, `--yerel-akis --duman --duman-epoch 2`, 8+8 klip, aynı tohum):** `--deg-batch 3` ile
  varsayılan (4) karşılaştırıldı. `train_loss` iki epoch'ta da **bit-bit aynı** çıktı (3.3715272545814514 ve
  1.4465675503015518), dolayısıyla epoch 2'deki RNG akışı bozulmadı. 2×8×50 olasılıkta en büyük fark 1.8e-7,
  argmax'lar aynı. Yalnız `valid_loss` değişti (3.9587 → 3.9464). Y5a/b CUDA'da etkindir, CPU'da sessizce atlanır
  (bellek anahtarı yazılmaz, `y5.cuda=false`).

**Önbellek imzası:** Y5a/b/c imzaya girmez, çünkü sayısal olarak nötrdür. Y5d yalnız açıkken `deg_batch` olarak
imzaya girer (`valid_loss` sütunu değiştiği için).

---

## Gerekmeyen / denenip gereksiz çıkan yamalar
| Beklenen sorun (literatur-cipa.md §5.7) | Ölçüm | Sonuç |
|---|---|---|
| timm 0.4.5 `from torch._six import container_abcs` (timm issue #420) | timm 0.4.5 kaynağında `_six`/`container_abcs` için `grep` sonuç vermedi. torch 2.11 ile `import timm`, `vit_deit_base_distilled_patch16_384` oluşturma ve AST model kurulumu sorunsuz çalıştı (yerel akış testi) | Yama yok |
| torch ≥2.6 `torch.load(weights_only=True)` varsayılanı | AudioSet checkpoint'i salt tensörlerden oluşan bir state_dict; yerelde yüklendi (`missing` = yalnız v.head/v.head_dist) | Yama yok |
| `torch.cuda.amp.autocast` / `GradScaler` kullanım dışı uyarısı | Yalnız `FutureWarning` veriyor, davranış aynı | Yama yok |
| `assert timm.__version__ == '0.4.5'` | timm==0.4.5 pinlenerek kuruldu (`--no-deps`) | Yama yok |

---

## K4 varyant müdahaleleri (V1, V2) — yalnız `--varyant` verilirse; rakip kaynağı yine DEĞİŞMEZ

*Eklendi: 2026-10-06, deney-yurutucu (K4 tur 1). `--varyant` verilmezse köprünün davranışı ve önbellek imzası Y1–Y5 ile aynıdır.*

| | Kart | Müdahale (çalışma zamanı, `scripts/ast_baslat.py`) | Ayrıntı |
|---|---|---|---|
| **V1** `h01_softce` | H01 | Resmî `src/traintest.py` (LF-normalize sha256 `77e60bf5…82c4` pin) bellekte tek satır değiştirilerek `sys.modules["traintest"]`'e yüklenir: satır 129 `torch.argmax(labels.long(), axis=1)` → `labels` (olasılık hedefli CE). `validate()` (satır 300) değişmez. | `varyantlar/h01_mixup05_softce/{softce.diff,README.md}` |
| **V2** `h02_eat` | H02 | `models.ASTModel` adı `run.py`'den önce `varyantlar/h02_eat_init/eat_adaptor.py` fabrikasıyla değiştirilir (EAT-base AS-2M, pinli kod + pinli ağırlık); köprü `dataset_mean/std = -4.268/4.569`. | `varyantlar/h02_eat_init/{README.md,INCELEME.md}` |

Köprü koruması: `mixup>0 ∧ loss=CE ∧ --varyant h01_softce yok` → rc=2 (AST'de karışık etiket `argmax(labels.long())` ile 0 = "dog" olur).

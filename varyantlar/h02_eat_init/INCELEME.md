# H02 EAT adaptörü — ŞEF İNCELEMESİ

*deney-yurutucu · 2026-10-06 · kart `hipotezler/H02.md` (ön-kayıtlı, hash ONKAYIT.sha256). Kod koşturulmadı; yalnız yerel CPU akış testleri.*

## 1. Kaynak (pinli)
| | |
|---|---|
| Model kodu + ağırlık | HF `worstchan/EAT-base_epoch30_finetune_AS2M`, revizyon **`60d61e8b2e9e5ba3be6860285de80cb7d625ccbb`** (2025-05-06; depo son commit'i) |
| Ağırlık | `model.safetensors` 361 533 396 B, sha256 **`5fa59385650eeb7b6c74414461306e055d943523cd7206c181e2d329969fff1b`** (HF API `lfs.oid` = indirilen dosya; doğrulandı), 154 tensör, 90 379 535 parametre, tensör parmak izi `428c07c1b354e03b…` (`env/eat_ckpt_kaynak.json`) |
| Lisans | MIT. HF README ön-bilgisi `license: mit`; HF deposunda LICENSE dosyası **yok** → metin yazarların GitHub deposundan (`cwx-worst-one/EAT` @ `06c1c34e2afd8dc35297e6d3815d31dbeec9d372`, "Copyright (c) 2024 Wenxi Chen") `eat_kod/LICENSE` |
| `[D]` doğrulama için okunan yazar kodu | GitHub @06c1c34: `data/raw_audio_dataset.py` (fbank + normalizasyon), `models/base.py` (konum gömmesi), `scripts/finetuning_ESC50.sh`, `config/finetuning.yaml` (sha256'lar `eat_kod/KAYNAK.json`) |

## 2. Dosyalar ve değişen satırlar
| Dosya | Durum |
|---|---|
| `eat_kod/eat_model.py` (`9a836c65…`), `eat_kod/model_core.py` (`f0157ab1…`) | HF'den **bayt bayt**, değişiklik **0 satır**. Çalışma zamanında import edilen tek dış kod. `eat_adaptor.kod_dogrula()` import öncesi sha256'ları (CRLF→LF) `KAYNAK.json`'a karşı doğrular; tutmazsa `RuntimeError`. |
| `eat_kod/configuration_eat.py`, `modeling_eat.py`, `config.json`, `README.md` | Bayt bayt kopya; **import edilmez** (transformers sarmalayıcısı). `config.json` yalnız JSON olarak okunur (`SimpleNamespace`). |
| `eat_kod/__init__.py` | Bizim (boş; yorum). Göreli import (`from .model_core import …`) için paket. |
| `eat_adaptor.py` (bizim, 168 satır) | `EATSiniflandirici`: `EAT(model_variant="pretrain")` (baş = Identity) + ckpt `strict=False` yükleme + `mlp_head`; `forward`: `x.unsqueeze(1)` → `eat.encode` → `x[:,0]` → `mlp_head`; `@autocast()`. `ast_yerine_fabrika`: `run.py`'nin `models.ASTModel(label_dim, fstride, tstride, input_fdim, input_tdim, imagenet_pretrain, audioset_pretrain, model_size)` çağrısını karşılar; `fstride/tstride/imagenet_pretrain/audioset_pretrain/model_size` **yok sayılır ve kaydedilir** (`bilgi.eat_yukleme.yok_sayilan_ast_argumanlari`). |
| `scripts/ast_baslat.py` (+V2, ~12 satır) | `--varyant h02_eat --eat-ckpt <yol>`: `import models` → `models.ASTModel = eat_adaptor.ast_yerine_fabrika(...)` (run.py başlamadan; `sys.path[0]=src` korunur). |
| `scripts/rakip_kos.py` (+~45 satır, geriye uyumlu) | `--varyant h02_eat`: `dataset_mean/std = -4.268/4.569`; ağırlık yoksa `ckpt_hazirla.py`; imzaya `varyant` + ckpt parmak izi + kod sha256; `metrics.json`'a `eat_bas_disi_eksik/artan`, `eat_belirtec_sayisi`, `param_egitilebilir`, `varyant`. `--varyant` verilmezse imza ve davranış K3/H00 ile aynı. |
| `rakip/ast/` | **Değişmedi** (`git status --porcelain --untracked-files=no` boş). AST `train()`/`validate()` (Adam, MultiStepLR, AMP, sigmoid+`calculate_stats`, `result.csv`) aynen kullanılır. |

## 3. Ön-uç ve mimari — kart ile eşleme
| Kart H02 | Uygulama | Kanıt |
|---|---|---|
| fbank: htk_compat, hanning, dither 0, 10 ms, 128 mel, dalga ortalaması çıkarılır `[D]` | AST dataloader'ı aynen (değişmez) | EAT `raw_audio_dataset.py:106,401-402` ve HF README ile parametreler **birebir aynı** ✔ |
| normalizasyon −4.268 / 4.569, formül `(x−mean)/(2·std)` `[D]` | köprü `--dataset_mean -4.268 --dataset_std 4.569` | formül EAT `raw_audio_dataset.py:428` ile aynı ✔ — **ama bkz. Risk R1** |
| 512 kare, 16×16 örtüşmesiz yama → 32×8 = 256 + CLS | `Conv2d(1,768,16,16)` girdi `[B,1,T=512,F=128]` (AST'nin `transpose(2,3)`'ü YOK; EAT README `[1,1,T,F]`) | yerel: `belirtec_sayisi=257`, çıktı `[B,50]` ✔ |
| konum gömmesinin 512 karede ele alınışı `[D]` | sabit 2B sin-cos (768×8), ilk 256 konuma kırpma (`eat_model.py:81`) | EAT `models/base.py:236` `[:, :x.size(1), :]` ile **aynı** ✔. Ckpt'teki tablo ile yeniden üretilen sin-cos farkı 6.1e-5 (float32 yuvarlama); ckpt değeri kullanılır |
| CLS havuzlama | `x[:, 0]` | EAT `eat_model.py:92` / `PredictionMode.CLS_TOKEN` ✔ |
| yeni baş LayerNorm+Linear (AST `mlp_head` yapısı); AS-2M 527 başı atılır | `nn.Sequential(nn.LayerNorm(768), nn.Linear(768,50))`, varsayılan PyTorch ilklendirmesi (AST `ast_models.py:132` ile aynı); `fc_norm.*` + `head.*` atılır | yükleme raporu: **eksik []**, artan = `fc_norm.{weight,bias}`, `head.{weight,bias}`; **baş dışı eksik 0 / artan 0** ✔ |
| AMP | `forward` `@torch.cuda.amp.autocast()` (AST ile aynı; DataParallel yan iş parçacıkları); dikkat softmax'ı EAT kodunda fp32 | — |
| tarif birebir (lr 1e-5, 25 ep, batch 48, freqm 24/timem 96, mixup 0, Adam wd 5e-7 β .95/.999, MultiStepLR 5/1/0.85, warmup yok) | `TARIF` sözlüğü değişmez; yalnız mean/std varyant tarafından | `kosum_bilgi.json → tarif`, `varyant_tarif` |

## 4. Ağırlıkların gerçekten yüklendiğinin kanıtı (yerel CPU, venv torch 2.11 / timm 0.4.5)
- `ckpt_hazirla.py`: sha256 = pin ✔; 154 anahtarın 150'si kodlayıcıya yüklendi, 4'ü (AS-2M başı) atıldı; eksik 0.
- `test_akis.py`: kodlayıcının bütün tensörleri ckpt ile **bit-bit aynı**; aynı mimarinin rastgele ilklendirmesi ckpt'den
  farklı; çıktı `[2,50]`; kayıp sonlu (3.76); **153/153** eğitilebilir parametreye sonlu, sıfırdan farklı gradyan; sabit konum
  gömmesi donuk (grad yok); `DataParallel` sarmalı çıktı farkı 0.0.
- **Sağlık kontrolü — AS-2M 527 başlığıyla** (AS normalizasyonu; ilk 3 sigmoid), 4/4 mantıklı:

  | ESC-50 klibi | T=1024 | T=512 |
  |---|---|---|
  | `1-100032-A-0` dog | Bark .42, Dog .41, Animal .35 | Dog .47, Animal .34, Domestic animals .32 |
  | `1-100038-A-14` chirping_birds | Bird .82, Chirp/tweet .60, Bird vocalization .58 | Bird .78, Chirp/tweet .59, Bird vocalization .53 |
  | `1-115545-A-48` fireworks | Fireworks .41, Firecracker .39, Artillery fire .10 | Firecracker .35, Fireworks .30, Explosion .20 |
  | `1-17367-A-10` rain | Rain .90, Rain on surface .76, Raindrop .57 | Rain .85, Rain on surface .70, Raindrop .47 |
- Köprü üzerinden yerel akış (`--yerel-akis --duman --duman-epoch 2`, 8+8 klip, batch 2): rc=0, 80 s; `train_loss` 3.7216 → 2.0736;
  `[H02] … belirteç 257, param 90.013 M (eğitilebilir 85.294 M)`; `m4_testsiz=1`.

## 5. Riskler (karar şefin)
- **R1 — normalizasyon gerekçesi kartla çelişiyor (uygulama kartı izler).** Kart −4.268/4.569'u "bu checkpoint'in **zorunlu
  kıldığı**" ön-uç olarak yazıyor. Ancak yazarların kendi ESC-50 ince ayar yolu (`finetuning_ESC50.sh` → `task.esc50_eval=True`)
  `raw_audio_dataset.py:418-421`'de **ESC-50 istatistiklerine (−6.627 / 5.359) geçiyor** — yani AST'nin kullandığı değerlerin
  aynısı. Kartın değeri savunulabilir (ön-eğitim girdi eşlemesini korur; HF model kartının önerisi), ama "zorunlu" değil.
  Etki: ESC-50 girdileri −4.268/4.569 ile ortalama ≈ −0.26, std ≈ 0.59 olur (ön-eğitimde ≈ 0 / 0.5); küçük bir kayma.
  **Kart üst tablosu değiştirilmedi; uygulama kartı birebir izliyor.** Seçenekler: (a) olduğu gibi koş (ön-kayıt), sonucu
  "AS normalizasyonu ile" diye raporla; (b) koşumdan önce H02b kartı (ESC-50 istatistikleri) — protokol değil, init paketi
  tanımı değişikliği. Öneri: (a) + makalede not; H02 ÖLDÜR alırsa (b) ablasyon adayı.
- **R2 — tarif uyumsuzluğu (kartta zaten ön-kayıtlı).** Yazarların ESC-50 tarifi: lr 5e-5, 4000 güncelleme, 400 warmup,
  label smoothing 0.1, `mask_ratio 0.4` (ince ayarda yama maskeleme), waveform roll artırması; burada AST-P tarifi (225 adım,
  lr 1e-5). Kartın "tarif uyumsuzluğu olası" etiketi kuralı bunu kapsar.
- **R3 — çıpa farkı (bilgi).** Yazarların ESC-50 95.9 sonucu `checkpoint10.pt` (SSL-only ön-eğitim) init'iyle; H02 ise
  SSL + AS-2M denetimli (`epoch30_finetune_AS2M`). Kartın literatür çıpası cümlesi bununla tutarlı ("SSL ön-eğitim + ESC-50
  ince ayar"), ancak tahlilde iki checkpoint karıştırılmamalı (ablasyon (a) = SSL-only).
- **R4 — eğitilebilir parametre farkı.** EAT'in konum gömmesi sabit sin-cos ve donuk (4.72 M): toplam 90.01 M, eğitilebilir
  85.29 M; AST-P 87.30 M'nin tamamı eğitilebilir (öğrenilen konum gömmesi dahil). `param_sayisi` ve `param_egitilebilir`
  ikisi de `metrics.json`'da. Kartın "90.4M" değeri 527'lik AS başını içeren ckpt toplamıdır.
- **R5 — RNG akışı.** Model kurulumu torch RNG'sini AST'den farklı miktarda tüketir → aynı tohumla bile karıştırma/maske
  akışı H00-k8'den farklıdır (H01/H03'te model aynı olduğu için akış aynıdır). Eşleştirme (alt küme + tohum) korunur;
  kalan gürültü P kolundaki (σ_d) ile aynı türdendir. Raporlarken not edilmeli.
- **R6 — AMP/fp16.** EAT blokları post-LN (`layer_norm_first=False`); dikkat softmax'ı fp32. AST ile aynı `GradScaler`.
  Yerel test fp32 CPU'da; GPU fp16 davranışı ilk kez Kaggle dumanında görülür (kapı: sonlu + val_acc(ep2) ≥ 0.10 + bellek).
- **R7 — dış bağımlılık.** Kaggle'da ağırlık HF'den indirilir (pinli revizyon + sha256; tutmazsa dosya silinir, rc=2 →
  yalnız `tur1-h02` dumanı İHLAL verir, diğer kuyruklar etkilenmez). `timm 0.4.5` `Mlp`/`DropPath` (EAT `model_core`) yerelde
  aynı sürümle sınandı.
- **R8 — bellek.** 257 belirteç (AST 602) → risk düşük; yine de duman/ön-uçuş kapısında `mem_tepe_gib_gpu0 ≤ 14.0`.

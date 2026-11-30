# H04 SSL-only EAT init — ŞEF İNCELEMESİ

*deney-yurutucu · 2026-10-06 · kart `hipotezler/H04.md` (ön-kayıtlı; sha256 `d340adc7…` = `ONKAYIT-tur2.sha256`, uygulamadan
önce yeniden doğrulandı). Kaggle'da hiçbir şey koşturulmadı; yalnız yerel CPU testleri (venv torch 2.11 / timm 0.4.5).*

## 1. Kaynak (pinli)
| | |
|---|---|
| Ağırlık | HF `worstchan/EAT-base_epoch30_pretrain`, revizyon **`6eb95936bf1061cacee1c0b89404a1aca9a3c62a`** (2025-05-06; HF API `sha` = depo son commit'i). `model.safetensors` **359 905 840 B**, sha256 **`8623072d09aac4f3ad1168b4fed3a24e4f68fe1da25b9fe733375efb237e5f48`** (HF API `lfs.sha256` = indirilen dosya; doğrulandı) |
| İçerik | 150 tensör, 89 972 736 parametre (= HF API F32), tensör parmak izi **`c6069fb35e47f29a…`** (H02 ckpt'i `428c07c1…` → **farklı**) |
| Lisans | MIT (HF README `license: mit`); metin H02'deki `eat_kod/LICENSE` (aynı yazarlar) |
| Soy [D] (kart: "README'den doğrulanmalı") | H02 ckpt'inin HF README'si ön-bilgide `base_model: worstchan/EAT-base_epoch30_pretrain` ve metinde "fine-tuned version of the EAT-base (Epoch 30, Pre-trained Checkpoint) … further trained on the AS-2M dataset" diyor → **doğrulandı**: H02 ckpt'i bu SSL ckpt'ten ince ayarlanmış. Ağırlık farkı deseni de bunu destekliyor (§3) |

## 2. Model kodu [D] — yeniden alınmadı, SSL deposundakiyle karşılaştırıldı
SSL deposunun pinli revizyonundaki dosyalar indirildi; CRLF→LF sha256 H02 pin'leriyle:

| Dosya | SSL @6eb95936 | H02 pin | Sonuç |
|---|---|---|---|
| `eat_model.py` (3 670 B) | `9a836c65…` (git blob `4c2bfc54…` = HF API blobId) | `9a836c65…` | **AYNI** |
| `model_core.py` (6 928 B) | `f0157ab1…` (git blob `9eb026f4…`) | `f0157ab1…` | **AYNI** |
| `configuration_eat.py`, `modeling_eat.py` | `761f1955…`, `41eaf4b8…` | aynı | AYNI (import edilmez) |
| `config.json` | `2e7d67b4…` | `1ef43064…` | **farklı — yalnız** `model_variant` (`finetune`→`pretrain`) ve `model_type` anahtarının sırası. Mimari hiperparametrelerin tamamı aynı (depth 12, embed 768, heads 12, patch 16, max_length 768, mel 128, `layer_norm_first=false`, `fixed_positions=true`, `norm_eps 1e-6`, drop 0). `eat_adaptor.eat_yukle` `model_variant`'ı zaten `pretrain` olarak ezer → **etkisiz** |
| `README.md` | `e86d6464…` | `492b5714…` | farklı — yalnız model kartı metni; normalizasyon −4.268/4.569 iki kartta da aynı |

→ Çalışma zamanında import edilen kod **bayt bayt aynı**; tek-değişken ihlali yok. Kopyalama/pinleme gerekmedi
(kart: "Model kodu yeniden alınmaz"). Ayrıntı `KAYNAK.json → kod_karsilastirma_D`.

## 3. Anahtar eşleme raporu (`env/eat_ssl_ckpt_kaynak.json`)
| Alan | Beklenen (kart) | Ölçülen |
|---|---|---|
| `ckpt_anahtar_sayisi` | 150 | **150** |
| `yuklenen_tensor` | 150 | **150** |
| `eksik` / `artan` | [] / [] (EMA, öğretmen, dekoder görülürse DUR) | **[] / []** |
| baş-dışı eksik/artan | 0 / 0 | **0 / 0** |
| `tensor_parmakizi` | ≠ `428c07c1…` | **`c6069fb3…`** |
| konum gömmesi ckpt vs yeniden üretilen sin-cos, maks fark | (H02'de 6.1e-5) | **6.1e-5** |
| Göreli fark ‖a−b‖/‖b‖ (150 ortak tensör, H02 ckpt'ine göre) | hepsi > 0 | medyan **0.057**, maks **0.701** (`blocks.10.attn.qkv.bias`), min **0.0** — yalnız `fixed_positional_encoder.positions` (eğitilmeyen sabit sin-cos; iki ckpt'te aynı olması beklenir). Diğer 149 tensörün hepsi > 0; en küçükler blok 0–1 LayerNorm/qkv (≈0.004), en büyükler blok 10–11 (0.50–0.70) |

**SSL ckpt'te `head`/`fc_norm` yok → yeni baş nasıl ilklenir (kartla uyumlu mu):** H02 ile **aynı yol**. H02'de de AS-527
başı (`fc_norm.*`, `head.*`) atılıyordu; her iki varyantta baş `mlp_head = LayerNorm(768) + Linear(768, 50)`, PyTorch
varsayılan ilklemesiyle (LN ağırlık 1 / bias 0; Linear Kaiming-uniform, |w| ≤ 768^-½ = 0.03608 — testte ölçülen maks 0.03608).
Yani H02 ile H04 arasında başın ilklemesi de aynı; ckpt'te `fc_norm` olmaması fark yaratmaz (H02 de kullanmıyordu). Kartın
"yeni `LayerNorm+Linear(768,50)` baş … H02 ile birebir aynı" ifadesiyle uyumlu ✔. Yeni baş tohumdan ilklenir; model
kurulumu RNG'yi H02 ile aynı miktarda tüketir (aynı modüller, aynı sıra) → H02–H04 çiftinde RNG akışı aynı (kartın
mekanizma (1) varsayımı).

## 4. Ağırlıkların gerçekten yüklendiğinin kanıtı (AS başı olmadığı için sağlık kontrolü yerine)
`test_akis.py` → `test_akis_sonuc.json` (GEÇTİ):
- kodlayıcının **150/150** tensörü SSL ckpt ile **bit-bit aynı** (`torch.equal`); model durum sözlüğü anahtarları = ckpt anahtarları;
- aynı mimarinin rastgele ilklemesinden **150/150** tensör farklı;
- H02 ckpt'i ile bit-bit aynı tensör yalnız `fixed_positional_encoder.positions` (yanlış dosya olasılığı dışlandı);
- çıktı `[2, 50]`, belirteç 257, kayıp sonlu (4.456), **153/153** eğitilebilir parametrede sonlu ve sıfırdan farklı gradyan;
  sabit konum gömmesi donuk; DataParallel çıktı farkı 0.0.

Köprü üzerinden yerel akış (`--varyant h04_eat_ssl --yerel-akis --duman --duman-epoch 2`, 8+8 klip, batch 2): rc=0, 59 s;
`[H04] SSL-only init (6eb95936…): 150/150 tensor, eksik/artan yok`; `metrics.json`: `eat_ckpt_anahtar_sayisi=150`,
`eat_yuklenen_tensor=150`, `eat_artan_sayisi=0`, `eat_ckpt_parmakizi=c6069fb35e47f29a`, `eat_ckpt_h02_parmakizi_ayni=0`,
`param 90 012 722 / eğitilebilir 85 294 130` (H02 ile aynı), `m4_testsiz=1`, `test_` anahtarı yok.

**Donuk-kNN tanısı (kart, betimsel; `donuk_knn.json`)** — `lowres_k8_s0_dev.csv`'nin 400 **eğitim** klibi (fold1–3; betik
fold4/5 olmadığını assert eder), normalizasyon −4.268/4.569, LOO 1-NN kosinüs, şans 0.02:

| Kodlayıcı (donuk) | CLS | ortalama-havuz | ‖CLS‖ ort. |
|---|---|---|---|
| H02 (SSL + AS-2M denetimli) | **0.915** | 0.9125 | 5.37 |
| H04 (SSL-only) | **0.4575** | 0.6025 | 0.53 |

Fark (CLS) **−45.75 puan**. Kartın ön-kayıtlı okuma kuralının ön koşulu ("donuk-kNN(SSL) ≥ donuk-kNN(H02) − 5 puan") **sağlanmıyor**;
yani D ≤ −MDE₅ çıkarsa bu tanı "tarif kısa" yönünde kanıt **vermez** (kart: karar değiştirmez; (C) ile birlikte raporlanır).
Not: ses yerelde torchaudio ile 16 kHz'e indirildi (Kaggle'da sox); tanı betimsel.

## 5. Önbellek imzası (kart: KRİTİK) — `imza_testi.py` → `imza_testi.json` GEÇTİ
- `varyant_imza("h04_eat_ssl")` `env/eat_ssl_ckpt_kaynak.json`'dan **SSL ckpt'in kendi** parmak izi (`c6069fb3…`) + sha256
  (`8623072d…`) + kod/adaptör sha256 + `eat_ckpt_rol=ssl_only_pretrain` okur (H02'ninki `env/eat_ckpt_kaynak.json`).
- Üretim imzaları (yerel audio16 ile): s0 H02 `1241f612…` / H04 `41ad89b1…` / H05 `749adefc…`; s3 H02 `9063a449…` / H04
  `35f389a2…` / H05 `2863705f…` → seed başına üçü de farklı.
- Geriye uyum: H02 (varsayılan ve `--eat-norm as2m`) ile H00 imza kaynakları tur 1 Kaggle önbelleğindeki `imza.json`'larla
  yalnız `audio16`/`resample` alanında farklı; bu iki alan Kaggle değeriyle değiştirilince hash **tur 1 dizin adlarını birebir
  üretiyor** (`989a39e1…` H02 s0, `3866ac05…` H00 s0, `17d6e4d8…` H00 s3). Yani köprü değişikliği H02/H00 sonuçlarını etkilemiyor.
- Koşum başı ek güvence (köprü): dosya boyutu + sha256 = pin, kayıttaki parmak izi ≠ H02, `ckpt_hazirla` mekanik DUR boş;
  aksi rc=2. Ayrı ortam değişkeni `EAT_SSL_CKPT` (`EAT_CKPT` H04'e uygulanmaz).
- Koşum sonrası güvence: `scripts/bitbit_kapi.py` (aşama 4 sonu): `preds_dev.npz` ve önbellek imzası aynı seed'li H02 (ve H05)
  ile aynıysa rc=4 → mekanik. Pozitif kontrol (tur 1 H02_onucus ↔ H02 önbellek kopyası) rc=4, negatif kontrol rc=0.

## 6. Kuyruk `tur2-h04` (9 satır) ve beklenti (`kuyruk/tur2-h04.beklenti.json`)
| Aşama | Satırlar | Kapı (ön-kayıtlı) |
|---|---|---|
| 1 duman | H04_duman s0 (2 ep) | sonlu; val ∈ [0.04, 0.9749] (kart DUR "ep2 < 0.04"); anahtar 150/150, artan 0, parmak izi ≠ H02, norm −4.268/4.569, param, bellek ≤ 14.0, önbellekten 0 |
| 2 ön-uçuş | H04_onucus s0, s1 | sonlu; ort ∈ [0.04, 0.965] (**yönlü alt kapı yok**, kart; üst = H02 ön-uçuş ort. 0.945 + 2.0 puan = İNCELE); seed < 0.975; süre 90–900 s; mekanik |
| 3 tam | H04 s0, s1 (önbellek), s2 | sonlu; seed'ler farklı; ort ∈ [0.04, 0.96583] (H02 s0–s2 0.94583 + 2.0); seed < 0.975 (seed farkı > +4.0 bununla kapsanır: H02 ≥ 0.9425); mekanik. **ÖLDÜR (D̄ ≤ 0) s3/s4'ü durdurmaz** |
| 4 | H04 s3, s4 + `H04-bitbit_kapi` (CPU) | son aşama (tahlilci) |

`--kural`: `alt_sinir acc_epoch 0.04` (min_adim 40 ≈ epoch 5), H02'nin 0.10'u değil (kart). Sahte damgalarla sınandı:
D = −12 puanlık beklenen negatif dal aşama 2 ve 3'ü **geçiyor**; ep2 0.03, parmak izi = H02, 154 anahtar, ckpt rc=2, ort > +2.0,
seed 0.976, önbellekten gelen koşum ve bitbit rc=4 → İHLAL.

## 7. Riskler (karar şefin)
- **R1 — donuk SSL-only CLS zayıf (yeni, ölçülmüş).** Donuk 1-NN %45.75 (H02 %91.5); CLS normu 10× küçük (0.53). Yeni baş
  LayerNorm ile başladığı için ölçek farkı başı bozmaz, ama 225 adım / lr 1e-5 ile kodlayıcının bu açığı kapatması zor.
  Kartın beklenen aralığı (D −12…+1, nokta −5) muhtemelen **alt yarıda** gerçekleşir; −12'nin de altı (ör. D ≈ −15…−25)
  olası [T]. Kapı bunu kesmez (yalnız şans üstü). (C) "tarif uyumsuzluğu" etiketinin (train_loss ≥ 0.348 vb.) tetiklenme
  olasılığı yüksek → A12 kartı gündeme gelebilir (**KULLANICI ONAYI GEREKİR**).
- **R2 — öğrenci mi EMA öğretmen mi [D] çözülemedi.** HF kartı söylemiyor; ckpt'te ikinci kopya/EMA anahtarı yok (artan []).
  Düşük CLS normu ve zayıf donuk CLS öğrenci kodlayıcısıyla tutarlı [T], kanıt değil. Raporda "[D] belirsiz" kalmalı.
- **R3 — oturumlar arası 16 kHz farkı (yeni bulgu; H04/H05/kapanışların hepsini etkiler).** Önbellek imzasındaki `audio16`
  parmak izi her Kaggle oturumunda farklı (k3 v1 `aa32…`, k3 v2 `93ea…`, tur01 `1783…`; hepsi SoX v14.4.2, aynı ESC-50 hash'i)
  → sox'un 16-bit çıkıştaki otomatik dither'ı oturumdan oturuma farklı gerçekleşiyor [T: mekanizma; olgu ölçülmüş]. Sonuçlar:
  (a) tur 1 önbelleği tur 2 oturumunda **isabet etmez** → ebeveyn kopya satırları yeniden eğitim olurdu, bu yüzden **konmadı**;
  (b) kartların adlandırdığı ebeveynler (H02 s0–s2, H00-k8 s0–s2) tur01 oturumunda; H04/H05 s0–s2 ve H01/H03 s2 eşleşmeleri
  **farklı oturum** (aynı alt küme + tohum, farklı dither gerçekleşmesi) → eşleştirilmiş farka küçük ek gürültü (yanlılık değil).
  H04/H05 s3–s4 ↔ H02 s3–s4 **aynı oturum**. Kart değişmedi; tahlilde beyan edilmeli. (Alternatif — H02 s0–s2'yi tur 2
  oturumunda yeniden koşmak, +14.7 dk — kart dışı olduğu için hazırlanmadı.)
- **R4 — tarif uyumsuzluğu (kartta ön-kayıtlı).** SSL-only ckpt'ler yazarlarca lr 5e-5, 4000 güncelleme, warmup ile ince
  ayarlanıyor; burada H02/AST-P tarifi. Yorum kuralı: her cümle "AST-P tarifinde" nitelemeli.
- **R5 — kural eşiği.** Tam koşumlarda `acc_epoch < 0.04` (epoch ≥ ~5) erken durdurur; SSL-only ep5'te şansın 2 katının altında
  kalırsa koşum rc=95 olur (kartın mekanik DUR'u ile tutarlı, ama "yavaş başlama" dalını keser). Olasılık düşük [T]
  (donuk 1-NN bile %46).
- **R6 — aşama 4 tasarımı (yorum).** Kart "İNCELE ya da mekanik DUR yoksa s3, s4 koşulur" diyor; bu, s3/s4'ün İNCELE
  denetiminden sonra gelmesini gerektiriyor → s3/s4 ayrı aşamada (4) ve aşama 3 kapısı yalnız İNCELE + mekanik koşulları
  içeriyor (precedent: tur0 aşama 4 = H00 E kolu).
- **R7 — bellek/süre.** Mimari ve belirteç sayısı H02 ile aynı → ~4.75 GiB, ~291 s/koşum beklenir; kapıda 90–900 s ve ≤ 14.0 GiB.

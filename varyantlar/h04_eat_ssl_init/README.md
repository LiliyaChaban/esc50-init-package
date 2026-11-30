# h04_eat_ssl_init — kart H04 (SSL-only EAT init; ayrıştırma kartı), ebeveyn H02, k=8

**Ebeveynden farkı (tek cümle):** init ağırlık dosyası HF `worstchan/EAT-base_epoch30_finetune_AS2M@60d61e8b…`
(sha256 `5fa59385…`, AS-2M SSL + denetimli) yerine **`worstchan/EAT-base_epoch30_pretrain@6eb95936…`** (`model.safetensors`,
359 905 840 B, sha256 `8623072d…`, yalnız SSL); model kodu (`varyantlar/h02_eat_init/eat_kod/`), adaptör (`eat_adaptor.py`),
ön-uç (−4.268/4.569), yeni baş ve AST-P tarifi H02 ile **birebir aynı**.

**ŞEF İNCELEMESİ ZORUNLU** → `INCELEME.md`.

## Dosyalar
| Dosya | Görev |
|---|---|
| `KAYNAK.json` | Pin (repo, revizyon, boyut, sha256, lisans), beklenen anahtar eşlemesi, SSL deposu kod dosyalarının H02 pin'leriyle [D] karşılaştırması |
| `ckpt_hazirla.py` | İndir → sha256 = pin → H02 adaptörüyle yükle → **sıkı kabul** (150 anahtar, 150 yüklenen, eksik [], artan [], parmak izi ≠ H02) → `env/eat_ssl_ckpt_kaynak.json` (+ H02 ckpt'ine göre göreli fark). DUR → rc=2 |
| `test_akis.py` | CPU birim testi: şekil, ileri-geri, 153/153 gradyan, 150/150 tensör ckpt ile bit-bit, rastgele init ve H02 ckpt'inden farklı, baş ilklemesi, DataParallel → `test_akis_sonuc.json` |
| `imza_testi.py` | Önbellek imzası: H02/H04/H05 seed başına farklı; H00/H02 imzası tur 1 önbelleğiyle birebir (geriye uyum) → `imza_testi.json` |
| `donuk_knn.py` | Kartın betimsel donuk-kNN tanısı (400 eğitim klibi, fold1–3; LOO 1-NN kosinüs) → `donuk_knn.json` |

`rakip/` ve `varyantlar/h02_eat_init/` **değişmedi**. Köprü değişiklikleri: `scripts/rakip_kos.py` (`--varyant h04_eat_ssl`,
`EAT_SSL_CKPT`, koşum başı sha256/parmak izi denetimi, imza), `scripts/ast_baslat.py` (V2': aynı fabrika + sıkı anahtar kabulü).

## Koşum
```
python varyantlar/h04_eat_ssl_init/ckpt_hazirla.py          # bir kez (Kaggle: kaggle_k4.py eat_ssl)
python scripts/rakip_kos.py --protokol dev --egitim-csv data/splits/lowres_k8_s{s}_dev.csv --seed {s} --varyant h04_eat_ssl --cikti {RUN_DIR}/metrics.json
```
Kuyruk: `kuyruk/tur2-h04.{jsonl,beklenti.json}` — 1 duman s0 → 2 ön-uçuş s0,s1 → 3 tam s0–s2 → 4 s3,s4 + `scripts/bitbit_kapi.py`.
`metrics.json`: `varyant=h04_eat_ssl`, `eat_ckpt_sha256`, `eat_ckpt_parmakizi` (`c6069fb35e47f29a`), `eat_ckpt_anahtar_sayisi`
(150), `eat_yuklenen_tensor` (150), `eat_artan_sayisi` (0), `eat_bas_disi_eksik/artan` (0/0), `eat_belirtec_sayisi` (257),
`eat_ckpt_h02_parmakizi_ayni` (0), `eat_dataset_mean/std`, `param_sayisi` / `param_egitilebilir` (90 012 722 / 85 294 130).

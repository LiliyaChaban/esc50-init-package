# h02_eat_init — kart H02 (init: AST-P → EAT-base AS-2M SSL + AS-2M denetimli), k=8

**Ebeveynden farkı (tek cümle):** ön-eğitimli model (init paketi) `audioset_10_10_0.4593.pth` (AST, DeiT+AudioSet)
yerine EAT-base AS-2M (HF `worstchan/EAT-base_epoch30_finetune_AS2M` @ `60d61e8b…`) ve bu checkpoint'in ön-ucu
(normalizasyon −4.268/4.569, 16×16 örtüşmesiz yama, CLS havuzlama) + yeni 50 sınıflı baş; eğitim tarifi, eğitim
döngüsü ve değerlendirme (AST `traintest.train/validate`, aynı metrik hesabı) H00-k8 ile birebir aynı.

**ŞEF İNCELEMESİ ZORUNLU** → `INCELEME.md` (dosyalar, kaynak URL + revizyon, sha256'lar, değişen satırlar, riskler).

## Dosyalar
| Dosya | Görev |
|---|---|
| `eat_kod/` | HF deposundaki model kodunun **değiştirilmemiş** kopyası (`eat_model.py`, `model_core.py` çalışma zamanında import edilir; `configuration_eat.py`, `modeling_eat.py`, `config.json`, `README.md` bilgi), `LICENSE` (MIT, yazarların GitHub deposundan), `KAYNAK.json` (URL, revizyon, sha256). `trust_remote_code` kullanılmaz; transformers gerekmez. |
| `eat_adaptor.py` | AST arayüzü: `[B,512,128]` → `EAT.encode` → CLS → `mlp_head = LayerNorm(768)+Linear(768,50)` → logit; `@autocast()`; ağırlık yükleme + rapor; `models.ASTModel` yerine fabrika. |
| `ckpt_hazirla.py` | Ağırlığı pinli revizyondan indirir, sha256'yı HF LFS oid'ine karşı doğrular, yükleme raporu ve (`--saglik`) AS-2M başlığıyla 4 ESC-50 klibinde sağlık kontrolü → `env/eat_ckpt_kaynak.json`. |
| `test_akis.py` | CPU birim testi: şekil, ileri-geri, gradyan, ağırlıkların yüklendiği kanıtı, DataParallel eşitliği (`--bf16`: CPU autocast; yavaş). |

## Koşum
```
python varyantlar/h02_eat_init/ckpt_hazirla.py --saglik          # bir kez (Kaggle: kaggle_k4.py eat)
python scripts/rakip_kos.py --protokol dev --egitim-csv data/splits/lowres_k8_s0_dev.csv --seed 0 --varyant h02_eat --duman --duman-epoch 2 --cikti {RUN_DIR}/metrics.json
python scripts/rakip_kos.py --protokol dev --egitim-csv data/splits/lowres_k8_s{s}_dev.csv --seed {s} --varyant h02_eat --cikti {RUN_DIR}/metrics.json
```
Köprü (`--varyant h02_eat`): `dataset_mean=-4.268`, `dataset_std=4.569` geçirir; ağırlık yoksa `ckpt_hazirla.py`'yi çağırır;
`varyant` + ckpt tensör parmak izi + kod sha256'ları önbellek imzasına girer. `ast_baslat.py` (V2) `run.py` başlamadan
`models.ASTModel`'i adaptör fabrikasıyla değiştirir. `metrics.json`: `varyant=h02_eat`, `eat_bas_disi_eksik`,
`eat_bas_disi_artan` (ikisi de 0 olmalı; kuyruk beklentisi [0,0]), `eat_belirtec_sayisi` (257), `param_sayisi`,
`param_egitilebilir`.

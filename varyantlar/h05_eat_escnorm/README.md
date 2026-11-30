# h05_eat_escnorm — kart H05 (EAT ön-ucu ESC-50 normalizasyonu), ebeveyn H02, k=8

**Ebeveynden farkı (tek cümle):** köprünün AST dataloader'ına geçirdiği `dataset_mean/dataset_std` −4.268/4.569
(EAT AS-2M ön-eğitim istatistiği) yerine −6.627/5.359 (EAT yazarlarının ESC-50 yolu); ckpt (`5fa59385…`), adaptör,
mimari, tarif ve formül `(x − mean)/(2·std)` H02 ile birebir aynı.

**Kod dosyası yok** (kart: "yalnız köprü argümanı"). Bu dizinde yalnız `KAYNAK.json` (sabitlerin pinli kaynağı:
`cwx-worst-one/EAT@06c1c34 data/raw_audio_dataset.py:418-421`, dosya sha256 `2ccfc963…` = H02 `eat_kod/KAYNAK.json`'daki
doğrulama kaydı; satırlar birebir) ve bu README var. `varyantlar/h02_eat_init/` değişmedi.

## Köprü (`scripts/rakip_kos.py`)
- `--eat-norm {as2m,esc50}`; varsayılan `as2m` = H02 davranışı. Yalnız `--varyant h02_eat` ile kabul edilir; başka varyantla
  (H04 ya da varyantsız) verilirse **rc=2** (yerelde sınandı).
- `esc50` → `varyant_tarif = {"dataset_mean": -6.627, "dataset_std": 5.359}` → `kosum_bilgi.json → varyant_tarif` ve AST
  `run.py --dataset_mean/--dataset_std` (yerel akışta `run_args` içinde doğrulandı).
- `dataset_mean/std` `AYAR_IZINLI`'ye **eklenmedi** (AST koluna uygulanamaz).
- **Önbellek imzası:** `tarif` (mean/std) + `varyant_girdi.eat_norm = "esc50"` imzaya girer. `--eat-norm` verilmez ya da `as2m`
  ise H02 imzası tur 1 ile **birebir** aynı (`varyantlar/h04_eat_ssl_init/imza_testi.py`: tur 1 önbellek dizini
  `989a39e1…` yeniden üretildi). H05 imzası seed başına H02 ve H04'ten farklı (s0 `749adefc…` vs H02 `1241f612…`, H04 `41ad89b1…`;
  yerel audio16 ile).
- `metrics.json`: `eat_dataset_mean`, `eat_dataset_std`, `eat_norm` (kuyruk beklentisi `[-6.627,-6.627]`, `[5.359,5.359]`
  = kartın mekanik DUR'u), H02 alanlarının aynısı.

## Koşum
```
python scripts/rakip_kos.py --protokol dev --egitim-csv data/splits/lowres_k8_s{s}_dev.csv --seed {s} --varyant h02_eat --eat-norm esc50 --cikti {RUN_DIR}/metrics.json
```
Kuyruklar: `kuyruk/tur2-h05.{jsonl,beklenti.json}` (duman s0 → ön-uçuş s0,s1 → tam s0–s2 + bit-bit kapısı) ve koşullu
`kuyruk/tur2-n5-h05.*` (s3, s4; defterde varsayılan KAPALI; kartın aşama-1 kuralı "aşama 2" derse).

## Yerel CPU akış testi (ölçüm değil)
`--yerel-akis --duman --duman-epoch 2` (8+8 klip, batch 2): rc=0, 45 s; `varyant_tarif` −6.627/5.359; `run_args`
`--dataset_mean -6.627 --dataset_std 5.359`; `eat_norm=esc50`; `m4_testsiz=1`; `test_` anahtarı yok.

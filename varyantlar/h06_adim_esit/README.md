# H06 — adım-eşit çizelge (test sonrası tanısal; `hipotezler/H06.md`)

**Ebeveynden farkı (tek cümle):** iki kolda birden (AST-P = `H00-k4` tarifi, H02 = EAT-AS2M init) eğitim çizelgesi
tam-veri adımına eşitlenir: `n-epochs` 25 → 170, `lrscheduler_start` 5 → 34, `lrscheduler_step` 1 → 7 (k=4'te 5 adım/epoch
→ 850 adım); başka hiçbir şey değişmez.

- Kod değişikliği **yok**. Değişiklik köprüye yalnız `--ayar` ile verilir (`ayar.json`); `rakip_kos.py` `AYAR_IZINLI`
  kümesinde üç anahtar da var ve tarif üzerinden önbellek imzasına girer (kollar çakışmaz; H00-k4 imzası değişmedi).
- `cizelge_kontrol.py` (yerel CPU, eğitim yok): pinli `traintest.py`'deki `MultiStepLR(optimizer,
  list(range(args.lrscheduler_start, 1000, args.lrscheduler_step)), gamma=args.lrscheduler_decay)` satırını kaynaktan alıp
  traintest döngü sırasıyla yürütür. Sonuç `cizelge_kontrol.json`: bozunma 20 (milestone 34, 41, …, 167), lr(ep34) = 1e-5,
  lr(ep35) = 8.5e-6, lr(ep170) = 3.876e-7, 850 / 125 adım, lr-integrali 359.9 / 52.2 (tam veri 355.2) → **kartın
  varsayımı tutuyor**.
- `yorum_testi.py`: `scripts/h06_yorum.py`'yi sahte koşumlarla sınar (her etiket dalı + mekanik DUR'lar).

## Nasıl koşulur (kuyruk `kuyruk/h06.jsonl`; şef Kaggle'da `colab/h06_kaggle.ipynb` ile başlatır)
SE satırı (H02 kolunda ek `--varyant h02_eat`; 25-ep kollarında `--ayar` yok):
```
python scripts/rakip_kos.py --protokol dev --egitim-csv data/splits/lowres_k4_s{s}_dev.csv --seed {s} \
  --ayar n-epochs=170 --ayar lrscheduler_start=34 --ayar lrscheduler_step=7 --ses16-donuk-zorunlu --adim-fold-basi \
  --tahmini-fold-dk 42.6 --son-tarih-pay 1.2 --cikti {RUN_DIR}/metrics.json
```
`--tahmini-fold-dk` + `--son-tarih-pay 1.2` yalnız bütçe kesmesidir (kart: "geçen süre + 1.2 × satır kestirimi > T_max →
yeni satır başlamaz"; `K3_SON_TARIH` = min(oturum + 11.4 sa, oturum + T_max), `scripts/kaggle_h06.py`); sayısal etkisi yok.
Yorum: `python scripts/h06_yorum.py` (koşum sonrası; değiştirilmez, `ONKAYIT-H06.sha256`).

# h03_freqm48 — kart H03 (frekans maskesi freqm 24 → 48), k=8

**Ebeveynden farkı (tek cümle):** `freqm` 24 → 48 (torchaudio `FrequencyMasking(48)`, yalnız eğitimde); timem 96 ve
diğer her şey H00-k8 ile aynı (aynı alt küme s, aynı tohum s).

Kod yok. Yalnız köprü ayarı: `--ayar freqm=48` (`freqm` `AYAR_IZINLI` içinde; `metrics.tarif_sapmasi=1`,
`kosum_bilgi.json → tarif_sapmasi={"freqm": 48}`; önbellek imzası tarifle değişir). Değerlendirmede maske yok:
`run.py:113` `val_audio_conf` freqm=0/timem=0 sabit.

```
# duman (kuyruk tur1 aşama 1) · ön-uçuş/tam (aşama 2/3), s ∈ {0,1,2}
python scripts/rakip_kos.py --protokol dev --egitim-csv data/splits/lowres_k8_s0_dev.csv --seed 0 --ayar freqm=48 --duman --duman-epoch 2 --cikti {RUN_DIR}/metrics.json
python scripts/rakip_kos.py --protokol dev --egitim-csv data/splits/lowres_k8_s{s}_dev.csv --seed {s} --ayar freqm=48 --cikti {RUN_DIR}/metrics.json
```
Kuyrukta (`tur1`) ilk koşan karttır (tur 1 kuyruğunun akış sağlaması).

Yerel akış testi (CPU, 8+8 klip, 2 epoch; ölçüm değil, 2026-10-06): rc=0; `train_loss` 4.0494 / 2.4043 (taban
4.0639 / 2.2621 — maske devrede, kollar farklı); `tarif_sapmasi={"freqm": 48}`.

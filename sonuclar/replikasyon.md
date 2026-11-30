# Replikasyon Kapısı — YEŞİL
*2026-10-06 09:48* · metrik `acc_ast_protokol` (yüksek iyi)

| | değer |
|---|---|
| Literatür değeri/aralığı | 0.956 – 0.9575 |
| Kaynak | Gong ve ark. 2021 Interspeech AST-P 95.6±0.4 (3x5-fold) doi:10.21437/Interspeech.2021-698; resmi log 95.75 (YuanGongND/ast@31088be README) |
| Tolerans (mutlak) | ±0.008 → kabul aralığı [0.948, 0.9655] |
| Bizim baseline (baseline) | **0.952 ± 0.0035** (n=3 seed: 0, 1, 2) |
| Seed değerleri | 0.9545, 0.948, 0.9535 |

**Karar:** YEŞİL — Baseline literatür aralığını tolerans içinde tekrarlıyor. Manipülasyon fazı açılabilir.

Bu tablo makalenin Deneysel Kurulum bölümüne "baseline replikasyonu" olarak girer
(literatür değeri `kaynak: literatur` etiketiyle evidence.json'a alınır).

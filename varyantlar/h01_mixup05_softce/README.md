# h01_mixup05_softce — kart H01 (MixUp 0 → 0.5, yumuşak-hedefli CE ile), k=8

**Ebeveynden farkı (tek cümle):** `mixup` 0 → 0.5 ve bunun kayba ulaşabilmesi için `traintest.py:129`'daki hedef
dönüşümü `torch.argmax(labels.long(), axis=1)` → `labels` (olasılık hedefli `nn.CrossEntropyLoss`); başka her şey
H00-k8 ile aynı (aynı alt küme s, aynı tohum s).

## Dosyalar
| Dosya | Görev |
|---|---|
| `softce.diff` | Tek satırlık birleşik diff (`git apply --check` ile resmî @31088be'ye uygulanabilir; **uygulanmaz**). `validate()` içindeki 300. satıra dokunulmaz. |
| `esdegerlik_kapisi.py` | Kart H01'in ön-kayıtlı eşdeğerlik kapısı (CPU betiği; kuyruk `tur1` aşama 1'in son satırı). |

## Nasıl çalışır (rakip dosyası değişmez — R2)
`scripts/rakip_kos.py --varyant h01_softce` → `scripts/ast_baslat.py --varyant h01_softce` (V1):
1. Resmî `rakip/ast/src/traintest.py` okunur; CRLF→LF normalize içeriğin sha256'sı pin
   `77e60bf5…82c4` (= git blob içeriği @31088be) ile karşılaştırılır; tutmazsa koşum başlamaz.
2. `softce.diff`'ten tek `-`/`+` satırı ve satır no (129) okunur; dosyadaki 129. satır `-` satırıyla birebir aynı olmalı
   ve dosyada tek olmalı.
3. Değiştirilmiş kaynak **bellekte** derlenip `sys.modules["traintest"]` olarak yüklenir; Y3 sarmalayıcıları
   (KayitCE, validate, train) bunun üstüne kurulur; `run.py` `from traintest import train, validate` ile bunu alır.
4. Kayıt: `kosum_bilgi.json → fold_bilgi.dev.mudahaleler` ("V1 h01_softce traintest.py:129 …"), `varyant_yama`;
   `metrics.json → varyant=h01_softce, softce_yamasi=1`. `varyant` + diff sha256 önbellek imzasına girer.

**Koruma:** köprü `mixup>0 ∧ loss=CE ∧ --varyant h01_softce yok` durumunda **rc=2** ile reddeder (AST'de karışık etiket
`labels.long()` ile sıfırlanır, `argmax` tüm-sıfır satırda 0 = "dog" döner; kart H01 "Bulgu").

## Koşum
```
# eşdeğerlik dumanı (yamalı + mixup=0) ve mixup dumanı (kuyruk tur1 aşama 1)
python scripts/rakip_kos.py --protokol dev --egitim-csv data/splits/lowres_k8_s0_dev.csv --seed 0 --varyant h01_softce --duman --duman-epoch 2 --cikti {RUN_DIR}/metrics.json
python scripts/rakip_kos.py --protokol dev --egitim-csv data/splits/lowres_k8_s0_dev.csv --seed 0 --varyant h01_softce --ayar mixup=0.5 --duman --duman-epoch 2 --cikti {RUN_DIR}/metrics.json
# kapı (CPU)
python varyantlar/h01_mixup05_softce/esdegerlik_kapisi.py --kuyruk tur1 --ref-varyant H00-k8_duman --var-varyant H01-esdeg_duman --cikti {RUN_DIR}/metrics.json
# tam (aşama 3), s ∈ {0,1,2}
python scripts/rakip_kos.py --protokol dev --egitim-csv data/splits/lowres_k8_s{s}_dev.csv --seed {s} --varyant h01_softce --ayar mixup=0.5 --cikti {RUN_DIR}/metrics.json
```
Kapı ölçütü (kart H01, ön-kayıtlı): epoch 1 ve 2 `train_loss` göreli farkı ≤ 1e-3 **ve** `val_acc` farkı ≤ 2 klip
(iki epoch'ta da). Tutmazsa rc=4 → kuyruk aşama 1 kapısı "mekanik İHLAL" → **DUR**.

## Yerel akış testleri (CPU, 8+8 klip, batch 2, 2 epoch — ölçüm DEĞİL; 2026-10-06)
| Test | Sonuç |
|---|---|
| yamasız ↔ yamalı + mixup=0 (k8 s0 alt kümesi) | `train_loss` iki epoch'ta **bit-bit aynı** (4.063887596130371 / 2.2620875239372253); 2×8×50 olasılıkta en büyük fark **0.0**; kapı betiği GEÇTİ (rc=0) |
| yamanın gerçekten devrede olduğu | yamalı modülde `train.__code__.co_names` içinde `argmax` YOK, `validate`'te VAR; orijinal `train`'de VAR |
| `--ayar mixup=0.5` yamasız | rc=2 (koruma) |
| `--varyant h01_softce --ayar mixup=0.5` | rc=0; `train_loss` 3.8486 / 2.9614 (karışık hedef; tabanla kıyaslanmaz) |
| kapı betiği, mixup≠0 karşılaştırması | rc=2 (koşullar eşleşmiyor) · bozulmuş `train_loss` (+%0.2) → rc=4 (KAPI TUTMADI) |
| fp32 tek-sıcak: indeks-CE ↔ olasılık-CE | kayıp ve gradyan bit-bit aynı; CPU bf16 autocast altında fark 5e-7 |

# Veri Manifesti: ESC-50 (konu 4.1 / audio-1)

İndirme ve denetim komutu (WS kökünden):
```
python -X utf8 scripts/veri_hazirla.py --hedef data
```
- Tarih: 2026-10-05. İlk koşum indirdi, denetledi ve split üretti (log: `data/_indir_log_ilk_kosum.txt`). Bilinen istisna eklendikten sonra `--indirme-atla` ile yeniden denetlendi. `data/data_manifest.json` bu ikinci koşumun çıktısıdır (16:55 UTC).
- Hedef makine: yerel DESKTOP-IILOO5S (Windows 11). Python 3.14.3, numpy 2.4.4. Betik yalnız stdlib ve numpy kullanır. torch gerekmez.
- Kaynak: `https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip` (resmî repo, GitHub archive).
- Sürüm: master = commit `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6` (2023-10-13, "Update README.md (#27)"). Commit, zip yorumundan okundu ve `git ls-remote` ile GitHub API'de doğrulandı.
- Commit'e sabitlenmiş alternatif URL: `https://github.com/karolpiczak/ESC-50/archive/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6.zip`. Bu zip'in hash'i ölçülmedi.
- Bütün sayılar `data/data_manifest.json` dosyasında. Klip başına envanter `data/esc50_envanter.csv` dosyasında: başlık, dosya/PCM hash, sessizlik.

## Colab/Kaggle'da yeniden üretim
```
!python scripts/veri_hazirla.py --hedef /content/data --zip-sil
```
Betik şunları kendisi doğrular:
1. Zip SHA256 beklenen değere eşit mi. Eşleşmezse yalnız uyarı verir; bu durumda karar içerik parmak izine kalır.
2. İçerik parmak izi, yani audio/*.wav ve meta/esc50.csv dosya hash'lerinin sıralı özeti. Eşleşmezse **hata** verir.
3. Split parmak izi (126 CSV). Eşleşmezse **hata** verir.
4. src_file çoklu-fold listesinin bilinen 4 kaynakla aynı olması. Farklıysa **hata** verir.

Çıkış kodu 0 ise doğrulama geçmiştir, 2 ise başarısızdır. Bu doğrulama Colab'ı taklit eden temiz bir dizinde uçtan uca denendi: yeni indirme yapıldı, `--zip-sil` kullanıldı, sonuç `GECTI` oldu ve üç hash de eşleşti.

## Bütünlük
| ölçü | resmî / beklenen | ölçülen |
|---|---|---|
| zip SHA256 | resmî hash yayımlanmıyor | `805afc618aff80eff0641d51311647871fead5807da68bb18e43a27db47a79ce`. İki bağımsız indirmede aynı çıktı. |
| zip boyutu | konu.md: "~600 MB" | 645 695 005 B (616 MiB) |
| wav sayısı | 2000 | **2000**. meta dışı wav: 0, eksik wav: 0 |
| wav toplam boyut | n/a | 882 088 000 B (841 MiB) |
| açılmış dizin | n/a | 2011 dosya, 884 047 129 B (`du -sh`: 847M) |
| meta/esc50.csv SHA256 | n/a | `ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246` |
| içerik parmak izi | n/a | `6815de987a5131989d5073d6808e03e60a0b236e02eaf8efa69e8fe4f1bb751e` |
| dosya adı ↔ meta tutarlılığı (`{FOLD}-{CLIP_ID}-{TAKE}-{TARGET}.wav`) | n/a | uyumsuz: 0 |
| ses formatı | 44.1 kHz, mono, 5 s | 2000/2000 klip 44 100 Hz, 1 kanal, 16-bit PCM, 220 500 örnek (5.0000 s). **Tümü tutarlı.** |

## Split
Resmî 5-fold CV kullanılıyor. Resmî tasarımda fold ataması kayıt kaynağına göre yapılır. Test fold'ları **kilitli**.

| bölüm | örnek | kaynak |
|---|---|---|
| fold 1 / 2 / 3 / 4 / 5 | 400 / 400 / 400 / 400 / 400 | resmî (`meta/esc50.csv`) |
| fold × sınıf | 250 hücrenin hepsi 8 (min 8, max 8) | resmî |

Bütün split dosyaları `data/splits/` altında. Toplam 126 CSV ve `splits_index.json` var. Sütunlar: `filename, category, target, fold, src_file, take, esc10, rol`. Low-res dosyalarında ek olarak `k, seed, sira` sütunları bulunur.

### Önerilen ana geliştirme protokolü (hesap bütçesi ≈20 GPU-saat ile uyumlu)
| dosya | eğitim | iç-val | test | not |
|---|---|---|---|---|
| `dev_split.csv` | fold 1-3 (1200) | fold 4 (400) | fold 5 (400, `kilitli_test`) | K4 döngüsündeki bütün arama ve seçimler bu dosyayla yapılır. Fold 5'e döngü boyunca bakılmaz. |
| `cv5_fold{F}.csv`, F=1..5 | diğer 4 fold (1600) | yok | fold F (400) | **Final**: seçilmiş konfigürasyon 5-fold CV'de **bir kez** koşulur. Rapor edilen metrik 5 fold'un ortalamasıdır. |

- Fold'lar Freesound kaynağına göre kurulduğu için fold sınırına dayanan her şema src_file gruplamasını korur. Tek istisna aşağıda, Sızıntı (a) başlığında. Bu yüzden ayırmada **seed gerekmedi**.
- Bilinen yanlılık: Fold 4, döngüde iç-val olarak kullanılıyor. Bu nedenle final CV'de fold 4'ün test skoru hafif iyimser olabilir. Bunun için iki sayı ayrıca raporlanacak: (i) 5-fold ortalaması (literatürle karşılaştırılabilir sayı), (ii) **yalnız fold 5 skoru**. Fold 5 hiçbir seçimde kullanılmadığı için gerçekten dokunulmamış tek ölçümdür.

### Alternatif: iç-içe (nested) şema (bütçe yeterse)
| dosya | eğitim | iç-val | test |
|---|---|---|---|
| `nested_fold{F}.csv` | kalan 3 fold (1200) | fold (F mod 5)+1 (400) | fold F (400) |

İç-val eşlemesi F→iç-val şöyle: 1→2, 2→3, 3→4, 4→5, 5→1. Bu eşleme deterministiktir. Her dış fold'da seçim ayrı yapılır, bu yüzden maliyet yaklaşık 5 kat artar. Kullanım önerisi: yalnızca kazanan ve baseline için erken durdurma veya epoch seçimi yapmak.

### Normalizasyon (V5)
Spektrogram ortalama ve std değerleri **yalnız eğitim fold'larından** hesaplanacak. Alternatif olarak AST'nin sabit önceden hesaplanmış istatistikleri kullanılabilir; hangisinin seçildiği beyan edilecek. SpecAugment ve MixUp yalnız eğitimde uygulanır.

## Veri-verimli (low-resource) alt kümeler
- `lowres_k{K}_s{S}_fold{F}.csv`: K ∈ {4, 8, 16, 32}, S ∈ {0..4}, F ∈ {1..5}. Toplam 100 dosya. Havuz, fold F dışındaki 4 fold'dur (sınıf başına 32 klip). Bu yüzden **K=32 tam eğitim kümesine eşittir** (1600 klip). Test, `cv5_fold{F}.csv` içindeki fold F'nin tamamıdır.
- `lowres_k{K}_s{S}_dev.csv`: K ∈ {4, 8, 16}, S ∈ {0..4}. Toplam 15 dosya. Havuz dev eğitim fold'larıdır (fold 1-3, sınıf başına 24 klip), iç-val fold 4'tür. K=32 bu havuzda mümkün olmadığı için üretilmedi; K=24 tam havuz (`dev_split.csv`) anlamına gelir.
- Satır sayıları sınıf başına K×50'dir: K=4 → 200, K=8 → 400, K=16 → 800, K=32 → 1600. Bütün dosyalar doğrulandı.
- **Seçim kuralı:** RNG kullanılmaz, platform ve sürümden bağımsızdır. Önce her sınıfta src_file grupları `sha256("{S}|{bağlam}|src|{src_file}")` ile sıralanır. Sonra her grubun içindeki klipler `sha256("{S}|{bağlam}|clip|{filename}")` ile sıralanır. Ardından **round-robin** uygulanır: önce her kaynaktan 1 klip, sonra ikinciler. K alt kümesi bu sıranın ilk K elemanıdır.
  - Bu kural iç-içeliği garanti eder (k4 ⊂ k8 ⊂ k16 ⊂ k32). Ölçülen ihlal sayısı **0**.
  - Ayrıca K klip, min(K, kaynak sayısı) farklı Freesound kaynağından gelir. Böylece aynı kaydın parçaları seçimi şişirmez.
- Ölçülen kaynak çeşitliliği (sınıf başına farklı src_file, ortalama / min):

| bağlam | k4 | k8 | k16 | k32 |
|---|---|---|---|---|
| fold1..5 | 4.0 / 4 | 8.0 / 8 | 15.76-15.84 / 11-12 | 24.34-24.62 / 11-12 |
| dev | 4.0 / 4 | 7.98 / 7 | 15.18 / 7 | n/a |

- Seed'ler arası farklılık örneği: k4, fold1 için s0 ile s1'in kesişimi 200 klipten 34'ü.
- Split parmak izi (126 CSV): `9a70ffc0e64141d9ee962301cc93fe5e37b389680b5a7c3815b07e888c0e9147`. Yeniden koşumda aynı değer çıktı. Koşumlar bu dosyaları **okur**, yeniden üretmez.

## Dağılım
- 50 sınıfın her birinde 40 klip var. Dengesizlik oranı **1.00**, fold × sınıf her hücrede 8. Piczak'ın 5 ana grubunun her biri 400 klip.
- ESC-10 alt kümesi: **400 klip / 10 sınıf**, her fold'da 80. Sınıflar: chainsaw, clock_tick, crackling_fire, crying_baby, dog, helicopter, rain, rooster, sea_waves, sneezing.
- Take dağılımı: A 1527, B 317, C 88, D 38, E 15, F 7, G 5, H 3.
- 1524 farklı src_file var. Kaynak başına klip sayısının dağılımı: 1 → 1205, 2 → 230, 3 → 51, 4 → 23, 5 → 8, 6 → 2, 7 → 2, 8 → 3.

| ana grup | target:sınıf |
|---|---|
| 0 Hayvan | 0:dog, 1:rooster, 2:pig, 3:cow, 4:frog, 5:cat, 6:hen, 7:insects, 8:sheep, 9:crow |
| 1 Doğal/su | 10:rain, 11:sea_waves, 12:crackling_fire, 13:crickets, 14:chirping_birds, 15:water_drops, 16:wind, 17:pouring_water, 18:toilet_flush, 19:thunderstorm |
| 2 İnsan (konuşma dışı) | 20:crying_baby, 21:sneezing, 22:clapping, 23:breathing, 24:coughing, 25:footsteps, 26:laughing, 27:brushing_teeth, 28:snoring, 29:drinking_sipping |
| 3 İç mekân | 30:door_wood_knock, 31:mouse_click, 32:keyboard_typing, 33:door_wood_creaks, 34:can_opening, 35:washing_machine, 36:vacuum_cleaner, 37:clock_alarm, 38:clock_tick, 39:glass_breaking |
| 4 Dış mekân/kentsel | 40:helicopter, 41:chainsaw, 42:siren, 43:car_horn, 44:engine, 45:train, 46:church_bells, 47:airplane, 48:fireworks, 49:hand_saw |

## Sızıntı denetimi
**(a) src_file → tek fold mu?**
- 1524 kaynağın **1520'si tek fold'da**. **4 kaynak (9 klip) iki fold'a yayılmış.** README'deki "same source file → single fold" iddiasıyla çelişen bir bulgu.
- Bu 4 kaynağın hepsinde iki fold'daki parçalar **farklı sınıf** etiketi taşıyor:

| src_file (Freesound) | fold | klipler / sınıf |
|---|---|---|
| 131943 "Wind up clock with twin bell alarm" | 2, 3 | 2-131943-A-38 clock_tick · 3-131943-A-37 clock_alarm |
| 134049 "cock and hen" | 2, 3 | 2-134049-A-6 hen · 3-134049-A-1 rooster |
| 209698 "Analog Timer" | 4, 5 | 4-209698-A-37 clock_alarm · 5-209698-A-38 clock_tick |
| 234879 "chickensMS" | 4, 5 | 4-234879-A-6 hen · 5-234879-A-1 rooster, 5-234879-B-1 rooster |

- Etki üst sınırı: Etkilenen test klibi fold başına en fazla 3/400, yani fold doğruluğunda ≤0.75 puan; 2000 klip genelinde 9 klip (0.45 puan).
- Etiket sızıntısı değil, **kayıt-ortamı paylaşımı**: aynı kayıttan gelen parça eğitimde başka sınıf etiketiyle görülüyor. Etki yönü belirsiz. Kolaylaştırabilir de (kanal/arka plan ipucu), zorlaştırabilir de (benzer akustik, farklı etiket).
- **Karar:** Karşılaştırılabilirlik için resmî fold'lar değiştirilmez. Bulgu makalede beyan edilecek. İsteğe bağlı duyarlılık analizi: final skor bu 9 klip hariç tutularak da raporlanır. Liste: `data_manifest.json → sizinti.coklu_fold_src_klipleri`.

**(b) İçerik düzeyinde birebir kopya** (header hariç PCM SHA256)
- PCM tam kopya grubu: **0**. Foldlar arası: **0**.
- Baştaki ve sondaki sıfırlar kırpıldıktan sonraki PCM hash'inde de kopya grubu: **0**.
- Dosya SHA256 kopyası: **0**.
- Not: Yakın kopya (aynı kaynağın farklı take'leri) tasarım gereği aynı fold'da tutuluyor. Algısal yakın-kopya (fingerprint) denetimi yapılmadı; bkz. Belirsizlikler.

**(c) Sessizlik / doluluk** (bilgi amaçlı; 50 ms çerçeve, sessiz = RMS < −60 dBFS)
- Ortalama sessiz-çerçeve oranı 0.154, medyan 0.0.
- Sessiz-çerçeve oranına göre klip sayıları: ≥0.25 olan 482, ≥0.50 olan 318, ≥0.75 olan 132, ≥0.90 olan 15. Tamamen sıfır klip yok.
- Dijital sıfır (padding): ortalama sıfır-örnek oranı 0.106. Kliplerin %50'den fazlası sıfır olan klip sayısı 216.
- İlk ve son sıfır dışı örnek arasındaki etkin süre: ortalama 4.52 s, medyan 5.0 s. Etkin süresi tam 5 s olan klip 1531, <2.5 s olan 203, <1 s olan 43.
- Fold ortalamaları (1-5): 0.158 / 0.152 / 0.172 / 0.141 / 0.147. Fold'lar arasında belirgin fark yok.
- En sessiz sınıflar: sneezing 0.648, glass_breaking 0.639, door_wood_knock 0.491, coughing 0.491, rooster 0.48.
- Sürekli sınıflar (airplane, train, church_bells, wind, rain) 0.0.
- Sonuç: Sessizlik oranı sınıfa bağlı. Padding ve zaman-kaydırma tabanlı artırma ile TTA tasarımında bu dikkate alınmalı. Sessizlik ölçümü yalnız istatistik amaçlıdır; test kliplerine başka bir işlem uygulanmadı.

**(d) Resmî README uyarısı:** Bazı Freesound kayıtları sınıfa bağlı biçimde ön-işlenmiş (çoğunlukla bant sınırlama). Bu, veri setinin kendisinde bulunan ve düzeltilmemiş bir bilgi sızıntısı kaynağıdır. Beyan edilecek.

## Lisans ve etik
- **Veri seti bütünü: CC BY-NC 3.0** (LICENSE dosyası). **Ticari kullanım yok.** Proje kapsamı da ticari kullanımı dışlıyor.
- ESC-10 alt kümesi CC BY 3.0.
- Klip düzeyinde lisanslar: Freesound kaynak lisansları LICENSE'ta klip başına listeleniyor. Dağılım: CC0 869, CC-BY 901, CC-BY-NC 170, CC-Sampling+ 60. Toplam 2000.
- Atıf zorunlu: K. J. Piczak, "ESC: Dataset for Environmental Sound Classification", *Proc. 23rd ACM Int. Conf. on Multimedia (MM '15)*, Brisbane, 2015, DOI 10.1145/2733373.2806390. Veri DOI: 10.7910/DVN/YDEPUT.
- Ham ses yeniden dağıtılmayacak (`data/.gitignore`). Kişisel veri yok; kayıtlar çevresel ses.

## Literatürle uyum
| kalem | konu.md / literatür | ölçülen | durum |
|---|---|---|---|
| sınıf | 50 | 50 | uyumlu |
| klip | 2000 | 2000 | uyumlu |
| süre | 5 s | 2000/2000 tam 5.0000 s | uyumlu |
| boyut | "~600 MB" | zip 616 MiB, wav 841 MiB | uyumlu. konu.md'deki sayı zip boyutuna karşılık geliyor. |
| fold | 5 × 400 | 5 × 400 | uyumlu |
| "aynı kaynak → tek fold" (README) | 0 ihlal bekleniyor | **4 kaynak / 9 klip ihlal** | **uyumsuz**. Yukarıda beyan edildi, fold'lar değiştirilmedi. |

- AST çıpası (%95.6) AudioSet ön-eğitimli ve 5-fold ortalamasıdır. Bizim final protokolümüz (`cv5_fold*.csv`) aynı resmî fold'ları kullanıyor, bu yüzden doğrudan karşılaştırılabilir.
- `literatur-cipa.md` K1.5'te paralel olarak hazırlanıyor ve bu yazımda yoktu. Çıpa sayılarıyla karşılaştırma K3'te yapılacak.

## Belirsizlikler
1. **GitHub archive hash kararlılığı:** Zip SHA256 iki indirmede aynıydı. Ancak GitHub arşivi yeniden üretirse veya master ilerlerse hash değişebilir. Bu durumda betik uyarı verir ve kararı içerik parmak izine bırakır.
2. **AudioSet / SSL ön-eğitim çakışması:** AudioSet (YouTube) ile ESC-50 (Freesound) arasında doğrudan klip çakışması denetlenemedi. Ön-eğitim verisi checkpoint düzeyinde beyan edilecek (alan-protokolleri, 04 Ses).
3. **Algısal yakın-kopya:** Farklı kaynak id'li ama aynı ses içeren klipleri (yeniden yükleme, farklı kodlama) yakalamak için audio fingerprint taraması yapılmadı. Bit-düzeyi ve kırpık-PCM düzeyinde 0 kopya çıktı.
4. **Fold 4 yanlılığı:** dev-split kullanıldığında fold 4 seçimde görülmüş olur. Bu yüzden yalnız fold 5 skoru ayrıca raporlanır.
5. `data/.gitignore` yalnız ham veriyi dışlar. Ancak WS kök `.gitignore` dosyası `data/` dizininin tamamını dışlıyor. Split CSV'leri ve manifestin sürüm kontrolüne girmesi isteniyorsa kök kuralın `data/ESC-50-master/` biçimine daraltılması gerekir. Bu karar orkestratörde.

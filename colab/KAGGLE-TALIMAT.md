# Kaggle Talimatı — K5 FİNAL · oturum A → Dataset → oturum B

Kuyrukları, kontrolleri ve kodu şef hazırladı. Senin işin iki defteri **sırayla** Kaggle'da başlatmak, A'nın ürettiği
16 kHz paketini özel Dataset yapmak ve çıktı zip'lerini getirmek. **Defterde hücre veya kod değiştirme.**

> **TEST KİLİDİ BİR KEZ AÇILIR.** Biten bir oturumu "bir daha deneyelim" diye yeniden çalıştırma. Tek istisna aşağıdaki
> "Devam oturumu" (yalnız `75` görülürse). Bir şey ters giderse çıktıyı olduğu gibi şefe getir.

| | Oturum A | Oturum B |
|---|---|---|
| Defter | `colab/k5_final_A_kaggle.ipynb` | `colab/k5_final_B_kaggle.ipynb` |
| İş | 16 kHz'i **bir kez** üret + dondur; k=16 (AST-P + H02) | k=4 ve k=8 (AST-P + H02) |
| Input | `esc50-k3-ws-kod` (yeni `ws_kod.zip`) | `esc50-k3-ws-kod` (**A'dan sonraki** yeni `ws_kod.zip`) + `esc50-audio16k-frozen` |
| Donanım / İnternet | **GPU T4 x2** / **On** | **GPU T4 x2** / **On** |
| Süre | **≈ 5.4 sa** | **≈ 6.4 sa** |
| Çıktı | `runs_k5A.zip` + `audio16k_frozen.zip` (~320 MB) | `runs_k5B.zip` |

## Oturum A
1. **Dataset'i güncelle:** kaggle.com → *Datasets* → `esc50-k3-ws-kod` → *New Version* → `colab/ws_kod.zip` → *Create*.
2. **Defteri içe aktar:** *Code* → *New Notebook* → *File → Import Notebook* → `colab/k5_final_A_kaggle.ipynb`.
3. **Ayarlar:** *Accelerator* **GPU T4 x2**, *Internet* **On**, *Input* yalnız `esc50-k3-ws-kod` (en son sürüm).
4. **Commit:** *Save Version* → **Save & Run All (Commit)** → sürüm adı `k5-final-A`. Tarayıcıyı kapatabilirsin.
5. **Bitince** (sürüm sayfası → *Output*):
   - `runs_k5A.zip`'i indir → WS köküne aç (`deney_workspace/4-1-data-efficient-environmental-sound-classificatio/`):
     `python -c "import zipfile; zipfile.ZipFile(r'<indirilen>.zip').extractall('.')"`
   - `audio16k_frozen.zip`'i indir → kaggle.com → *Datasets* → *New Dataset* → dosyayı yükle → başlık
     **`esc50-audio16k-frozen`** → **Private** → *Create*. (Kaggle zip'i açarsa sorun değil; defter iki biçimi de okur.
     Output sayfası doğrudan "New Dataset" sunuyorsa o da olur.) Dosyayı açma, yeniden sıkıştırma, değiştirme.
6. Şefe **"K5 A bitti"** de + son hücredeki `kuyruk rc: {...}` satırı + `audio16k_frozen.parmakizi.txt` içeriği.
   **Şef "B'ye geç" demeden B'yi başlatma.** Şef A'yı denetler, pini yazar ve yeni `ws_kod.zip` üretir:
   `python scripts/kaggle_k5.py pinle` → `python scripts/ws_kod_paketle.py`.

## Oturum B
1. **Dataset'i güncelle:** `esc50-k3-ws-kod` → *New Version* → şefin verdiği **yeni** `colab/ws_kod.zip` (içinde
   `env/ses16_donuk_pin.json` var; yoksa defter durur).
2. **Defteri içe aktar:** `colab/k5_final_B_kaggle.ipynb`.
3. **Ayarlar:** **GPU T4 x2**, **Internet On**, *Input*: `esc50-k3-ws-kod` (en son sürüm) **+** `esc50-audio16k-frozen`.
4. **Commit:** **Save & Run All (Commit)** → sürüm adı `k5-final-B`.
5. **Bitince:** `runs_k5B.zip`'i indir → WS köküne aç (aynı komut) → şefe **"K5 B bitti"** + `kuyruk rc` satırı.

## Sonucu okuma (`kuyruk rc: {'k5-A': …}` / `{'k5-B': …}`)
- `0` tamam · `1` bazı koşumlar başarısız/ertelendi · `3` **aşama kapısı İHLAL** (kuyruk durdu; rapor
  `sonuclar/beklenti-<kuyruk>-asama<k>.md`) · `4` **dondurulmuş 16 kHz doğrulanamadı → DUR** · `75` süre yetmedi ·
  `76` ön koşul eksik · `77` zaten tamam.
- Defter **doğruluk yazdırmaz** (yalnız rc, fold/epoch/k sayıları, bellek, parmak izi). Sonuç analizi iki oturum bitince
  şefte (`scripts/k5_analiz.py`).

## Sorun giderme
| Belirti | Yapılacak |
|---|---|
| `ws_kod bulunamadı` / `eski sürüm` / `K5 yollarını içermiyor` | Dataset eski sürümde → adım 1 ve 3 |
| `ön-kayıt hash'i tutmuyor → TEST KİLİDİ AÇILMAZ` | **Devam etme**, çıktıyı şefe getir |
| `env/ses16_donuk_pin.json yok` (B) | Şef pinlemedi / eski ws_kod → şefe sor |
| `DUR: dondurulmuş girdi PIN ile tutmadı` / `paket bulunamadı` (B) | Yanlış/eksik Dataset → Input'u kontrol et; düzelmiyorsa şefe getir |
| `2 GPU bekleniyordu` | Accelerator **GPU T4 x2** değil → adım 3 |
| `git clone` / indirme hatası | Internet **On** değil |
| `veri_hazirla.py rc=2` / `16 kHz araci … (sox bekleniyordu)` (A) | **Devam etme**, çıktıyı getir |
| `CUDA out of memory` | **Kendin ayar değiştirme.** Zip'i getir |

## Devam oturumu (YALNIZ `75` görüldüyse)
Aynı defter → *Add Input* → *Notebook Output Files* → bu defterin son sürümü → *Save & Run All*.
- A devamı: önceki çıktının hem `runs_k5A.zip`'i hem `audio16k_frozen.zip`'i girdi olur; paket **yeniden üretilmez**.
- B devamı: Input'ta `esc50-audio16k-frozen` da kalmalı.
Bitmiş satırlar yeniden koşulmaz (`77`); yalnız eksikler aynı komutlarla koşar (bu yeni bir arama değildir).

## H06 — test sonrası tanısal kontrol (dev; tek oturum, ≈ 4.5 sa) — K5 oturumları tamamlandıktan sonra
Test kilidi **açılmaz** (dev, iç-val fold4; fold5 yüklenmez). Defter: `colab/h06_kaggle.ipynb` · kuyruk `h06` (14 satır).
0. **Şef önce:** defterin ilk kod hücresindeki `T_MAX_SA = None` satırına kullanıcı onaylı bütçe tavanını (saat) yazar.
   Boş kalırsa defter ilk hücrede durur. 4.4'te son iki AST-P-25 satırı kesilir; hepsinin sığması için ≥ 4.6.
1. **Dataset'i güncelle:** `esc50-k3-ws-kod` → *New Version* → şefin verdiği yeni `colab/ws_kod.zip` (H06 dosyaları +
   `ONKAYIT-H06.sha256` içinde; yoksa defter durur).
2. **Defteri içe aktar:** `colab/h06_kaggle.ipynb`.
3. **Ayarlar:** **GPU T4 x2**, **Internet On**, *Input*: `esc50-k3-ws-kod` (en son sürüm) **+** `esc50-audio16k-frozen`
   (K5'te oluşturulan; aynı Dataset, yeniden yükleme yok).
4. **Commit:** **Save & Run All (Commit)** → sürüm adı `h06`.
5. **Bitince:** `runs_h06.zip`'i indir → WS köküne aç (yukarıdaki komut) → şefe **"H06 bitti"** + `kuyruk rc` satırı.
- rc: `0` tamam · `1` bazı satırlar başarısız/ertelendi (`75` = T_max bütçe kesmesi) · `3` aşama kapısı İHLAL (rapor
  `sonuclar/beklenti-h06-asama<k>.md`) **ya da** kuyruk daha önce başlatılmış · `76` ön-kayıt / girdi / T_max eksik.
- `ONKAYIT-H06 tutmuyor` → **devam etme**, çıktıyı şefe getir. **Devam oturumu yok:** yarım kalırsa çıktıyı getir; devam
  yalnız şef + kullanıcı kararıyla (`H06_DEVAM_ONAY`).

*K4 talimatları (tur 0–1, tur 2) bu dosyanın önceki sürümlerindeydi; o defterler tamamlandı, yeniden kullanılmaz.*

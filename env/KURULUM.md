# Ortam Kurulumu — 4.1 ESC-50 (K1 hesaplama hedefi: Kaggle 2×T4, yarı-manuel)

Bu dosya ortamın kopyala-çalıştır özetidir; ayrıntılı komutlar başka dosyalarda olduğu için burada tekrarlanmaz.

| Ortam | Amaç | Ölçüm raporu | Kurulum / kilit |
|---|---|---|---|
| Yerel (Windows 11, Python 3.14, CPU, GPU yok) | Kod-akış testleri, analiz betikleri (ÖLÇÜM DEĞİL) | `env/ortam-yerel.md` (rc=20 → GPU yok) | `env/requirements.lock` başlığındaki komut (`env/.venv`, torch 2.11 CPU, timm 0.4.5) |
| Kaggle 2×Tesla T4 (Python 3.13, torch 2.11+cu128) | Bütün ölçüm koşumları (K3, K4, K5) | `env/kaggle/ortam-kaggle.md` | `env/kaggle/requirements-kaggle.lock`; defterler `colab/*.ipynb`, adımlar `colab/KAGGLE-TALIMAT.md` |

- Rakip kurulumu, tarif eşlemesi, protokol farkları ve süre/donanım: `rakip/KURULUM.md` (§3 kopyala-çalıştır komutları).
- Çalışma zamanı müdahaleleri (rakip kodu değişmeden): `rakip/YAMALAR.md` (Y1–Y5).
- Veri: `python scripts/veri_hazirla.py --hedef data` (hash doğrulamalı; `data/data_manifest.md`).
- Ağırlıklar (pinli): `env/ast_ckpt_kaynak.json`, `env/eat_ckpt_kaynak.json`, `env/eat_ssl_ckpt_kaynak.json`.
- K5 dondurulmuş 16 kHz girdi: `env/ses16_donuk_pin.json` (parmak izi b9956353…).
- Kod paketi (Kaggle Dataset `esc50-k3-ws-kod`): `python scripts/ws_kod_paketle.py` → `colab/ws_kod.zip`.

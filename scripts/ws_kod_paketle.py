#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ws_kod_paketle.py — Kaggle Dataset olarak yuklenecek colab/ws_kod.zip'i uretir (WS kokunden).
Icerik: scripts/ (kopru + yardimcilar), _sk/ (konudan-makale kosum/kuyruk/kapi betikleri), data/splits/,
kuyruk/k3-baseline-v2.{jsonl,beklenti.json} (v1 k3-baseline asama 2 OOM ile durdu; yeniden kosulmaz -> pakette yok),
K4: kuyruk/tur*.{jsonl,beklenti.json}, varyantlar/** (softce.diff, eat_adaptor.py, eat_kod/, kapi betikleri; __pycache__ haric),
scripts/kaggle_k4.py, rakip/{KURULUM,YAMALAR}.md, env/{ast,eat,eat_ssl}_ckpt_kaynak.json -> env/yerel_*.json (varsa, bilgi).
Tur 2: scripts/bitbit_kapi.py, kuyruk/tur2-referans.json (tur* glob), hipotezler/ (kartlar + ONKAYIT*.sha256; Kaggle tarafi
da on-kayitla tam olsun — koprude okunmaz).
K5 final: scripts/{kaggle_k5,ses16_donuk,k5_analiz}.py, kuyruk/k5-*.{jsonl,beklenti.json}, hipotezler/K5-final.md +
ONKAYIT-K5.sha256 (rakip_kos --test-kilidi bunlari DOGRULAR), env/ses16_donuk_pin.json (A oturumundan sonra; B'de zorunlu).
H06 (test sonrasi tanisal): scripts/{kaggle_h06,h06_yorum}.py, kuyruk/h06.{jsonl,beklenti.json}, hipotezler/ONKAYIT-H06.sha256
(kaggle_h06.py kos dogrular), varyantlar/h06_adim_esit/.
HARIC: ham ses (data/ESC-50-master), agirliklar (*.pth), runs/, rakip/ast (Kaggle'da git clone + checkout 31088be).
Kod degistiginde yeniden kosulur ve Kaggle Dataset'e yeni surum olarak yuklenir.
  python scripts/ws_kod_paketle.py
"""
import hashlib
import sys
import zipfile
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
SK = WS.parents[1] / ".claude" / "skills" / "konudan-makale" / "scripts"
SK_DOSYALAR = ["kosum.py", "kuyruk.py", "beklenti_kontrol.py", "ortam_raporu.py", "replikasyon_kapisi.py", "leaderboard.py"]
WS_DOSYALAR = ["scripts/rakip_kos.py", "scripts/ast_baslat.py", "scripts/ast_ckpt_hazirla.py", "scripts/veri_hazirla.py",
               "scripts/kaggle_k3.py", "scripts/kaggle_k4.py", "scripts/ws_kod_paketle.py", "scripts/bitbit_kapi.py",
               "scripts/kaggle_k5.py", "scripts/ses16_donuk.py", "scripts/k5_analiz.py",
               "scripts/kaggle_h06.py", "scripts/h06_yorum.py", "kuyruk/h06.jsonl", "kuyruk/h06.beklenti.json",
               "kuyruk/k3-baseline-v2.jsonl", "kuyruk/k3-baseline-v2.beklenti.json",
               "rakip/KURULUM.md", "rakip/YAMALAR.md"]


def main():
    hedef = WS / "colab" / "ws_kod.zip"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    girdiler = []
    for r in WS_DOSYALAR:
        if not (WS / r).exists():
            raise SystemExit(f"HATA: eksik {r}")
        girdiler.append((WS / r, r))
    for f in sorted((WS / "data" / "splits").glob("*")):
        girdiler.append((f, f"data/splits/{f.name}"))
    for f in sorted((WS / "kuyruk").glob("tur*")):  # K4 kuyruklari + on-kayitli beklentiler
        girdiler.append((f, f"kuyruk/{f.name}"))
    for f in sorted((WS / "kuyruk").glob("k5-*")):  # K5 final kuyruklari + on-kayitli beklentiler
        girdiler.append((f, f"kuyruk/{f.name}"))
    if (WS / "env" / "ses16_donuk_pin.json").exists():  # K5 B oturumu: A'nin dondurulmus girdisinin pini
        girdiler.append((WS / "env" / "ses16_donuk_pin.json", "env/ses16_donuk_pin.json"))
    for f in sorted((WS / "varyantlar").rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts and f.suffix not in (".pyc", ".pth", ".safetensors"):
            girdiler.append((f, f.relative_to(WS).as_posix()))
    for f in sorted((WS / "hipotezler").glob("*")):  # on-kayitli kartlar (bilgi; Kaggle'da okunmaz)
        if f.is_file():
            girdiler.append((f, f"hipotezler/{f.name}"))
    for ad in SK_DOSYALAR:
        if not (SK / ad).exists():
            raise SystemExit(f"HATA: SK betigi yok {SK / ad}")
        girdiler.append((SK / ad, f"_sk/{ad}"))
    for ad in ("ast_ckpt_kaynak.json", "eat_ckpt_kaynak.json", "eat_ssl_ckpt_kaynak.json"):
        ek = WS / "env" / ad
        if ek.exists():
            girdiler.append((ek, f"env/yerel_{ad}"))
    h = hashlib.sha256()
    with zipfile.ZipFile(hedef, "w", zipfile.ZIP_DEFLATED) as z:
        for p, rel in girdiler:
            z.write(p, rel)
            h.update(rel.encode()); h.update(p.read_bytes())
    print(f"{hedef} ({hedef.stat().st_size/1e3:.0f} kB, {len(girdiler)} dosya) icerik-ozeti {h.hexdigest()[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

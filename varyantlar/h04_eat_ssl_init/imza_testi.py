#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
imza_testi.py — tur 2 yerel ONBELLEK IMZASI testi (CPU, egitim yok; kart H04/H05 'KRITIK — onbellek imzasi').
`rakip_kos.py --sadece-imza` ile H00 / H02 / H02(--eat-norm as2m) / H04 / H05 (h02_eat --eat-norm esc50) imzalarini
s0 ve s3 icin hesaplar ve sinar:
  (1) H02, H04, H05 imzalari seed basina birbirinden FARKLI (H04/H05 H02 onbellegini donduremez);
  (2) H04 imzasi SSL ckpt'inin kendi parmak izini (c6069fb3…) / sha256'sini (8623072d…), H05 imzasi esc50 degerlerini icerir;
  (3) geriye uyum: H02 (vars. ve --eat-norm as2m) ve H00 imza KAYNAGI, Kaggle tur01 onbellegindeki imza.json ile
      audio16/resample alanlari disinda BIREBIR ayni; bu iki alan Kaggle degeriyle degistirilince hash = tur01 onbellek
      dizini adi (989a39e1… H02 s0, 3866ac05… H00 s0) -> koprudeki degisiklik H02/H00 imzasini degistirmedi.
  python varyantlar/h04_eat_ssl_init/imza_testi.py   (once: imza JSON'lari; bkz. README)
Cikti: varyantlar/h04_eat_ssl_init/imza_testi.json; rc 0 GECTI / 1 KALDI.
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BURASI = Path(__file__).resolve().parent
WS = BURASI.parents[1]
KOLLAR = {"H00": [], "H02": ["--varyant", "h02_eat"], "H02_as2m": ["--varyant", "h02_eat", "--eat-norm", "as2m"],
          "H04": ["--varyant", "h04_eat_ssl"], "H05": ["--varyant", "h02_eat", "--eat-norm", "esc50"]}
TUR01 = {("H02", 0): "989a39e1aeac7865", ("H00", 0): "3866ac0582004d8a", ("H00", 3): "17d6e4d8526d4d0a"}


def imza(kol, s, tmp):
    cmd = [sys.executable, "-X", "utf8", "-W", "ignore", str(WS / "scripts" / "rakip_kos.py"), "--protokol", "dev",
           "--sadece-imza", "--egitim-csv", f"data/splits/lowres_k8_s{s}_dev.csv", "--seed", str(s),
           "--cikti", str(Path(tmp) / f"{kol}_s{s}" / "metrics.json")] + KOLLAR[kol]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=str(WS))
    if r.returncode != 0:
        raise SystemExit(f"{kol} s{s}: rc={r.returncode} {r.stdout[-500:]} {r.stderr[-500:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def h(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def main():
    sonuc, ok = {"imzalar": {}, "denetimler": []}, True

    def den(ad, kosul, ayrinti=""):
        nonlocal ok
        ok &= bool(kosul)
        sonuc["denetimler"].append({"denetim": ad, "sonuc": "GECTI" if kosul else "KALDI", "ayrinti": ayrinti})
        print(f"[imza_testi] {'GECTI' if kosul else 'KALDI'} {ad} {ayrinti}")

    with tempfile.TemporaryDirectory() as tmp:
        I = {(k, s): imza(k, s, tmp) for s in (0, 3) for k in KOLLAR}
    for (k, s), v in I.items():
        sonuc["imzalar"][f"{k}_s{s}"] = v["imza"]
    for s in (0, 3):
        ims = {k: I[(k, s)]["imza"] for k in ("H02", "H04", "H05")}
        den(f"s{s}: H02/H04/H05 imzalari farkli", len(set(ims.values())) == 3, str(ims))
        den(f"s{s}: H02 vars. = H02 --eat-norm as2m", I[("H02", s)]["imza"] == I[("H02_as2m", s)]["imza"])
        vg4 = I[("H04", s)]["imza_kaynak"]["varyant_girdi"]
        den(f"s{s}: H04 imzasi SSL ckpt parmak izi/sha256'sini tasir",
            vg4["eat_ckpt_tensor_parmakizi"].startswith("c6069fb35e47f29a") and vg4["eat_ckpt_sha256"].startswith("8623072d"),
            f"{vg4['eat_ckpt_tensor_parmakizi'][:16]} / {vg4['eat_ckpt_sha256'][:16]}")
        k5 = I[("H05", s)]["imza_kaynak"]
        den(f"s{s}: H05 imzasi esc50 normalizasyonunu tasir",
            k5["tarif"]["dataset_mean"] == -6.627 and k5["tarif"]["dataset_std"] == 5.359
            and k5["varyant_girdi"].get("eat_norm") == "esc50",
            f"tarif {k5['tarif']['dataset_mean']}/{k5['tarif']['dataset_std']}, varyant_girdi.eat_norm={k5['varyant_girdi'].get('eat_norm')}")
    for (k, s), dizin in TUR01.items():
        eski = json.loads((WS / "onbellek" / "fold" / dizin / "imza.json").read_text(encoding="utf-8"))
        yeni = dict(I[(k, s)]["imza_kaynak"])
        farkli = sorted(a for a in set(eski) | set(yeni) if eski.get(a) != yeni.get(a))
        yeni.update({"audio16": eski["audio16"], "resample": eski["resample"]})
        den(f"geriye uyum {k} s{s}: imza kaynagi tur01 ile yalniz audio16/resample'da farkli; Kaggle degeriyle hash = {dizin}",
            set(farkli) <= {"audio16", "resample"} and h(yeni) == dizin, f"farkli alanlar {farkli}; hash {h(yeni)}")
    sonuc["karar"] = "GECTI" if ok else "KALDI"
    (BURASI / "imza_testi.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[imza_testi] {sonuc['karar']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

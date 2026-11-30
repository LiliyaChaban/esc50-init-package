#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
bitbit_kapi.py — tur 2 kuyruk kapisi (CPU, egitim yok). Kart H04/H05 'Mekanik DUR': "herhangi bir kosumun
preds_dev.npz'si ayni seed'li H02 ile bit-bit ayni (onbellek cakismasi ya da yanlis ckpt)".
runs/ altinda rc=0 damgali kosumlari tarar; --hedef varyant(lar)inin her kosumunu --ref varyant(lar)inin AYNI seed'li
her kosumuyla karsilastirir:
  * preds_dev.npz 'olasilik' dizisi bit-bit ayni mi (np.array_equal)
  * onbellek imzasi (kosum_bilgi.json -> onbellek.imza) ayni mi
  * ayni oturum mu (audio_16k parmak izi esit; farkli Kaggle oturumunda sox dither'i farkli -> bit-bit esitlik
    zaten imkansiz, bu ciftler 'bilgi' olarak sayilir)
Varyant adi eslesmesi: 'H04' -> {H04, H04_onucus}; '_duman' kosumlari haric (2 epoch, farkli is).
metrics.json: bitbit_ayni_sayisi, imza_ayni_sayisi, karsilastirilan_cift, ayni_oturum_cift (+ ayrinti listesi).
Cikis: 0 temiz (karsilastirilacak cift yoksa da 0; 'karsilastirilan_cift'=0 yazilir) · 4 MEKANIK DUR (bit-bit/imza ayni).
  python scripts/bitbit_kapi.py --hedef H04 --ref H02 --cikti {RUN_DIR}/metrics.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]


def kosumlar(adlar):
    hedefler = set(adlar) | {f"{a}_onucus" for a in adlar}
    out = []
    for d in sorted((WS / "runs").glob("*/")):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cfg = json.loads(c.read_text(encoding="utf-8"))
        if cfg.get("varyant") not in hedefler or json.loads(dn.read_text(encoding="utf-8")).get("rc") != 0:
            continue
        kb = d / "kosum_bilgi.json"
        pr = d / "preds_dev.npz"
        if not (kb.exists() and pr.exists()):
            continue
        b = json.loads(kb.read_text(encoding="utf-8"))
        out.append({"run": d.name, "varyant": cfg["varyant"], "seed": str(cfg.get("seed")), "preds": pr,
                    "imza": (b.get("onbellek") or {}).get("imza"), "audio16": (b.get("audio_16k") or {}).get("parmakizi")})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hedef", nargs="+", required=True)
    ap.add_argument("--ref", nargs="+", required=True)
    ap.add_argument("--cikti", required=True)
    a = ap.parse_args()
    H, R = kosumlar(a.hedef), kosumlar(a.ref)
    ayr, bitbit, imza_ayni, ayni_oturum = [], 0, 0, 0
    for h in H:
        ph = np.load(h["preds"])["olasilik"]
        for r in R:
            if r["seed"] != h["seed"] or r["run"] == h["run"]:
                continue
            pr = np.load(r["preds"])["olasilik"]
            bb = bool(ph.shape == pr.shape and np.array_equal(ph, pr))
            ia = bool(h["imza"] and h["imza"] == r["imza"])
            ao = bool(h["audio16"] and h["audio16"] == r["audio16"])
            bitbit += bb; imza_ayni += ia; ayni_oturum += ao
            ayr.append({"hedef": h["run"], "ref": r["run"], "seed": h["seed"], "bitbit_ayni": bb, "imza_ayni": ia,
                        "ayni_oturum": ao, "son_epoch_maks_fark": float(np.abs(ph[-1] - pr[-1]).max()) if ph.shape == pr.shape else None})
            print(f"[bitbit_kapi] {h['run']} vs {r['run']} s{h['seed']}: bit-bit {bb} imza {ia} ayni-oturum {ao}")
    M = {"bitbit_ayni_sayisi": bitbit, "imza_ayni_sayisi": imza_ayni, "karsilastirilan_cift": len(ayr),
         "ayni_oturum_cift": ayni_oturum, "hedef": a.hedef, "ref": a.ref, "hedef_kosum": len(H), "ref_kosum": len(R),
         "ayrinti": ayr, "m4_testsiz": 1}
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    Path(a.cikti).write_text(json.dumps(M, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[bitbit_kapi] {len(ayr)} cift ({ayni_oturum} ayni oturum): bit-bit ayni {bitbit}, imza ayni {imza_ayni}")
    if bitbit or imza_ayni:
        print("[bitbit_kapi] MEKANIK DUR (kart H04/H05): onbellek cakismasi ya da yanlis ckpt -> teshis, '-v2' dumandan")
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())

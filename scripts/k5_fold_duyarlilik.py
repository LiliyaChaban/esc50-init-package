#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_fold_duyarlilik.py — Madde 4 (B7): fold-5-yalniz ve fold-4-haric duyarlilik satiri.
(makale icin sonradan eklendi — deney-gelistirici, 2026-10-08; teklif §5)

ON-KAYITSIZ, BETIMSEL. Dayanak: data/data_manifest.md:56,157 taahhudu ("yalniz fold 5 skoru ayrica
raporlanacak"); ONKAYIT-*.sha256 kapsaminda degil, K5-final §11'de yok -> VERI_MANIFESTI_TAAHHUDU_ONKAYIT_DISI.
p-DEGERI URETILMEZ: (i) on-kayitli Holm ailesi genisletilmez; (ii) fold 5'te tek test fold'u 3 seed'de paylasilir.

Gorunumler (her k x kol x seed; metrics.json'dan):
  5fold        = test_acc_son_epoch (uzlasma icin; fold ortalamasindan yeniden hesaplanir)
  fold5        = test_acc_son_epoch_fold5 (hicbir secimde kullanilmamis tek fold)
  fold4_haric  = fold {1,2,3,5} ortalamasi (fold 4 K4'te ic-val olarak secimde goruldu)
Fark satirlari: kol = D_H02_eksi_ASTP (puan), ayni seed eslestirmesi; pozitif_seed = d_s > 0 sayisi.
Not: 1 klip = 0.25 puan (fold5, 400 klip); 5fold'da 0.05 puan.

Calistirma (WS kokunden):  PYTHONIOENCODING=utf-8 python scripts/k5_fold_duyarlilik.py
Cikti: sonuclar/k5-fold-duyarlilik.csv, sonuclar/k5-fold-duyarlilik.json   (rc: 0 tamam, 3 uzlasma dustu)
"""
from pathlib import Path

import numpy as np

import k5_ortak as O

BETIK = Path(__file__).resolve()
ONKAYIT = "VERI_MANIFESTI_TAAHHUDU_ONKAYIT_DISI"
GORUNUMLER = {
    "5fold": (1, 2, 3, 4, 5),
    "fold5": (5,),
    "fold4_haric": (1, 2, 3, 5),
}


def ozet(v):
    v = np.asarray(v, float)
    return [float(v.mean()), float(v.std(ddof=1)), float(v.min()), float(v.max())]


def main():
    G = O.Girdiler()
    K = O.kosumlar(G)
    rapor, M = O.uzlasma(G, K)
    G.ekle(O.WS / "data/data_manifest.md")
    analiz = O.oku_json(O.WS / "sonuclar/k5-analiz.json")

    # ek uzlasma: 5fold gorunumu (fold anahtarlarindan) == test_acc_son_epoch; D == k5-analiz farklar_puan
    for (kol, k, s), m in M.items():
        a = float(np.mean([m[f"test_acc_son_epoch_fold{F}"] for F in O.FOLDLAR]))
        rapor["kontrol_sayisi"] += 1
        if abs(a - float(m["test_acc_son_epoch"])) > O.TOL:
            rapor["ihlaller"].append(f"{kol}-k{k}-s{s}: fold ort {a} != test_acc_son_epoch")
    for k in O.KLAR:
        ref = analiz["k"][str(k)]["birincil"]["farklar_puan"]
        for s in O.SEEDLER:
            d = 100 * (float(M[("H02", k, s)]["test_acc_son_epoch"]) - float(M[("AST-P", k, s)]["test_acc_son_epoch"]))
            rapor["kontrol_sayisi"] += 1
            if abs(d - float(ref[s])) > O.TOL * 100:
                rapor["ihlaller"].append(f"k{k} s{s}: d {d} != k5-analiz farklar_puan {ref[s]}")
    rapor["gecti"] = not rapor["ihlaller"]
    O.kapi_veya_dur(rapor)

    kaynak = f"{BETIK.name}@{O.sha(BETIK)[:8]}"
    bas = ["k", "kol", "gorunum", "birim", "s0", "s1", "s2", "ort", "sd", "min", "maks", "pozitif_seed",
           "onkayit_durumu", "kaynak"]
    satir, J = [], {}
    for k in O.KLAR:
        J[str(k)] = {}
        for g, fl in GORUNUMLER.items():
            deger = {}
            for kol in O.KOLLAR:
                deger[kol] = [float(np.mean([M[(kol, k, s)][f"test_acc_son_epoch_fold{F}"] for F in fl]))
                              for s in O.SEEDLER]
                o = ozet(deger[kol])
                satir.append([k, kol, g, "oran", *[O.yuv(x, 6) for x in deger[kol]], *[O.yuv(x, 6) for x in o],
                              None, ONKAYIT, kaynak])
            d = [100 * (h - a) for h, a in zip(deger["H02"], deger["AST-P"])]
            o = ozet(d)
            poz = int(sum(x > 0 for x in d))
            satir.append([k, "D_H02_eksi_ASTP", g, "puan", *[O.yuv(x, 4) for x in d], *[O.yuv(x, 4) for x in o],
                          poz, ONKAYIT, kaynak])
            J[str(k)][g] = {"AST-P": {"seed": deger["AST-P"], "ort": float(np.mean(deger["AST-P"]))},
                            "H02": {"seed": deger["H02"], "ort": float(np.mean(deger["H02"]))},
                            "D_puan": {"seed": d, "ort": o[0], "sd": o[1], "min": o[2], "maks": o[3],
                                       "pozitif_seed": poz},
                            "klip_basina_puan": 0.25 if g == "fold5" else (0.0625 if g == "fold4_haric" else 0.05)}
        J[str(k)]["fark_D_fold5_eksi_5fold_puan"] = J[str(k)]["fold5"]["D_puan"]["ort"] - J[str(k)]["5fold"]["D_puan"]["ort"]
        J[str(k)]["fark_D_fold4haric_eksi_5fold_puan"] = (J[str(k)]["fold4_haric"]["D_puan"]["ort"]
                                                         - J[str(k)]["5fold"]["D_puan"]["ort"])
    h_csv = O.yaz_csv("sonuclar/k5-fold-duyarlilik.csv", bas, satir)
    out = O.damga(BETIK, G, ONKAYIT,
                  taahhut_kaynagi="data/data_manifest.md:56,157",
                  aciklama=("Fold 4 K4'te ic-val olarak secimde goruldu; fold 5 hicbir secimde kullanilmadi. "
                            "Betimsel duyarlilik satiri; p-degeri yok (Holm ailesi genisletilmez; fold5'te n=3 seed "
                            "tek test fold'unu paylasir)."),
                  csv="sonuclar/k5-fold-duyarlilik.csv", csv_sha256=h_csv,
                  csv_sema={"k": "4|8|16", "kol": "AST-P|H02|D_H02_eksi_ASTP", "gorunum": list(GORUNUMLER),
                            "birim": "oran (dogruluk) | puan (D = 100*(H02-AST-P), ayni seed)",
                            "s0..s2": "seed degerleri", "ort/sd/min/maks": "3 seed ozeti (sd ddof=1)",
                            "pozitif_seed": "yalniz D satirlarinda; d_s>0 olan seed sayisi"},
                  uzlasma=rapor, k=J)
    O.yaz_json("sonuclar/k5-fold-duyarlilik.json", out)
    for k in O.KLAR:
        print(f"k{k}: " + "  ".join(f"{g} D={J[str(k)][g]['D_puan']['ort']:+.2f} "
                                    f"[{J[str(k)][g]['D_puan']['min']:+.2f},{J[str(k)][g]['D_puan']['maks']:+.2f}] "
                                    f"poz {J[str(k)][g]['D_puan']['pozitif_seed']}/3" for g in GORUNUMLER))
    print("yazildi: sonuclar/k5-fold-duyarlilik.csv, sonuclar/k5-fold-duyarlilik.json")


if __name__ == "__main__":
    main()

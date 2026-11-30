#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_ortak.py — makale-uret Faz 1.5 (deney-gelistirici) betiklerinin ortak yardimcilari.
(makale icin sonradan eklendi — deney-gelistirici, 2026-10-08; teklif: makale_workspace/.../notes/eksik-kod-teklifi.md §0)

ON-KAYITSIZ, KESIF/BETIMSEL. Bu modul ve onu kullanan k5_*.py betikleri:
  - yeni egitim/test/GPU isi YAPMAZ; yalniz mevcut runs/ ve sonuclar/ ciktilarini CPU'da yeniden okur;
  - mevcut hicbir dosyanin uzerine YAZMAZ (yaz_* fonksiyonlari yalniz YENI_CIKTILAR listesindeki adlara yazar);
  - her yeniden hesaplanan dogrulugu metrics.json + sonuclar/k5-analiz.json ile <=1e-9 uzlastirir;
    tutmazsa rc=3 ile durur ve CIKTI YAZMAZ (§0.5);
  - K5 birincil test ailesine (3 Holm testi) yeni p-degeri eklemez.

Kosum listesi adlandirma deseninden DEGIL, sonuclar/k5-ikincil.json -> denetim.<kol>-k<K>-s<S>.run alanindan
okunur (k5_analiz.py / k5_ikincil.py ile ayni 18 kosum; duman ve on-ucus dizinleri disarida).
"""
import csv
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
KLAR = (4, 8, 16)
KOLLAR = ("AST-P", "H02")
SEEDLER = (0, 1, 2)
FOLDLAR = (1, 2, 3, 4, 5)
TOL = 1e-9
KATEGORI = ["Animals", "Natural soundscapes & water", "Human non-speech", "Interior/domestic", "Exterior/urban"]
ETIKET = "on-kayitsiz, kesif/betimsel (makale icin sonradan eklendi - deney-gelistirici)"
# Faz 1.5'te YENI uretilen dosyalarin tam listesi. Bu listede olmayan bir yola yazmak rc=2 ile reddedilir
# (mevcut sonuclar/*.csv|json dosyalari -- k5-analiz.json, k5-egri.csv, k5-ikincil.json, tur-butce.csv,
#  hata-kirilim.csv, hata-analizi-sayilar.json, ablasyon.csv ... -- boylece korunur).
YENI_CIKTILAR = {
    "sonuclar/k5-fold-duyarlilik.csv", "sonuclar/k5-fold-duyarlilik.json",
    "sonuclar/k5-nitel-secim.csv", "sonuclar/k5-nitel-secim.json",
    "sonuclar/k5-tur-butce-uzun.csv", "sonuclar/k5-tur-butce-uzun.json",
    "sonuclar/k5-hata-ciftler.csv", "sonuclar/k5-hata-gecis.csv", "sonuclar/k5-hata-zor-klip.csv",
    "sonuclar/k5-hata-kirilim-z.csv", "sonuclar/k5-hata-analizi.json",
    "sonuclar/k5-epoch-egri.csv", "sonuclar/k5-epoch-egri.json",
}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(WS).as_posix()
    except ValueError:
        return str(p)


def oku_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


class Girdiler:
    """Okunan her dosyayi (yol, sha256) olarak kaydeder -> koken damgasi."""

    def __init__(self):
        self._d = {}

    def ekle(self, p: Path):
        p = Path(p)
        if not p.exists():
            raise FileNotFoundError(str(p))
        k = rel(p)
        if k not in self._d:
            self._d[k] = sha(p)
        return p

    def json(self, p: Path):
        return oku_json(self.ekle(p))

    def liste(self):
        return [{"yol": k, "sha256": v} for k, v in sorted(self._d.items())]


def kosumlar(G: Girdiler):
    """{(kol, k, seed): run_id} — sonuclar/k5-ikincil.json -> denetim.*.run (18 kosum)."""
    d = G.json(WS / "sonuclar/k5-ikincil.json")
    out = {}
    for kol in KOLLAR:
        for k in KLAR:
            for s in SEEDLER:
                anahtar = f"{kol}-k{k}-s{s}"
                if anahtar not in d["denetim"]:
                    raise KeyError(f"k5-ikincil.json denetim.{anahtar} yok")
                out[(kol, k, s)] = d["denetim"][anahtar]["run"]
    if len(set(out.values())) != 18:
        raise ValueError("18 benzersiz kosum bekleniyordu")
    return out


def oku_preds(G: Girdiler, run: str):
    p = G.ekle(WS / "runs" / run / "preds.csv")
    with open(p, encoding="utf-8", newline="") as f:
        satirlar = list(csv.DictReader(f))
    return satirlar


def uzlasma(G: Girdiler, K, preds=None):
    """§0.5 mekanik uzlasma kapisi. preds: {(kol,k,s): satirlar} (yoksa okunur).
    Kontroller (her biri <=1e-9):
      (a) preds.csv dogru_son == (tahmin_son == hedef); 2000 satir; fold basina 400; dosya tekil
      (b) preds.csv fold dogrulugu == metrics.json test_acc_son_epoch_fold{F}
      (c) 5-fold ortalamasi == metrics.json test_acc_son_epoch == k5-analiz.json k.<k>.<kol>.seedler.<s>
      (d) D_puan (seed farklarinin ortalamasi) == k5-analiz.json k.<k>.birincil.D_puan
    Dondurur: (rapor_dict, metrics_dict). Ihlal varsa rapor['ihlaller'] doludur."""
    analiz = G.json(WS / "sonuclar/k5-analiz.json")
    ihl, kont = [], 0
    M = {}
    if preds is None:
        preds = {key: oku_preds(G, run) for key, run in K.items()}
    for key, run in K.items():
        kol, k, s = key
        m = G.json(WS / "runs" / run / "metrics.json")
        M[key] = m
        P = preds[key]
        if len(P) != 2000:
            ihl.append(f"{run}: preds.csv satir {len(P)} != 2000")
        if len({r['dosya'] for r in P}) != len(P):
            ihl.append(f"{run}: preds.csv dosya tekil degil")
        accf = []
        for F in FOLDLAR:
            fs = [r for r in P if r["bolum"] == f"fold{F}"]
            if len(fs) != 400:
                ihl.append(f"{run}: fold{F} satir {len(fs)} != 400")
            for r in fs:
                if int(r["dogru_son"]) != int(int(r["tahmin_son"]) == int(r["hedef"])):
                    ihl.append(f"{run}: {r['dosya']} dogru_son tutarsiz")
                    break
            a = float(np.mean([int(r["dogru_son"]) for r in fs])) if fs else float("nan")
            accf.append(a)
            kont += 1
            if not abs(a - float(m[f"test_acc_son_epoch_fold{F}"])) <= TOL:
                ihl.append(f"{run}: fold{F} preds {a} != metrics {m[f'test_acc_son_epoch_fold{F}']}")
        a5 = float(np.mean(accf))
        kont += 2
        if not abs(a5 - float(m["test_acc_son_epoch"])) <= TOL:
            ihl.append(f"{run}: 5-fold {a5} != metrics test_acc_son_epoch {m['test_acc_son_epoch']}")
        ka = float(analiz["k"][str(k)][kol]["seedler"][str(s)])
        if not abs(a5 - ka) <= TOL:
            ihl.append(f"{run}: 5-fold {a5} != k5-analiz {ka}")
    for k in KLAR:
        d = [100 * (float(M[("H02", k, s)]["test_acc_son_epoch"]) - float(M[("AST-P", k, s)]["test_acc_son_epoch"]))
             for s in SEEDLER]
        D = float(np.mean(d))
        kont += 1
        if not abs(D - float(analiz["k"][str(k)]["birincil"]["D_puan"])) <= TOL * 100:
            ihl.append(f"k{k}: D_puan {D} != k5-analiz {analiz['k'][str(k)]['birincil']['D_puan']}")
    return {"kontrol_sayisi": kont, "tolerans": TOL, "ihlaller": ihl, "gecti": not ihl}, M


def kapi_veya_dur(rapor: dict, ad="uzlasma"):
    if rapor.get("ihlaller"):
        print(f"P KAPISI DUSTU ({ad}): {len(rapor['ihlaller'])} ihlal -> rc=3, cikti YAZILMADI")
        for x in rapor["ihlaller"][:30]:
            print("  -", x)
        sys.exit(3)
    print(f"P kapisi ({ad}): {rapor.get('kontrol_sayisi', '?')} kontrol, ihlal 0")


def damga(betik: Path, G: Girdiler, onkayit_durumu: str, **ek):
    d = {
        "uretim": datetime.now().isoformat(timespec="seconds"),
        "uretici": "deney-gelistirici (makale-uret Faz 1.5)",
        "betik": rel(betik),
        "betik_sha256": sha(betik),
        "ortak_modul": rel(Path(__file__)),
        "ortak_modul_sha256": sha(Path(__file__)),
        "onkayit_durumu": onkayit_durumu,
        "etiket": ETIKET,
        "girdiler": G.liste(),
    }
    d.update(ek)
    return d


def _hedef(yol: str) -> Path:
    if yol not in YENI_CIKTILAR:
        print(f"RED: '{yol}' YENI_CIKTILAR listesinde degil (mevcut dosyalarin uzerine yazilmaz) -> rc=2")
        sys.exit(2)
    return WS / yol


def yaz_csv(yol: str, basliklar, satirlar):
    p = _hedef(yol)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(basliklar)
        for r in satirlar:
            w.writerow(["" if v is None else v for v in r])
    os.replace(tmp, p)
    return sha(p)


def yaz_json(yol: str, veri):
    p = _hedef(yol)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)
    return sha(p)


def yuv(x, n=6):
    if x is None:
        return None
    x = float(x)
    if np.isnan(x):
        return None
    return round(x, n)

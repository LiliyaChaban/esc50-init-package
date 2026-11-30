#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
yorum_testi.py — scripts/h06_yorum.py'nin SAHTE kosumlarla sinanmasi (OLCUM DEGIL; gecici dizinde sahte WS kurar).
Her senaryo runs/ altina kart H06'nin dort kolu x 3 seed sahte damgasi yazar (config.json, .done, kosum_bilgi.json,
egriler.json, preds_dev.npz) ve h06_yorum.py'nin etiketini beklenenle karsilastirir. Ayrica kuyruk/h06.beklenti.json
asama 1/2 kapisini (SK beklenti_kontrol.py) gecerli ve bozuk sahte kosumlarla sinar.
  env/.venv/Scripts/python.exe varyantlar/h06_adim_esit/yorum_testi.py [--sk <SK dizini>]
Cikti: yorum_testi_sonuc.json (bu dizin). Cikis 0 = tum senaryolar beklenen etiketi verdi.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BURASI = Path(__file__).resolve().parent
WS = BURASI.parents[1]
YORUM = WS / "scripts" / "h06_yorum.py"
KOL = {"a25": ("H06-ASTP-k4-25", 25, False), "e25": ("H06-H02-k4-25", 25, True),
       "aSE": ("H06-ASTP-k4-ae", 170, False), "eSE": ("H06-H02-k4-ae", 170, True)}
SE = {"n-epochs": 170, "lrscheduler_start": 34, "lrscheduler_step": 7}
FP = "b9956353f6c2f647"
EAT = "5fa59385650eeb7b6c74414461306e055d943523cd7206c181e2d329969fff1b"
N = 100


def lr_dizisi(E):
    bas, adim = (34, 7) if E == 170 else (5, 1)
    ms = list(range(bas, 1000, adim))
    return [1e-5 * 0.85 ** sum(1 for m in ms if m < e) for e in range(1, E + 1)]


def ortak_metrik(h02):
    m = {"gpu_sayisi": 2, "batch_size": 48, "deg_batch_sapmasi": 0, "fold_sayisi": 1, "yerel_akis_testi": 0,
         "m4_testsiz": 1, "ses16_donuk": 1, "resample_sox": 1, "mem_tepe_gib_gpu0": 4.75 if h02 else 13.21,
         "onbellekten_fold": 0, "adim_per_epoch": 5, "run_lrscheduler_decay": 0.85, "protokol": "dev",
         "ses16_parmakizi": FP, "varyant": "h02_eat" if h02 else "yok"}
    if h02:
        m.update({"eat_ckpt_h02_parmakizi_ayni": 1, "eat_bas_disi_eksik": 0, "eat_bas_disi_artan": 0,
                  "eat_belirtec_sayisi": 257, "eat_dataset_mean": -4.268, "eat_dataset_std": 4.569, "eat_ckpt_sha256": EAT})
    return m


def kosum_yaz(kok, run_id, varyant, seed, E, h02, acc, asama=3, sapma=None, bozuk=None, kuyruk="h06", hipotez="H06"):
    bozuk = bozuk or {}
    d = kok / "runs" / run_id
    d.mkdir(parents=True)
    sapma = SE if (sapma is None and E == 170) else (sapma or {})
    lr = lr_dizisi(E)
    if "lr35" in bozuk:
        lr[34] = 1e-5
    komut = ["python", "scripts/rakip_kos.py", "--protokol", "dev", "--egitim-csv",
             f"data/splits/lowres_k4_s{seed}_dev.csv", "--seed", str(seed)]
    json.dump({"run_id": run_id, "varyant": varyant, "seed": str(seed), "hipotez": hipotez, "kuyruk": kuyruk,
               "asama": asama, "komut": komut, "etiket": "sahte"}, open(d / "config.json", "w"))
    m = ortak_metrik(h02)
    m.update({"val_acc_son_epoch": acc, "val_acc": acc, "epoch_sayisi": E, "run_n_epochs": E,
              "run_lrscheduler_start": sapma.get("lrscheduler_start", 5), "run_lrscheduler_step": sapma.get("lrscheduler_step", 1),
              "tarif_sapmasi": 1 if sapma else 0, "tarif_sapmasi_n": len(sapma), "adim_sayilan": 5 * E, "adim_toplam": 5 * E,
              "lr_ilk_epoch": lr[0], "lr_son_epoch": lr[-1], "lr_bozunma_sayisi": sum(1 for a, b in zip(lr, lr[1:]) if b < a),
              "lr_ilk_bozunma_epoch": next((i + 1 for i, x in enumerate(lr) if x < lr[0]), 0),
              "egitim_sure_sn": 2556.0 if E == 170 else 382.0, "egitim_kaybi_son_epoch": 0.7})
    if E >= 35:
        m["lr_ep35"] = lr[34]
    m.update(bozuk.get("metrik", {}))
    json.dump({"rc": bozuk.get("rc", 0), "metrics_var": True, "metrics": m, "sure_sn": m["egitim_sure_sn"]},
              open(d / ".done", "w"))
    json.dump({"tarif_sapmasi": sapma, "fold_bilgi": {"dev": {"son_adim": 5 * E}}}, open(d / "kosum_bilgi.json", "w"))
    acc_egri = list(np.linspace(0.1, acc, E))
    json.dump({"bolumler": {"dev": {"acc": acc_egri, "lr": lr}}}, open(d / "egriler.json", "w"))
    rng = np.random.default_rng(abs(hash((varyant, seed, run_id))) % (2 ** 32))
    hedef = np.arange(N) % 50
    olas = rng.random((E, N, 50)).astype(np.float32) * 0.5
    olas[-1, np.arange(int(acc * N)), hedef[:int(acc * N)]] = 0.99
    if "preds_kopya" in bozuk:
        olas = np.load(bozuk["preds_kopya"])["olasilik"]
    np.savez_compressed(d / "preds_dev.npz", olasilik=olas, hedef=hedef.astype(np.int16))
    return d


def senaryo_kur(kok, deger, secenek_kollar=("a25", "e25", "aSE", "eSE"), bozuk=None, h00=None, ek=None):
    """deger: {kol: [s0, s1, s2] puan}"""
    bozuk = bozuk or {}
    for kol in secenek_kollar:
        ad, E, h02 = KOL[kol]
        for s in range(3):
            b = bozuk.get((kol, s))
            if b == "YOK":
                continue
            kosum_yaz(kok, f"2026101{s}-0{list(KOL).index(kol)}0000_{ad}_s{s}", ad, s, E, h02, deger[kol][s] / 100,
                      asama=2 if (kol == "aSE" and s == 0) else 3, bozuk=b)
    for s, v in enumerate(h00 or []):
        rid = {0: "20261006-085300_H00-k4_onucus_s0", 1: "20261006-092821_H00-k4_onucus_s1", 2: "20261006-094657_H00-k4_s2"}[s]
        kosum_yaz(kok, rid, "H00-k4", s, 25, False, v / 100, kuyruk="tur0", hipotez="H00")
    if ek:
        ek(kok)


def yorum(kok, sk, secenek="A"):
    r = subprocess.run([sys.executable, str(YORUM), "--kok", str(kok), "--sk", str(sk), "--secenek", secenek,
                        "--cikti", "sonuclar/h06-yorum"], capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-3000:])
        return {"etiket": f"HATA rc={r.returncode}"}
    return json.loads((kok / "sonuclar" / "h06-yorum.json").read_text(encoding="utf-8"))


def taban(d25, dse, a25=(79.0, 80.0, 78.0), dSEa=4.0):
    a25 = list(a25)
    e25 = [a + d for a, d in zip(a25, d25)]
    aSE = [a + dSEa for a in a25]
    eSE = [a + d for a, d in zip(aSE, dse)]
    return {"a25": a25, "e25": e25, "aSE": aSE, "eSE": eSE}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sk", default=str(WS.parents[1] / ".claude" / "skills" / "konudan-makale" / "scripts"))
    a = ap.parse_args()
    sk = Path(a.sk)
    K = taban([8, 8, 8.5], [6.5, 6.6, 6.3])
    S = [
        ("01 (i) KORUNDU", K, {}, "A", None, "(i) KORUNDU"),
        ("02 (ii) KUCULDU (a)", taban([8, 8, 8.5], [2, 2.5, 2.2]), {}, "A", None, "(ii) KUCULDU"),
        ("03 (ii) KUCULDU (b) rho<=0.5, c_s<0 3/3", taban([8, 8, 8.5], [7, 1, 4]), {}, "A", None, "(ii) KUCULDU"),
        ("04 (iii) BELIRSIZ", taban([8, 8, 8.5], [7, 2, 4.5]), {}, "A", None, "(iii) BELIRSIZ"),
        ("05 CERCEVE YOK", taban([2, 1, 2.5], [2, 1, 2]), {}, "A", None, "CERCEVE YOK"),
        ("06 INCELE AST-P-SE >= 0.920", taban([8, 8, 8.5], [5, 5, 5], a25=(88.5, 80, 79), dSEa=4.0), {}, "A", None, "INCELE"),
        ("07 INCELE D25 > 13 (R-d)", taban([14, 14, 14.5], [10, 10, 10.5], a25=(75, 74, 75)), {}, "A", None, "INCELE"),
        ("08 INCELE asagi yon SE < 25 - 5", taban([8, 8, 8.5], [8, 8, 8.5], dSEa=-6.0), {}, "A", None, "INCELE"),
        ("09 (i+) KORUNDU-BUYUDU", taban([5, 5.2, 4.8], [9.5, 9.6, 9.3], a25=(80, 80, 80)), {}, "A", None, "(i+) KORUNDU-BUYUDU"),
        ("10 mekanik DUR lr(ep35)", K, {("aSE", 1): {"lr35": 1}}, "A", None, "(iii) YETERSIZ"),
        ("11 n<3 (H02-SE s2 yok)", K, {("eSE", 2): "YOK"}, "A", None, "(iii) YETERSIZ"),
        ("12 mekanik DUR bellek > 14", K, {("aSE", 2): {"metrik": {"mem_tepe_gib_gpu0": 14.2}}}, "A", None, "(iii) YETERSIZ"),
        ("13 mekanik DUR ikinci ses16 parmak izi", K, {("e25", 0): {"metrik": {"ses16_parmakizi": "6d8e6a5a782c3ebc"}}}, "A", None, "(iii) YETERSIZ"),
        ("14 mekanik DUR M4 test anahtari", K, {("a25", 0): {"metrik": {"test_acc_son_epoch": 0.8, "m4_testsiz": 0}}}, "A", None, "(iii) YETERSIZ"),
        ("15 mekanik DUR H02 ckpt sha", K, {("eSE", 0): {"metrik": {"eat_ckpt_sha256": "8623072d" + "0" * 56}}}, "A", None, "(iii) YETERSIZ"),
        ("16 mekanik DUR epoch sayisi", K, {("aSE", 0): {"metrik": {"epoch_sayisi": 25}}}, "A", None, "(iii) YETERSIZ"),
        ("17 basarisiz kosum rc=95 (NaN)", K, {("eSE", 1): {"rc": 95}}, "A", None, "(iii) YETERSIZ"),
        ("18 secenek A- (a25 = H00-k4)", K, {}, "A-", [79.0, 80.0, 78.0], "(i) KORUNDU"),
        ("19 secenek C (i*)", taban([8, 8, 8.5], [6.5, 6.6, 6.3], dSEa=2.0), {}, "C", None, "(i*) KORUNDU (alt sinir)"),
        ("20 secenek C (iii)", taban([8, 8, 8.5], [0, 0, 0], dSEa=6.0), {}, "C", None, "(iii) BELIRSIZ"),
        ("21 sigma_rep (A + H00-k4 var)", K, {}, "A", [78.5, 80.5, 77.0], "(i) KORUNDU"),
    ]
    sonuc, hepsi = [], True
    tmp = Path(tempfile.mkdtemp(prefix="h06_yorum_testi_"))
    try:
        for ad, deger, bozuk, sec, h00, beklenen in S:
            kok = tmp / ad.split()[0]
            kok.mkdir()
            kollar = {"A": ("a25", "e25", "aSE", "eSE"), "A-": ("e25", "aSE", "eSE"), "C": ("e25", "aSE", "a25")}[sec]
            senaryo_kur(kok, deger, kollar, bozuk, h00)
            r = yorum(kok, sk, sec)
            ok = r.get("etiket") == beklenen
            hepsi &= ok
            satir = {"senaryo": ad, "beklenen": beklenen, "etiket": r.get("etiket"), "ok": ok, "gerekce": r.get("gerekce"),
                     "askida": r.get("askidaki_etiket_YAZILMAZ"), "sigma_rep": r.get("sigma_rep_puan"),
                     "mekanik_dur": [d["kod"] for d in r.get("mekanik_dur", [])]}
            sonuc.append(satir)
            print(f"[{'OK' if ok else 'HATA'}] {ad}: {r.get('etiket')} | {str(r.get('gerekce'))[:150]}")
        # bit-bit (R5): H02-SE s2 preds = H02-SE s0 preds
        kok = tmp / "22"
        kok.mkdir()
        senaryo_kur(kok, K, ("a25", "e25", "aSE"))
        kosum_yaz(kok, "20261019-990000_H06-H02-k4-ae_s0", "H06-H02-k4-ae", 0, 170, True, K["eSE"][0] / 100)
        kosum_yaz(kok, "20261019-990001_H06-H02-k4-ae_s1", "H06-H02-k4-ae", 1, 170, True, K["eSE"][1] / 100)
        kaynak = kok / "runs" / "20261019-990000_H06-H02-k4-ae_s0" / "preds_dev.npz"
        kosum_yaz(kok, "20261019-990002_H06-H02-k4-ae_s2", "H06-H02-k4-ae", 2, 170, True, K["eSE"][2] / 100,
                  bozuk={"preds_kopya": str(kaynak)})
        r = yorum(kok, sk)
        ok = r.get("etiket") == "(iii) YETERSIZ" and any(d["kod"] == "R5" for d in r.get("mekanik_dur", []))
        hepsi &= ok
        sonuc.append({"senaryo": "22 R5 bit-bit (H02-SE s2 preds = H02-SE s0 preds)", "etiket": r.get("etiket"), "ok": ok,
                      "mekanik_dur": [d["mesaj"] for d in r.get("mekanik_dur", [])]})
        print(f"[{'OK' if ok else 'HATA'}] 22 R5 bit-bit: {r.get('etiket')} {[d['kod'] for d in r.get('mekanik_dur', [])]}")

        # beklenti kapisi (SK beklenti_kontrol.py) — asama 1 ve 2, gecerli ve bozuk
        def kapi(kok, asama):
            (kok / "kuyruk").mkdir(exist_ok=True)
            shutil.copy2(WS / "kuyruk" / "h06.beklenti.json", kok / "kuyruk" / "h06.beklenti.json")
            r = subprocess.run([sys.executable, str(sk / "beklenti_kontrol.py"), "--kok", str(kok), "--kuyruk", "h06",
                                "--asama", str(asama)], capture_output=True, text=True, encoding="utf-8")
            ihlal = [l for l in r.stdout.splitlines() if "İHLAL |" in l]
            return r.returncode, ihlal
        for ad, ayar, bek in (("k1_gecerli", {}, (0, 1)), ("k1_lr_args_yok", {"run_lrscheduler_start": 5}, (2,)),
                              ("k2_gecerli", {}, (0, 1)), ("k2_lr35_bozuk", {"lr35": 1}, (2,)),
                              ("k2_adim_bozuk", {"metrik": {"adim_sayilan": 125}}, (2,)),
                              ("k2_bellek", {"metrik": {"mem_tepe_gib_gpu0": 14.3}}, (2,))):
            kok = tmp / ad
            asama = 1 if ad.startswith("k1") else 2
            if asama == 1:
                for v, h02 in (("H06-ASTP-k4-ae-duman", False), ("H06-H02-k4-ae-duman", True)):
                    d = kosum_yaz(kok, f"20261019-1{int(h02)}0000_{v}_s0", v, 0, 2, h02, 0.17 + 0.03 * h02, asama=1,
                                  sapma=SE, bozuk={"metrik": {"egitim_sure_sn": 40.0, "adim_sayilan": 10, "adim_toplam": 10,
                                                              "run_lrscheduler_start": 34, "run_lrscheduler_step": 7,
                                                              "lr_bozunma_sayisi": 0, **({k_: v_ for k_, v_ in ayar.items()} if not h02 else {})}})
            else:
                b = {"metrik": ayar.get("metrik", {})}
                if "lr35" in ayar:
                    b["lr35"] = 1
                kosum_yaz(kok, "20261019-200000_H06-ASTP-k4-ae_s0", "H06-ASTP-k4-ae", 0, 170, False, 0.84, asama=2, bozuk=b)
            rc, ihlal = kapi(kok, asama)
            ok = rc in bek
            hepsi &= ok
            sonuc.append({"senaryo": f"beklenti kapisi asama {asama}: {ad}", "rc": rc, "beklenen_rc": list(bek), "ok": ok,
                          "ihlal": ihlal[:4]})
            print(f"[{'OK' if ok else 'HATA'}] beklenti asama {asama} {ad}: rc={rc} ihlal={len(ihlal)} {ihlal[:2]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    (BURASI / "yorum_testi_sonuc.json").write_text(json.dumps({"tamam": hepsi, "senaryolar": sonuc}, ensure_ascii=False,
                                                              indent=1), encoding="utf-8")
    print("SONUC:", "TUM SENARYOLAR BEKLENEN ETIKETI VERDI" if hepsi else "HATA VAR")
    return 0 if hepsi else 1


if __name__ == "__main__":
    sys.exit(main())

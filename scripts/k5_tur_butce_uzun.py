#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_tur_butce_uzun.py — Madde 3: tur/butce uzun-bicim CSV (kart x asama), taslak Sekil 3 ve "Deney kaydi" eki icin.
(makale icin sonradan eklendi — deney-gelistirici, 2026-10-08; teklif §4. Ad, kullanici talimatina uyularak
 teklifteki 'tur_butce_uzun.py' / 'tur-butce-uzun.csv' yerine k5_ onekiyle verildi.)

SUREC_DERLEME: yeni analiz yok; mevcut JSON/damga dosyalarindan derlenir. Turetilen GA'lar betimseldir.
Durustluk kurallari (teklif §4):
  - GA: tahlil/k5-analiz JSON'unda varsa aynen alinir (ga_kaynagi=tahlil). Yoksa saklanan farklar_puan'dan ayni
    t formuluyle turetilir (ga_kaynagi=turetilmis) — ANCAK formul once kayitli GA'lari (H02 n5, H04 n5, H04 D',
    K5 k4/8/16) yeniden uretmelidir; uretemezse turetme yapilmaz (sutun bos).
  - Iki saat ekseni karistirilmaz: kumulatif KUYRUK saati benzersiz kuyruklar uzerinden kart sirasiyla birikir
    (K4+K5); kumulatif BUTCE saati (kurulum dahil, 20 sa uzerinden) yalniz oturum sinirinda (oturumun son satiri)
    doludur. K3 butce disidir (o sutun bos).
  - Dev ve test sayilari ayni satirda karismaz (bolum + metrik sutunlari).
  - p yeniden hesaplanmaz; kaynaktan okunur. K5 satirlarinda p = p_Holm (p_turu=holm).
Uzlasma (rc=3): dev kart degerleri == runs/<id>/metrics.json val_acc_son_epoch (<=1e-9); seed farklari metrics'ten
yeniden hesaplanir ve tahlil farklar_puan ile <=1e-7 puan; K5 icin k5_ortak.uzlasma (preds/metrics/k5-analiz);
kuyruk saatleri KUYRUK.done sure_sn ile tahlil butce / tur-butce.csv (3 ondalik yuvarlama toleransi).

Calistirma (WS kokunden):  PYTHONIOENCODING=utf-8 python scripts/k5_tur_butce_uzun.py
Cikti: sonuclar/k5-tur-butce-uzun.csv, sonuclar/k5-tur-butce-uzun.json
"""
import csv
from pathlib import Path

import numpy as np
from scipy import stats

import k5_ortak as O

BETIK = Path(__file__).resolve()
ONKAYIT = "SUREC_DERLEME"
K3_RUNS = ["20261005-195843_baseline_s0", "20261005-211503_baseline_s1", "20261005-225033_baseline_s2"]


def ga_t(farklar):
    f = np.asarray(farklar, float)
    n = len(f)
    if n < 2:
        return None
    m, se = f.mean(), f.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, n - 1)
    return [float(m - t * se), float(m + t * se)]


def main():
    G = O.Girdiler()
    t1 = G.json(O.WS / "sonuclar/tahlil-tur1-sayilar.json")
    t2 = G.json(O.WS / "sonuclar/tahlil-tur2-sayilar.json")
    an = G.json(O.WS / "sonuclar/k5-analiz.json")
    tb_p = G.ekle(O.WS / "sonuclar/tur-butce.csv")
    with open(tb_p, encoding="utf-8", newline="") as f:
        TB = {r["tur"]: r for r in csv.DictReader(f)}
    KD = {}
    for kd in (t1["kosum_detay"], t2["kosum_detay"]):
        for kart, lst in kd.items():
            KD.setdefault(kart, {})
            for x in lst:
                KD[kart][int(x["seed"])] = x["run"]
    KQ = {}
    for p in sorted((O.WS / "runs/kuyruklar").glob("*.KUYRUK.done")):
        KQ[p.name.replace(".KUYRUK.done", "")] = O.oku_json(G.ekle(p))
    K = O.kosumlar(G)
    rapor, M5 = O.uzlasma(G, K)
    ihl = rapor["ihlaller"]

    # ---- dev degerleri metrics.json'dan
    def val(kart, s):
        run = KD[kart][s]
        return float(G.json(O.WS / "runs" / run / "metrics.json")["val_acc_son_epoch"])

    def kontrol_deger(kart, degerler, ad):
        for s, v in enumerate(degerler):
            rapor["kontrol_sayisi"] += 1
            if abs(val(kart, s) - float(v)) > O.TOL:
                ihl.append(f"{ad}: {kart} s{s} metrics {val(kart, s)} != tahlil {v}")

    def farklar(kart, ebeveyn, n, ref, ad):
        d = [100 * (val(kart, s) - val(ebeveyn, s)) for s in range(n)]
        for s, (a, b) in enumerate(zip(d, ref)):
            rapor["kontrol_sayisi"] += 1
            if abs(a - float(b)) > 1e-7:
                ihl.append(f"{ad}: {kart}-{ebeveyn} s{s} fark {a} != tahlil {b}")
        return d

    H00 = t1["H00"]
    for kart in ("H00-k4", "H00-k8", "H00-k16", "H00-k8-P"):
        kontrol_deger(kart, H00[kart]["degerler"], "tur1.H00")
    kontrol_deger("H00-k8", H00["H00-k8_n5"]["degerler"], "tur1.H00_n5")
    for kart in ("H01", "H02", "H03"):
        kontrol_deger(kart, t1["kartlar"][kart]["degerler"], "tur1.kartlar")
    for kart in ("H01", "H02", "H03", "H04", "H05"):
        kontrol_deger(kart, t2["kartlar"][kart]["degerler"], "tur2.kartlar")

    # ---- GA formul dogrulamasi (kayitli GA'lari yeniden uretmeli)
    k2 = t2["kartlar"]
    dogrula = [("H02_n5", k2["H02"]["eslesmis_n5"]), ("H04_n5_vs_H02", k2["H04"]["A_eslesmis_n5_vs_H02_betimsel"]),
               ("H04_Dprime", k2["H04"]["B_Dprime_H04_eksi_H00k8"])]
    ga_dog = {}
    for ad, e in dogrula:
        g = ga_t(e["farklar_puan"])
        ga_dog[ad] = {"kayitli": e["ga95_puan"], "yeniden": [round(x, 3) for x in g],
                      "esit": all(abs(round(a, 3) - b) < 1e-9 for a, b in zip(g, e["ga95_puan"]))}
    for k in O.KLAR:
        b = an["k"][str(k)]["birincil"]
        g = ga_t(b["farklar_puan"])
        ga_dog[f"K5_k{k}"] = {"kayitli": b["ga95_puan"], "yeniden": g,
                              "esit": all(abs(a - c) < 1e-9 for a, c in zip(g, b["ga95_puan"]))}
    turetme_izinli = all(v["esit"] for v in ga_dog.values())

    # ---- satirlar
    R = []

    def ekle(tur, oturum, kuyruk, kart, ebeveyn, bolum, metrik, k, asama, n, ort, delta, ga, ga_kay, p, p_turu,
             karar, kaynak):
        if ga is None and delta is not None and ga_kay != "yok":
            pass
        R.append(dict(tur=tur, oturum=oturum, kuyruk=kuyruk, kart=kart, ebeveyn=ebeveyn, bolum=bolum, metrik=metrik,
                      k=k, asama=asama, n=n, ort=ort, delta_puan=delta, ga=ga, ga_kaynagi=ga_kay, p=p, p_turu=p_turu,
                      karar=karar, kaynak=kaynak))

    def ga_sec(e, farklar_):
        if e.get("ga95_puan"):
            return list(e["ga95_puan"]), "tahlil"
        if turetme_izinli:
            g = ga_t(farklar_)
            return (g, "turetilmis") if g else (None, "yok")
        return None, "yok"

    # K3 (butce disi)
    k3 = [float(G.json(O.WS / "runs" / r / "metrics.json")["acc_ast_protokol"]) for r in K3_RUNS]
    rapor["kontrol_sayisi"] += 1
    if abs(np.mean(k3) - 0.952) > 5e-5:
        ihl.append(f"K3 acc_ast_protokol ort {np.mean(k3)} != 0.952 (replikasyon.md)")
    ekle("K3", TB["K3"]["oturum"], "k3-baseline, k3-baseline-v2", "AST-P (tam veri)", "", "replikasyon_K3",
         "acc_ast_protokol", 40, "final", 3, float(np.mean(k3)), None, None, "yok", None, "", TB["K3"]["karar"],
         "runs/20261005-*_baseline_s{0,1,2}/metrics.json; tur-butce.csv")
    # K4-0 (tur0) — taban
    ot01 = TB["K4-0 + K4-1"]["oturum"]
    for kart, kk in (("H00-k4", 4), ("H00-k8", 8), ("H00-k16", 16)):
        e = H00[kart]
        ekle("K4-0", ot01, "tur0", kart, "", "dev", "val_acc_son_epoch", kk, "taban", e["n"],
             float(np.mean(e["degerler"])), None, None, "yok", None, "", "TABAN", "tahlil-tur1-sayilar.json H00")
    e = H00["H00-k8-P"]
    d = farklar("H00-k8-P", "H00-k8", 3, [-x for x in H00["plasebo"]["eslesmis_H00_vs_P"]["farklar_puan"]], "plasebo")
    g, gk = ga_sec({}, d)
    ekle("K4-0", ot01, "tur0", "H00-k8-P (plasebo)", "H00-k8", "dev", "val_acc_son_epoch", 8, "plasebo", 3,
         float(np.mean(e["degerler"])), float(np.mean(d)), g, gk, H00["plasebo"]["eslesmis_H00_vs_P"]["p"],
         "eslestirilmis_t", "PLASEBO (gurultu tabani; isaret: P - H00)", "tahlil-tur1-sayilar.json H00.plasebo")
    e = H00["H00-k8_n5"]
    ekle("K4-0", ot01, "tur0", "H00-k8", "", "dev", "val_acc_son_epoch", 8, "taban_n5", 5,
         float(np.mean(e["degerler"])), None, None, "yok", None, "", "TABAN (n=5)", "tahlil-tur1-sayilar.json H00.H00-k8_n5")
    # K4-1 (tur1) — ara kararlar
    k1 = t1["kartlar"]
    kar1 = {"H01": "YETERSIZ (ara, n=2)", "H03": "YETERSIZ (ara, n=2)", "H02": "TUT (ara, n=3)"}
    for kart, kuy in (("H01", "tur1"), ("H03", "tur1"), ("H02", "tur1-h02")):
        e = k1[kart]
        n = e["eslesmis"]["n"]
        d = farklar(kart, "H00-k8", n, e["eslesmis"]["farklar_puan"], "tur1")
        g, gk = ga_sec(e["eslesmis"], d)
        ekle("K4-1", ot01, kuy, kart, "H00-k8", "dev", "val_acc_son_epoch", 8, "ara", n, float(np.mean(e["degerler"])),
             float(np.mean(d)), g, gk, e["eslesmis"]["p"], "eslestirilmis_t", kar1[kart],
             "tahlil-tur1-sayilar.json kartlar; karar: tur-butce.csv")
    # K4-2 (tur2) — kapanis/teyit
    ot2 = TB["K4-2"]["oturum"]
    satir2 = [
        ("tur2-kapanis", "H01", "H00-k8", "kapanis", k2["H01"]["eslesmis"], k2["H01"]["karar"], k2["H01"]["degerler"]),
        ("tur2-kapanis", "H03", "H00-k8", "asama1_n3", k2["H03"]["eslesmis_n3"], k2["H03"]["asama1"], k2["H03"]["degerler"][:3]),
        ("tur2-kapanis", "H02", "H00-k8", "teyit_n5", k2["H02"]["eslesmis_n5"], k2["H02"]["kural_n5_ile_tekrar"], k2["H02"]["degerler"]),
        ("tur2-h04", "H04", "H02", "karar_n3", k2["H04"]["A_eslesmis_n3_vs_H02"], k2["H04"]["A_karar"], k2["H04"]["degerler"][:3]),
        ("tur2-h04", "H04", "H02", "betimsel_n5", k2["H04"]["A_eslesmis_n5_vs_H02_betimsel"], "betimsel (karar n=3'te)", k2["H04"]["degerler"]),
        ("tur2-h04", "H04", "H00-k8", "Dprime_n5", k2["H04"]["B_Dprime_H04_eksi_H00k8"], "betimsel (D')", k2["H04"]["degerler"]),
        ("tur2-h05", "H05", "H02", "karar_n3", k2["H05"]["eslesmis_vs_H02"], k2["H05"]["karar"], k2["H05"]["degerler"]),
        ("tur1-n5-h03", "H03", "H00-k8", "asama2_n5", k2["H03"]["eslesmis_n5"], k2["H03"]["asama2"], k2["H03"]["degerler"]),
    ]
    for kuy, kart, eb, asama, e, karar, deg in satir2:
        n = e["n"]
        d = farklar(kart, eb, n, e["farklar_puan"], f"tur2.{kart}.{asama}")
        g, gk = ga_sec(e, d)
        ekle("K4-2", ot2, kuy, kart, eb, "dev", "val_acc_son_epoch", 8, asama, n, float(np.mean(deg[:n])),
             float(np.mean(d)), g, gk, e["p"], "eslestirilmis_t", karar, "tahlil-tur2-sayilar.json kartlar")
    # K5 (test)
    for tur, kuy, klar in (("K5-A", "k5-A", (16,)), ("K5-B", "k5-B", (4, 8))):
        for k in klar:
            b = an["k"][str(k)]["birincil"]
            ekle(tur, TB[tur]["oturum"], kuy, f"H02-k{k}", f"AST-P-k{k}", "test", "test_acc_son_epoch", k, "final", 3,
                 float(an["k"][str(k)]["H02"]["ort"]), float(b["D_puan"]), list(b["ga95_puan"]), "tahlil",
                 float(b["p_holm"]), "holm", an["kararlar"][str(k)] if isinstance(an.get("kararlar"), dict)
                 and str(k) in an["kararlar"] else b["karar_onerisi"], "k5-analiz.json k.<k>.birincil")

    # ---- saatler
    kuyruk_sa = {q: float(v["sure_sn"]) / 3600 for q, v in KQ.items()}
    # capraz denetim: oturum toplamlari == tur-butce.csv kuyruk_sa (3 ondalik)
    capraz = {"K3": ["k3-baseline", "k3-baseline-v2"], "K4-0 + K4-1": ["tur0", "tur1", "tur1-h02"],
              "K4-2": ["tur2-kapanis", "tur2-h04", "tur2-h05", "tur1-n5-h03"], "K5-A": ["k5-A"], "K5-B": ["k5-B"]}
    capraz_r = {}
    for tur, qs in capraz.items():
        s = sum(kuyruk_sa[q] for q in qs)
        # SAAT toleransi (dogruluk degil): tur-butce.csv kuyruk_sa karisik tanimli — K5 icin baslat->KUYRUK.done
        # duvar saati (k5-ikincil.json kuyruk_sure_sa.duvar_sa), K4 icin 3 ondalik yuvarlanmis parcalarin toplami.
        # KUYRUK.done sure_sn ile fark <= 0.0011 sa (~4 s) beklenir; tolerans 0.002 sa.
        ok = abs(s - float(TB[tur]["kuyruk_sa"])) <= 2e-3
        capraz_r[tur] = {"kuyruklar": qs, "toplam_sa_done_sure_sn": s, "tur_butce_csv": float(TB[tur]["kuyruk_sa"]),
                         "fark_sa": s - float(TB[tur]["kuyruk_sa"]), "tolerans_sa": 2e-3, "esit": ok}
        rapor["kontrol_sayisi"] += 1
        if not ok:
            ihl.append(f"saat capraz denetimi {tur}: {s} != {TB[tur]['kuyruk_sa']}")
    for q, key in (("tur0", "tur0"), ("tur1", "tur1"), ("tur1-h02", "tur1-h02")):
        rapor["kontrol_sayisi"] += 1
        if abs(kuyruk_sa[q] * 3600 - float(t1["butce"][key]["sure_sn_done"])) > 1e-6:
            ihl.append(f"tur1 butce {q} sure_sn uyusmuyor")
    for q in ("tur2-kapanis", "tur2-h04", "tur2-h05", "tur1-n5-h03"):
        rapor["kontrol_sayisi"] += 1
        if abs(kuyruk_sa[q] * 3600 - float(t2["butce"][q]["sure_sn"])) > 1e-6:
            ihl.append(f"tur2 butce {q} sure_sn uyusmuyor")
    rapor["gecti"] = not ihl
    O.kapi_veya_dur(rapor)

    gorulen, kum = set(), 0.0
    oturum_son = {}
    for i, r in enumerate(R):
        oturum_son[r["oturum"]] = i
    butce_tur = {TB[t]["oturum"]: TB[t] for t in TB}
    satirlar = []
    kaynak_b = f"{BETIK.name}@{O.sha(BETIK)[:8]}"
    for i, r in enumerate(R):
        qs = [q.strip() for q in r["kuyruk"].split(",")]
        qsa = sum(kuyruk_sa[q] for q in qs)
        if r["tur"] == "K3":
            kum_s = None
        else:
            for q in qs:
                if q not in gorulen:
                    gorulen.add(q)
                    kum += kuyruk_sa[q]
            kum_s = kum
        son = oturum_son[r["oturum"]] == i
        tb = butce_tur[r["oturum"]]
        tur_ot = float(tb["oturum_sa_kurulum_dahil"]) if son else None
        kb = tb["kumulatif_butce_sa_20_uzerinden"]
        kum_b = float(kb) if (son and kb not in ("", None)) else None
        g = r["ga"]
        satirlar.append([r["tur"], r["oturum"], r["kuyruk"], r["kart"], r["ebeveyn"], r["bolum"], r["metrik"], r["k"],
                         r["asama"], r["n"], O.yuv(r["ort"], 6), O.yuv(r["delta_puan"], 4),
                         O.yuv(g[0], 3) if g else None, O.yuv(g[1], 3) if g else None, r["ga_kaynagi"],
                         O.yuv(r["p"], 5) if r["p"] is not None else None, r["p_turu"], r["karar"],
                         O.yuv(qsa, 4), O.yuv(kum_s, 4), tur_ot, kum_b, r["kaynak"], ONKAYIT, kaynak_b])
    bas = ["tur", "oturum", "kuyruk", "kart", "ebeveyn", "bolum", "metrik", "k", "asama", "n", "ort", "delta_puan",
           "ga95_alt", "ga95_ust", "ga_kaynagi", "p", "p_turu", "karar", "kuyruk_sa", "kumulatif_kuyruk_sa",
           "tur_oturum_sa_kurulum_dahil", "kumulatif_butce_sa_20_uzerinden", "kaynak", "onkayit_durumu", "uretici"]
    h = O.yaz_csv("sonuclar/k5-tur-butce-uzun.csv", bas, satirlar)
    out = O.damga(BETIK, G, ONKAYIT, csv="sonuclar/k5-tur-butce-uzun.csv", csv_sha256=h,
                  satir_sayisi=len(satirlar), ga_formul="ort ± t(0.975, n-1)·sd/√n (sd ddof=1)",
                  ga_formul_dogrulama=ga_dog, ga_turetme_izinli=turetme_izinli,
                  saat_capraz_denetim=capraz_r,
                  saat_notu=("kuyruk_sa: satirin kuyruk(lar)inin KUYRUK.done sure_sn toplami (ayni kuyruk birden cok "
                             "satirda tekrarlanir; kartlara BOLUNMEZ). kumulatif_kuyruk_sa: K4+K5 benzersiz kuyruklar, "
                             "satir sirasiyla. tur_oturum_sa_kurulum_dahil / kumulatif_butce_sa_20_uzerinden: yalniz "
                             "oturumun son satirinda (tur-butce.csv). K3 butce disi."),
                  ek_sutunlar_teklife_gore=["ort (kart ortalamasi)", "kaynak", "onkayit_durumu", "uretici"],
                  bolum_notu="bolum: dev (K4, fold4 ic-val) | test (K5) | replikasyon_K3 (K3, resmi 5-fold tam veri, acc_* anahtari)",
                  uzlasma=rapor)
    O.yaz_json("sonuclar/k5-tur-butce-uzun.json", out)
    print("GA formul dogrulamasi:", {k: v["esit"] for k, v in ga_dog.items()})
    for s in satirlar:
        print(" | ".join("" if x is None else str(x) for x in s[:22]))
    print("yazildi: sonuclar/k5-tur-butce-uzun.csv, sonuclar/k5-tur-butce-uzun.json")


if __name__ == "__main__":
    main()

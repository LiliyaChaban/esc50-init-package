#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_hata_analizi.py — Madde 2: hata_analizi.py'nin (K3.5) K5 uyarlamasi — karisan ciftler, zor klipler,
once/sonra gecisi, sessizlik / kisa olay kirilimi. AST-P ve H02, k in {4,8,16}, 3 seed, son epoch.
(makale icin sonradan eklendi — deney-gelistirici, 2026-10-08; teklif §3)

ONKAYIT_DISI_K35_PLANLI: hata_analizi.py docstring'i K5'te kazanan icin ayni analizi planliyor; ancak bu analiz
ONKAYIT-K5.sha256 kapsaminda degil ve K5-final §11 yalniz sinif dogrulugunu sayiyor -> betimsel, KESIF.
p-DEGERI YOK; yalniz sayim, oran, seed min-maks. Metinde iddia cumlesine tasinmaz.
hata_analizi.py DEGISTIRILMEZ ve cagrilmaz (varsayilan ciktilari K3 dosyalarinin uzerine yazar). Bu uyarlamada
kalibrasyon kalemi olmadigi icin ece/logit_softmax yardimcilarinin importu gerekmedi.

Girdiler: 18 kosumun preds.csv + preds_fold{1..5}.npz (son epoch dilimi) + metrics.json; data/esc50_envanter.csv;
sonuclar/hata-analizi-sayilar.json (yalniz K3 zor 56 klip listesi, okunur); sonuclar/k5-nitel-secim.json (varsa,
hucre sayimi capraz denetimi).
P kapisi (rc=3): k5_ortak.uzlasma + preds.csv tahmin_son == argmax(npz olasilik[-1]) (tum 36000 satir) +
npz hedef/dosya == preds.csv + gecis 'tutarli3' == k5-nitel-secim sayimi == manifest B5.

Calistirma (WS kokunden):  PYTHONIOENCODING=utf-8 python scripts/k5_hata_analizi.py
Cikti: sonuclar/k5-hata-ciftler.csv, k5-hata-gecis.csv, k5-hata-zor-klip.csv, k5-hata-kirilim-z.csv,
       k5-hata-analizi.json
"""
import csv
from collections import Counter
from pathlib import Path

import numpy as np

import k5_ortak as O

BETIK = Path(__file__).resolve()
ONKAYIT = "ONKAYIT_DISI_K35_PLANLI"
BEKLENEN_TUTARLI = {4: (18, 28, 3), 8: (17, 25, 4), 16: (17, 20, 5)}  # manifest B5 (A, B, C)
SESS_KUTU = [(-1, 0.0, "sess=0"), (0.0, 0.25, "0<sess<=0.25"), (0.25, 0.5, "0.25<sess<=0.5"),
             (0.5, 0.75, "0.5<sess<=0.75"), (0.75, 1.01, "sess>0.75")]  # hata_analizi.py:297-298 ile ayni
SURE_K35 = [(0.0, 1.0, "etkin<1s"), (1.0, 2.5, "1-2.5s"), (2.5, 5.0, "2.5-5s"), (5.0, 99.0, "tam 5s")]  # :302-303


def main():
    G = O.Girdiler()
    K = O.kosumlar(G)
    P = {key: O.oku_preds(G, run) for key, run in K.items()}
    rapor, M = O.uzlasma(G, K, P)
    ihl = rapor["ihlaller"]
    env_p = G.ekle(O.WS / "data/esc50_envanter.csv")
    with open(env_p, encoding="utf-8", newline="") as f:
        ENV = {r["filename"]: r for r in csv.DictReader(f)}
    ad = {int(r["target"]): r["category"] for r in ENV.values()}
    k3 = G.json(O.WS / "sonuclar/hata-analizi-sayilar.json")
    K3_ZOR = {z["dosya"] for z in k3["zor_klipler"]}
    if len(K3_ZOR) != int(k3["zor_klip_sayisi_3seed_yanlis"]):
        ihl.append("K3 zor klip listesi sayisi tutarsiz")
    nitel_p = O.WS / "sonuclar/k5-nitel-secim.json"
    nitel = G.json(nitel_p) if nitel_p.exists() else None

    # ---- npz capraz denetimi: preds.csv tahmin_son == argmax(olasilik[-1])
    npz_kontrol, npz_uyumsuz = 0, 0
    for key, run in K.items():
        bydosya = {r["dosya"]: r for r in P[key]}
        for F in O.FOLDLAR:
            z = np.load(G.ekle(O.WS / "runs" / run / f"preds_fold{F}.npz"))
            ol, hd, ds = z["olasilik"], z["hedef"].astype(int), [str(x) for x in z["dosya"]]
            if ol.shape != (25, 400, 50):
                ihl.append(f"{run} fold{F}: npz sekil {ol.shape}")
                continue
            am = ol[-1].argmax(-1)
            for i, d in enumerate(ds):
                r = bydosya.get(d)
                npz_kontrol += 1
                if r is None or int(r["hedef"]) != hd[i] or int(r["tahmin_son"]) != int(am[i]):
                    npz_uyumsuz += 1
    rapor["kontrol_sayisi"] += npz_kontrol
    if npz_uyumsuz:
        ihl.append(f"npz argmax/hedef/dosya != preds.csv: {npz_uyumsuz} satir")

    # ---- klip tablosu
    kaynak_b = f"{BETIK.name}@{O.sha(BETIK)[:8]}"
    C_rows, G_rows, Z_rows, KZ_rows, J = [], [], [], [], {}
    sure = np.array([float(r["kirpik_sure_s"]) for r in ENV.values()])
    # Teklif "kirpik_sure_s ceyrekleri" diyordu; 2000 klibin %78'i tam 5 s oldugundan tum-klip ceyrekleri 5.0'da
    # cokuyor (yalniz 2 grup). Uygulama: ceyrekler 5 s ALTINDAKI klipler uzerinden + ayri "tam 5 s" grubu (sapma,
    # notes/eksik-kod-uygulama.md'de beyan).
    q_sure = [float(x) for x in np.quantile(sure[sure < 5.0], [0.25, 0.5, 0.75])]
    kenar = [0.0] + q_sure + [5.0]
    SURE_Q = [(kenar[i], kenar[i + 1], f"Q{i + 1}<5s [{kenar[i]:.3f},{kenar[i + 1]:.3f})") for i in range(4)]
    SURE_Q.append((5.0, 99.0, "tam 5s"))
    for k in O.KLAR:
        J[str(k)] = {}
        kl = {}
        for kol in O.KOLLAR:
            for s in O.SEEDLER:
                for r in P[(kol, k, s)]:
                    d = kl.setdefault(r["dosya"], {"t": int(r["hedef"]), "fold": int(r["bolum"][4:]),
                                                   "AST-P": [None] * 3, "H02": [None] * 3})
                    d[kol][s] = int(r["tahmin_son"])
        # 1) karisan ciftler
        cift = {}
        for kol in O.KOLLAR:
            yon = [Counter() for _ in O.SEEDLER]
            for d in kl.values():
                for s in O.SEEDLER:
                    if d[kol][s] != d["t"]:
                        yon[s][(d["t"], d[kol][s])] += 1
            yz = [Counter() for _ in O.SEEDLER]
            for s in O.SEEDLER:
                for (a, b), n in yon[s].items():
                    yz[s][tuple(sorted((a, b)))] += n
            cift[kol] = {1: yon, 0: yz}
        ilk10 = {}
        for kol in O.KOLLAR:
            ilk10[kol] = {}
            for yl in (1, 0):
                top = Counter()
                for s in O.SEEDLER:
                    top += cift[kol][yl][s]
                sira = sorted(top.items(), key=lambda x: (-x[1], x[0]))
                ilk10[kol][yl] = {"top": top, "sira": {p: i + 1 for i, (p, _) in enumerate(sira)},
                                  "ilk10": [p for p, _ in sira[:10]]}
        for yl in (1, 0):
            birlesim = sorted(set(ilk10["AST-P"][yl]["ilk10"]) | set(ilk10["H02"][yl]["ilk10"]))
            for kol in O.KOLLAR:
                diger = "H02" if kol == "AST-P" else "AST-P"
                for p in birlesim:
                    ns = [cift[kol][yl][s][p] for s in O.SEEDLER]
                    C_rows.append([k, kol, p[0], ad[p[0]], p[1], ad[p[1]], yl, sum(ns), *ns,
                                   ilk10[kol][yl]["sira"].get(p), int(p in ilk10[kol][yl]["ilk10"]),
                                   ilk10[diger][yl]["top"].get(p, 0), ONKAYIT, kaynak_b])
        ast_top10 = ilk10["AST-P"][0]["ilk10"]
        J[str(k)]["astp_ilk10_yonsuz_toplam"] = {
            "AST-P_n_3seed": int(sum(ilk10["AST-P"][0]["top"][p] for p in ast_top10)),
            "H02_n_3seed_ayni_ciftlerde": int(sum(ilk10["H02"][0]["top"].get(p, 0) for p in ast_top10))}
        h02_top10 = ilk10["H02"][0]["ilk10"]
        J[str(k)]["h02_ilk10_yonsuz_toplam"] = {
            "H02_n_3seed": int(sum(ilk10["H02"][0]["top"][p] for p in h02_top10)),
            "AST-P_n_3seed_ayni_ciftlerde": int(sum(ilk10["AST-P"][0]["top"].get(p, 0) for p in h02_top10))}
        for kol in O.KOLLAR:
            n_h = int(sum(ilk10[kol][1]["top"].values()))
            J[str(k)][kol] = {
                "n_hata_3seed": n_h,
                "ilk10_yonsuz": [{"a": ad[p[0]], "b": ad[p[1]], "n_3seed": int(ilk10[kol][0]["top"][p])}
                                 for p in ilk10[kol][0]["ilk10"]],
                "ilk10_yonlu": [{"gercek": ad[p[0]], "tahmin": ad[p[1]], "n_3seed": int(ilk10[kol][1]["top"][p])}
                                for p in ilk10[kol][1]["ilk10"]],
                "ilk10_yonsuz_hata_payi": float(sum(ilk10[kol][0]["top"][p] for p in ilk10[kol][0]["ilk10"]) / n_h)
                if n_h else None}
            rapor["kontrol_sayisi"] += 1
            beklenen_hata = int(round(sum(3 * 2000 * (1 - float(M[(kol, k, s)]["test_acc_son_epoch"])) / 3
                                          for s in O.SEEDLER)))
            if n_h != beklenen_hata:
                ihl.append(f"k{k} {kol}: hata sayisi {n_h} != metrics'ten {beklenen_hata}")
        # 3) gecis tablosu
        tut = Counter()
        for s in list(O.SEEDLER) + ["tutarli3"]:
            c = Counter()
            for d in kl.values():
                if s == "tutarli3":
                    a = sum(int(d["AST-P"][x] == d["t"]) for x in O.SEEDLER)
                    h = sum(int(d["H02"][x] == d["t"]) for x in O.SEEDLER)
                    hc = {(3, 3): "D", (0, 3): "A", (3, 0): "C", (0, 0): "B"}.get((a, h), "tutarsiz")
                else:
                    a, h = int(d["AST-P"][s] == d["t"]), int(d["H02"][s] == d["t"])
                    hc = {(1, 1): "D", (0, 1): "A", (1, 0): "C", (0, 0): "B"}[(a, h)]
                c[hc] += 1
            G_rows.append([k, s, c["D"], c["A"], c["C"], c["B"], c["tutarsiz"], sum(c.values()), ONKAYIT, kaynak_b])
            J[str(k)].setdefault("gecis", {})[str(s)] = {x: int(c[x]) for x in ["D", "A", "C", "B", "tutarsiz"]}
            if s == "tutarli3":
                tut = c
            else:
                # seed basina: (A - C) / 2000 == H02 - AST-P dogruluk farki (mekanik ozdeslik)
                fark = (c["A"] - c["C"]) / 2000
                ref = float(M[("H02", k, s)]["test_acc_son_epoch"]) - float(M[("AST-P", k, s)]["test_acc_son_epoch"])
                rapor["kontrol_sayisi"] += 1
                if abs(fark - ref) > O.TOL:
                    ihl.append(f"k{k} s{s}: (A-C)/2000 {fark} != metrics farki {ref}")
        rapor["kontrol_sayisi"] += 1
        if (tut["A"], tut["B"], tut["C"]) != BEKLENEN_TUTARLI[k]:
            ihl.append(f"k{k}: tutarli3 {(tut['A'], tut['B'], tut['C'])} != manifest B5 {BEKLENEN_TUTARLI[k]}")
        if nitel is not None:
            ns = nitel["sayim"][str(k)]
            rapor["kontrol_sayisi"] += 1
            if any(ns[x] != tut[x] for x in "ABCD"):
                ihl.append(f"k{k}: tutarli3 != k5-nitel-secim sayimi")
        # 2) zor klipler
        zor = {kol: {dd for dd, d in kl.items() if all(d[kol][s] != d["t"] for s in O.SEEDLER)} for kol in O.KOLLAR}
        for dd in sorted(zor["AST-P"] | zor["H02"]):
            d, e = kl[dd], ENV[dd]
            en_sik = {kol: Counter(ad[x] for x in d[kol] if x != d["t"]).most_common(1) for kol in O.KOLLAR}
            Z_rows.append([k, dd, d["fold"], ad[d["t"]], O.KATEGORI[d["t"] // 10],
                           sum(int(d["AST-P"][s] != d["t"]) for s in O.SEEDLER),
                           sum(int(d["H02"][s] != d["t"]) for s in O.SEEDLER),
                           en_sik["AST-P"][0][0] if en_sik["AST-P"] else "",
                           en_sik["H02"][0][0] if en_sik["H02"] else "",
                           e["sessiz_cerceve_orani"], e["kirpik_sure_s"], int(dd in K3_ZOR), ONKAYIT, kaynak_b])
        J[str(k)]["zor_klip_n"] = {kol: len(zor[kol]) for kol in O.KOLLAR}
        J[str(k)]["zor_kesisim"] = len(zor["AST-P"] & zor["H02"])
        J[str(k)]["zor_yalniz_astp"] = len(zor["AST-P"] - zor["H02"])
        J[str(k)]["zor_yalniz_h02"] = len(zor["H02"] - zor["AST-P"])
        J[str(k)]["k3_zor_56"] = {
            "AST-P_k_rejiminde_3_3_yanlis": len(K3_ZOR & zor["AST-P"]),
            "H02_k_rejiminde_3_3_yanlis": len(K3_ZOR & zor["H02"]),
            "H02_3_3_dogru": int(sum(1 for dd in K3_ZOR if all(kl[dd]["H02"][s] == kl[dd]["t"] for s in O.SEEDLER))),
            "H02_en_az_1_seed_dogru": int(sum(1 for dd in K3_ZOR if any(kl[dd]["H02"][s] == kl[dd]["t"] for s in O.SEEDLER))),
            "not": "K3 = AST-P tam veri 3/3 yanlis 56 klip; k rejiminde ayni kliplerin durumu (betimsel)"}
        # 4) Z gruplari
        for tur, kutular, alan in (("sessizlik_k35", SESS_KUTU, "sessiz_cerceve_orani"),
                                   ("kisa_olay_ceyrek_5s_alti", SURE_Q, "kirpik_sure_s"),
                                   ("kisa_olay_k35_kutu", SURE_K35, "kirpik_sure_s")):
            J[str(k)].setdefault("kirilim", {})[tur] = []
            for lo, hi, gad in kutular:
                def ic(dd):
                    v = float(ENV[dd][alan])
                    if tur == "sessizlik_k35":
                        return v == 0.0 if lo < 0 else (lo < v <= hi)
                    return lo <= v < hi
                ks = [dd for dd in kl if ic(dd)]
                if not ks:
                    continue
                acc = {kol: [float(np.mean([kl[dd][kol][s] == kl[dd]["t"] for dd in ks])) for s in O.SEEDLER]
                       for kol in O.KOLLAR}
                for kol in O.KOLLAR:
                    v = acc[kol]
                    KZ_rows.append([k, kol, tur, gad, len(ks), *[O.yuv(x) for x in v], O.yuv(np.mean(v)),
                                    O.yuv(min(v)), O.yuv(max(v)),
                                    int(round(sum((1 - x) * len(ks) for x in v))), "oran", ONKAYIT, kaynak_b])
                dlt = [100 * (h - a) for h, a in zip(acc["H02"], acc["AST-P"])]
                KZ_rows.append([k, "D_H02_eksi_ASTP", tur, gad, len(ks), *[O.yuv(x, 4) for x in dlt],
                                O.yuv(np.mean(dlt), 4), O.yuv(min(dlt), 4), O.yuv(max(dlt), 4), None, "puan",
                                ONKAYIT, kaynak_b])
                J[str(k)]["kirilim"][tur].append({"grup": gad, "n_klip": len(ks),
                                                 "AST-P_acc_ort": float(np.mean(acc["AST-P"])),
                                                 "H02_acc_ort": float(np.mean(acc["H02"])),
                                                 "D_puan_ort": float(np.mean(dlt)), "D_puan_min": float(min(dlt)),
                                                 "D_puan_maks": float(max(dlt))})
    rapor["npz_satir_kontrol"] = npz_kontrol
    rapor["npz_uyumsuz"] = npz_uyumsuz
    rapor["gecti"] = not ihl
    O.kapi_veya_dur(rapor)

    h1 = O.yaz_csv("sonuclar/k5-hata-ciftler.csv",
                   ["k", "kol", "gercek", "gercek_ad", "tahmin", "tahmin_ad", "yonlu", "n_3seed", "n_s0", "n_s1", "n_s2",
                    "sira_kol_ici", "kol_ilk10_icinde", "diger_kol_n_3seed", "onkayit_durumu", "kaynak"], C_rows)
    h2 = O.yaz_csv("sonuclar/k5-hata-gecis.csv",
                   ["k", "seed", "n_ikisi_dogru", "n_astp_yanlis_h02_dogru", "n_astp_dogru_h02_yanlis", "n_ikisi_yanlis",
                    "n_tutarsiz", "toplam", "onkayit_durumu", "kaynak"], G_rows)
    h3 = O.yaz_csv("sonuclar/k5-hata-zor-klip.csv",
                   ["k", "dosya", "fold", "hedef_ad", "kategori", "astp_yanlis_seed", "h02_yanlis_seed",
                    "astp_en_sik_tahmin_ad", "h02_en_sik_tahmin_ad", "sessiz_cerceve_orani", "kirpik_sure_s", "k3_zor",
                    "onkayit_durumu", "kaynak"], Z_rows)
    h4 = O.yaz_csv("sonuclar/k5-hata-kirilim-z.csv",
                   ["k", "kol", "grup_turu", "grup", "n_klip", "s0", "s1", "s2", "ort", "min", "maks", "n_hata_3seed",
                    "birim", "onkayit_durumu", "kaynak"], KZ_rows)
    out = O.damga(BETIK, G, ONKAYIT,
                  csv={"k5-hata-ciftler.csv": h1, "k5-hata-gecis.csv": h2, "k5-hata-zor-klip.csv": h3,
                       "k5-hata-kirilim-z.csv": h4},
                  sema_notlari={
                      "ciftler": ("her k x yonlu{1: gercek->tahmin, 0: yonsuz (gercek<tahmin indeksi)} icin iki kolun "
                                  "ilk-10 birlesimindeki ciftler; n = 3 seed toplami; sira_kol_ici = kolun tum ciftleri "
                                  "icindeki sira; diger_kol_n_3seed = ayni ciftin diger koldaki sayisi"),
                      "gecis": ("seed 0/1/2: ayni seed eslestirmesi 2x2 (toplam 2000, n_tutarsiz=0); tutarli3: 3/3 seed "
                                "tutarli hucreler (A/B/C/D) + n_tutarsiz; (A-C)/2000 == seed dogruluk farki denetlendi"),
                      "zor_klip": "en az bir kolda 3/3 yanlis klipler; k3_zor = K3 tam veri AST-P 3/3 yanlis 56 klipten mi",
                      "kirilim_z": ("sessizlik_k35: hata_analizi.py:297-298 kutulari; "
                                    "kisa_olay_ceyrek_5s_alti: kirpik_sure_s < 5 s kliplerin ceyrekleri + 'tam 5s' grubu (tum-klip ceyrekleri 5.0'da cokuyor); "
                                    "kisa_olay_k35_kutu: hata_analizi.py:302-303 kutulari (karsilastirilabilirlik icin ek); "
                                    "D satirlari puan")},
                  kirpik_sure_ceyrekleri_5s_alti=q_sure, n_klip_5s_alti=int((sure < 5.0).sum()), p_degeri="yok (betimsel)", uzlasma=rapor, k=J)
    O.yaz_json("sonuclar/k5-hata-analizi.json", out)
    for k in O.KLAR:
        j = J[str(k)]
        print(f"k{k}: hata AST-P {j['AST-P']['n_hata_3seed']} H02 {j['H02']['n_hata_3seed']} | zor {j['zor_klip_n']} "
              f"kesisim {j['zor_kesisim']} | gecis tutarli3 {j['gecis']['tutarli3']} | AST-P ilk10 yonsuz "
              f"{j['astp_ilk10_yonsuz_toplam']} | K3 zor56 {j['k3_zor_56']}")
        print("   AST-P ilk10:", [(x['a'], x['b'], x['n_3seed']) for x in j['AST-P']['ilk10_yonsuz'][:5]])
        print("   H02   ilk10:", [(x['a'], x['b'], x['n_3seed']) for x in j['H02']['ilk10_yonsuz'][:5]])
    print("yazildi: k5-hata-{ciftler,gecis,zor-klip,kirilim-z}.csv, k5-hata-analizi.json")


if __name__ == "__main__":
    main()

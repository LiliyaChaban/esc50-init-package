#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_analiz.py — K5 finalinin ON-KAYITLI analizi (hipotezler/K5-final.md §4–§6; ONKAYIT-K5.sha256 kapsaminda;
kosumdan ONCE yazildi, sonuc gorulduktan sonra DEGISTIRILMEZ — degisirse makalede beyan).

Girdi: runs/*/ (config.json + .done rc=0), kuyruk adi 'k5-' ile baslayan, asama 3, varyant
  'AST-P-k{K}-test' | 'H02-k{K}-test'. Ana metrik test_acc_son_epoch (5-fold ortalamasi, son epoch; secim yok).
Hesap (her k icin; seed s = (alt kume lowres_k{K}_s{s}_fold{F}, tohum s*1000+F)):
  * BIRINCIL: d_s = acc5(H02,k,s) - acc5(AST-P,k,s), s in {0,1,2}; D_k = ort(d_s); eslestirilmis t (iki yonlu, df=n-1);
    Holm duzeltmesi m=3 (k=4,8,16; eksik k'nin p'si 1 sayilir); %95 GA (t).
  * IKINCIL: fold duzeyi 15 cift (s,F): ort, eslestirilmis t p (bagimsizlik varsayimi IHLAL: ayni test fold'u 3 seed'de
    paylasiliyor -> p iyimser, yalniz betimsel), yuzdelik bootstrap %95 GA (10 000, rng 0), pozitif cift sayisi.
  * Literatur kiyasi (ikincil): test_acc_ast_protokol (5-fold ort. egrisinde en iyi epoch; TEST-SECIMLI).
  * Karar onerisi (k basina): GECTI = Holm p < 0.05 ve D_k >= +1.0 puan ve acik kirmizi bayrak yok;
    TERS = Holm p < 0.05 ve D_k <= -1.0; YETERSIZ = n < 3; INCELE = kirmizi bayrak; aksi AYRIM YOK.
    Genel: A = en az bir k GECTI, hic TERS yok, acik kirmizi bayrak yok (tez GECTI k'lerine daraltilir); aksi B.
  * Kirmizi bayraklar (K5-final.md §6): herhangi kol/seed acc5 >= 0.975; H02 k=4 seed acc5 >= 0.940; ayni kol/k'da
    iki seed'in tahminleri bit-bit ayni; Delta_k > tavan (k4 +13, k8 +7, k16 +5 puan); asagi: AST-P acc5 < (k4 .60,
    k8 .75, k16 .82) veya D_k < -5 puan; kol ici monotonluk ihlali > 1 puan; K5 kosumlarinda birden fazla
    ses16 parmak izi (dondurma bozulmus).
Cikti: sonuclar/k5-final-sayilar.json + sonuclar/k5-final.md (karar.md'yi deney-tahlilci yazar).
  python scripts/k5_analiz.py [--kok WS] [--runs runs]
"""
import argparse
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
KLAR = (4, 8, 16)
KOLLAR = ("AST-P", "H02")
MARJ = 0.010            # pratik marj (acc birimi) = +1.0 puan
ALFA = 0.05
TAVAN = {4: 0.13, 8: 0.07, 16: 0.05}
ALT_AST = {4: 0.60, 8: 0.75, 16: 0.82}
UST_MUTLAK = 0.975
H02_K4_YAKIN = 0.940
VAR_RE = re.compile(r"^(AST-P|H02)-k(\d+)-test$")


def t_testi(d):
    """Eslestirilmis t (iki yonlu). d: farklar. Donus (ort, sd, t, p, ga_alt, ga_ust)."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n < 2:
        return (float(d.mean()) if n else float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))
    from scipy import stats
    m, sd = float(d.mean()), float(d.std(ddof=1))
    if sd == 0:
        return m, 0.0, float("inf") if m else 0.0, (0.0 if m else 1.0), m, m
    se = sd / math.sqrt(n)
    t = m / se
    p = float(2 * stats.t.sf(abs(t), n - 1))
    q = float(stats.t.ppf(0.975, n - 1))
    return m, sd, t, p, m - q * se, m + q * se


def holm(pler: dict, m=3):
    """pler: {k: p}; eksik k p=1. Donus {k: p_holm}."""
    tum = {k: (pler.get(k) if pler.get(k) is not None and not math.isnan(pler.get(k)) else 1.0) for k in KLAR}
    sira = sorted(tum, key=lambda k: tum[k])
    out, onceki = {}, 0.0
    for i, k in enumerate(sira):
        v = min(1.0, (m - i) * tum[k])
        onceki = max(onceki, v)
        out[k] = onceki
    return out


def kosumlari_topla(runs: Path):
    kayit, hatalar = {}, []
    for d in sorted(runs.glob("*/")):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cfg = json.loads(c.read_text(encoding="utf-8"))
        if not str(cfg.get("kuyruk") or "").startswith("k5-") or int(cfg.get("asama", 3)) != 3:
            continue
        mt = VAR_RE.match(str(cfg.get("varyant")))
        if not mt:
            continue
        j = json.loads(dn.read_text(encoding="utf-8"))
        if j.get("rc") != 0 or not j.get("metrics_var"):
            continue
        m = j["metrics"]
        anahtar = (mt.group(1), int(mt.group(2)), str(cfg.get("seed")))
        if anahtar in kayit:
            hatalar.append(f"yinelenen basarili kosum {anahtar}: {kayit[anahtar]['run']} ve {d.name}")
            continue
        foldlar = {int(k.rsplit("fold", 1)[1]): float(v) for k, v in m.items()
                   if re.fullmatch(r"test_acc_son_epoch_fold\d", k)}
        kayit[anahtar] = {"run": d.name, "dir": d, "acc5": m.get("test_acc_son_epoch"), "fold": foldlar,
                          "ast_prot": m.get("test_acc_ast_protokol"), "ses16": m.get("ses16_parmakizi"),
                          "lowres_k": m.get("lowres_k"), "fold_sayisi": m.get("fold_sayisi"),
                          "sure": m.get("egitim_sure_sn"), "mem0": m.get("mem_tepe_gib_gpu0"),
                          "loss": m.get("egitim_kaybi_son_epoch"), "kuyruk": cfg.get("kuyruk")}
    return kayit, hatalar


def tahmin_dizileri(d: Path):
    out = {}
    for f in range(1, 6):
        p = d / f"preds_fold{f}.npz"
        if p.exists():
            out[f] = np.load(p)["olasilik"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kok", default=str(WS)); ap.add_argument("--runs", default="runs")
    ap.add_argument("--cikti-json", default="sonuclar/k5-final-sayilar.json")
    ap.add_argument("--cikti-md", default="sonuclar/k5-final.md")
    a = ap.parse_args()
    kok = Path(a.kok)
    runs = Path(a.runs) if Path(a.runs).is_absolute() else kok / a.runs
    K, hatalar = kosumlari_topla(runs)
    bayrak = []   # (k veya None, metin)
    sonuc = {"uretim": datetime.now().isoformat(timespec="seconds"), "kosum_sayisi": len(K), "hatalar": hatalar,
             "marj_puan": MARJ * 100, "alfa": ALFA, "k": {}}

    ses = sorted({v["ses16"] for v in K.values() if v["ses16"]})
    sonuc["ses16_parmakizleri"] = ses
    if len(ses) > 1:
        bayrak.append((None, f"K5 kosumlarinda {len(ses)} farkli ses16 parmak izi: {ses} (dondurma bozulmus)"))
    for v in K.values():
        if v["fold_sayisi"] != 5 or len(v["fold"]) != 5 or v["acc5"] is None:
            hatalar.append(f"{v['run']}: 5 fold degil (fold_sayisi {v['fold_sayisi']})")

    pler = {}
    for k in KLAR:
        r = {}
        degerler = {kol: {s: K[(kol, k, s)]["acc5"] for s in ("0", "1", "2") if (kol, k, s) in K} for kol in KOLLAR}
        for kol in KOLLAR:
            v = list(degerler[kol].values())
            r[kol] = {"n": len(v), "seedler": degerler[kol], "ort": float(np.mean(v)) if v else None,
                      "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                      "kosumlar": {s: K[(kol, k, s)]["run"] for s in degerler[kol]},
                      "ast_protokol_ort": float(np.mean([K[(kol, k, s)]["ast_prot"] for s in degerler[kol]
                                                         if K[(kol, k, s)]["ast_prot"] is not None]))
                      if degerler[kol] else None,
                      "sure_ort_sn": float(np.mean([K[(kol, k, s)]["sure"] or 0 for s in degerler[kol]])) if degerler[kol] else None,
                      "mem0_maks": max([K[(kol, k, s)]["mem0"] or 0 for s in degerler[kol]], default=None),
                      "loss_ort": float(np.mean([K[(kol, k, s)]["loss"] or 0 for s in degerler[kol]])) if degerler[kol] else None}
        ortak = sorted(set(degerler["AST-P"]) & set(degerler["H02"]))
        d = [degerler["H02"][s] - degerler["AST-P"][s] for s in ortak]
        m, sd, t, p, lo, hi = t_testi(d)
        r["birincil"] = {"n": len(d), "seedler": ortak, "farklar_puan": [100 * x for x in d], "D_puan": 100 * m,
                         "sd_puan": 100 * sd if not math.isnan(sd) else None, "t": t, "p": p,
                         "ga95_puan": [100 * lo, 100 * hi]}
        pler[k] = p if len(d) >= 2 else None
        # fold duzeyi (15 cift)
        fd = []
        for s in ortak:
            fa, fh = K[("AST-P", k, s)]["fold"], K[("H02", k, s)]["fold"]
            for f in sorted(set(fa) & set(fh)):
                fd.append(fh[f] - fa[f])
        fm, fsd, ft, fp, _, _ = t_testi(fd)
        rng = np.random.default_rng(0)
        if fd:
            arr = np.asarray(fd)
            bs = arr[rng.integers(0, len(arr), size=(10000, len(arr)))].mean(1)
            bga = [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
        else:
            bga = [None, None]
        r["ikincil_fold"] = {"n": len(fd), "D_puan": 100 * fm if fd else None, "p_t_betimsel": fp,
                             "bootstrap_ga95_puan": bga, "pozitif": int(sum(x > 0 for x in fd)),
                             "negatif": int(sum(x < 0 for x in fd))}
        if r["AST-P"]["ast_protokol_ort"] is not None and r["H02"]["ast_protokol_ort"] is not None:
            r["ikincil_ast_protokol_D_puan"] = 100 * (r["H02"]["ast_protokol_ort"] - r["AST-P"]["ast_protokol_ort"])
        # kirmizi bayraklar (k duzeyi)
        for kol in KOLLAR:
            for s, v in degerler[kol].items():
                if v >= UST_MUTLAK:
                    bayrak.append((k, f"{kol} k{k} s{s} acc5 {v:.4f} >= {UST_MUTLAK} (sizinti denetimi)"))
            for s, v in degerler[kol].items():
                if kol == "H02" and k == 4 and v >= H02_K4_YAKIN:
                    bayrak.append((k, f"H02 k4 s{s} acc5 {v:.4f} >= {H02_K4_YAKIN} (AST-P tam veri 0.9503'e yakin)"))
                if kol == "AST-P" and v < ALT_AST[k]:
                    bayrak.append((k, f"AST-P k{k} s{s} acc5 {v:.4f} < {ALT_AST[k]} (kurulum hatasi denetimi)"))
            # bit-bit ayni seed'ler
            dz = {s: tahmin_dizileri(K[(kol, k, s)]["dir"]) for s in degerler[kol]}
            ss = sorted(dz)
            for i in range(len(ss)):
                for jx in range(i + 1, len(ss)):
                    a_, b_ = dz[ss[i]], dz[ss[jx]]
                    ortf = set(a_) & set(b_)
                    if ortf and all(a_[f].shape == b_[f].shape and np.array_equal(a_[f], b_[f]) for f in ortf):
                        bayrak.append((k, f"{kol} k{k} s{ss[i]} ve s{ss[jx]} tahminleri bit-bit ayni (R5)"))
        for s in ortak:  # kollar ayni mi (plasebo)
            da, dh = tahmin_dizileri(K[("AST-P", k, s)]["dir"]), tahmin_dizileri(K[("H02", k, s)]["dir"])
            ortf = set(da) & set(dh)
            if ortf and all(da[f].shape == dh[f].shape and np.array_equal(da[f], dh[f]) for f in ortf):
                bayrak.append((k, f"k{k} s{s}: AST-P ve H02 tahminleri bit-bit ayni (kol devrede degil)"))
        if len(d) >= 1:
            if m > TAVAN[k]:
                bayrak.append((k, f"D_k{k} {100*m:+.2f} > tavan +{100*TAVAN[k]:.0f} puan (gorulmemis kadar iyi)"))
            if m < -0.05:
                bayrak.append((k, f"D_k{k} {100*m:+.2f} < -5 puan (kurulum hatasi denetimi; dev GA [+2.31,+4.89])"))
        sonuc["k"][str(k)] = r
    for kol in KOLLAR:  # monotonluk
        o = [sonuc["k"][str(k)][kol]["ort"] for k in KLAR]
        if all(x is not None for x in o):
            if o[0] > o[1] + 0.01 or o[1] > o[2] + 0.01:
                bayrak.append((None, f"{kol} monotonluk ihlali > 1 puan: k4 {o[0]:.4f} k8 {o[1]:.4f} k16 {o[2]:.4f}"))
    ph = holm(pler)
    kararlar = {}
    for k in KLAR:
        r = sonuc["k"][str(k)]
        b = r["birincil"]
        b["p_holm"] = ph[k]
        kb = [x for kk, x in bayrak if kk == k]
        if b["n"] < 3:
            karar = "YETERSIZ (n<3)"
        elif kb:
            karar = "INCELE (kirmizi bayrak)"
        elif ph[k] < ALFA and b["D_puan"] >= 100 * MARJ:
            karar = "GECTI"
        elif ph[k] < ALFA and b["D_puan"] <= -100 * MARJ:
            karar = "TERS (AST-P ustun)"
        else:
            karar = "AYRIM YOK"
        b["karar_onerisi"] = karar
        b["kirmizi_bayrak"] = kb
        kararlar[k] = karar
    genel_bayrak = [x for kk, x in bayrak if kk is None]
    gecen = [k for k in KLAR if kararlar[k] == "GECTI"]
    if gecen and not any(v.startswith("TERS") for v in kararlar.values()) and not genel_bayrak \
            and not any(v.startswith("INCELE") for v in kararlar.values()):
        genel = f"A onerisi (GECTI: k = {gecen}; tez bu k'lere daraltilir)"
    elif any(v.startswith("INCELE") for v in kararlar.values()) or genel_bayrak:
        genel = "INCELE (kirmizi bayrak acik; karar denetimden sonra)"
    else:
        genel = "B onerisi (GECTI yok veya TERS var; mekanizma analizi)"
    sonuc["kararlar"] = {str(k): v for k, v in kararlar.items()}
    sonuc["genel_oneri"] = genel
    sonuc["kirmizi_bayraklar"] = [{"k": kk, "bulgu": x} for kk, x in bayrak]
    out = kok / a.cikti_json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sonuc, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    L = [f"# K5 final — on-kayitli analiz (`scripts/k5_analiz.py`, {sonuc['uretim']})", "",
         f"Kosum: {len(K)} · ses16 parmak izi: {', '.join(x for x in ses) or '-'} · marj +{MARJ*100:.1f} puan · "
         f"Holm m=3 · alfa {ALFA}. Karar onerisidir; karar.md deney-tahlilci + kullanici.", "",
         "| k | AST-P ort±sd (n) | H02 ort±sd (n) | D (puan) | seed farklari | p | p_Holm | %95 GA | fold n=15: D / boot GA / +:- | AST-prot D | oneri |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in KLAR:
        r = sonuc["k"][str(k)]
        b, f = r["birincil"], r["ikincil_fold"]

        def kol(x):
            return "—" if x["ort"] is None else f"{x['ort']:.4f}±{(x['sd'] or 0):.4f} ({x['n']})"
        ga = b["ga95_puan"]
        L.append(f"| {k} | {kol(r['AST-P'])} | {kol(r['H02'])} | {b['D_puan']:+.2f} | "
                 f"{', '.join(f'{x:+.2f}' for x in b['farklar_puan'])} | {b['p']:.4g} | {b['p_holm']:.4g} | "
                 f"[{ga[0]:+.2f}, {ga[1]:+.2f}] | {f['D_puan'] if f['D_puan'] is None else round(f['D_puan'], 2)} / "
                 f"{[None if x is None else round(x, 2) for x in f['bootstrap_ga95_puan']]} / {f['pozitif']}:{f['negatif']} | "
                 f"{r.get('ikincil_ast_protokol_D_puan', float('nan')):+.2f} | **{b['karar_onerisi']}** |")
    L += ["", f"**Genel:** {genel}", "", "## Kirmizi bayraklar"]
    L += [f"- {'k' + str(kk) if kk else 'genel'}: {x}" for kk, x in bayrak] or ["- yok"]
    if hatalar:
        L += ["", "## Veri hatalari"] + [f"- {h}" for h in hatalar]
    (kok / a.cikti_md).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())

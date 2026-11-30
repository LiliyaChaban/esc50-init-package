# -*- coding: utf-8 -*-
"""K4c tur tahlili (deney-tahlilci, mod 2) — tur 0 (H00) + tur 1 (H01, H02, H03).

Yeniden uretim (WS kokunden):
    PYTHONIOENCODING=utf-8 python scripts/tahlil_tur1.py
Cikti: sonuclar/tahlil-tur1-sayilar.json (tahlil-tur1.md'deki her sayinin kaynagi)

Yalniz okur: runs/<id>/{metrics.json, egriler.json, preds_dev.npz, datafiles/*.json, config.json},
data/splits/*.csv, data/esc50_envanter.csv, data/data_manifest.json, runs/kuyruklar/*.
Kalibrasyon: hata_analizi.py ile ayni mantik (AST validate() sigmoid yayar -> logit=log(p/(1-p)) -> softmax).
Eslestirme: seed s = (alt kume s, egitim tohumu s); karar s0-s2 uzerinden (H00-k8 5 seed icerir).
"""
import csv, json, math, sys
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy import stats

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts"))
from hata_analizi import ece, logit_softmax  # noqa: E402

RUNS = {
    "H00-k4": ["20261006-085300_H00-k4_onucus_s0", "20261006-092821_H00-k4_onucus_s1", "20261006-094657_H00-k4_s2"],
    "H00-k8": ["20261006-083619_H00-k8_onucus_s0", "20261006-091138_H00-k8_onucus_s1", "20261006-095334_H00-k8_s2",
               "20261006-102245_H00-k8_s3", "20261006-103106_H00-k8_s4"],
    "H00-k16": ["20261006-085927_H00-k16_onucus_s0", "20261006-093441_H00-k16_onucus_s1", "20261006-100208_H00-k16_s2"],
    "H00-k8-P": ["20261006-084437_H00-k8P_onucus_s0", "20261006-092000_H00-k8P_onucus_s1", "20261006-101426_H00-k8-P_s2"],
    "H02": ["20261006-111700_H02_onucus_s0", "20261006-112156_H02_onucus_s1", "20261006-112701_H02_s2"],
    "H03": ["20261006-104227_H03_onucus_s0", "20261006-105046_H03_onucus_s1"],
    "H01": ["20261006-105905_H01_onucus_s0", "20261006-110739_H01_onucus_s1"],
}
# onbellek kopyalari (sure ~2 s) — orijinalle bit-bit ayni olmali
KOPYA = {
    "20261006-094648_H00-k4_s0": "20261006-085300_H00-k4_onucus_s0",
    "20261006-094652_H00-k4_s1": "20261006-092821_H00-k4_onucus_s1",
    "20261006-095325_H00-k8_s0": "20261006-083619_H00-k8_onucus_s0",
    "20261006-095330_H00-k8_s1": "20261006-091138_H00-k8_onucus_s1",
    "20261006-100159_H00-k16_s0": "20261006-085927_H00-k16_onucus_s0",
    "20261006-100203_H00-k16_s1": "20261006-093441_H00-k16_onucus_s1",
    "20261006-101417_H00-k8-P_s0": "20261006-084437_H00-k8P_onucus_s0",
    "20261006-101421_H00-k8-P_s1": "20261006-092000_H00-k8P_onucus_s1",
    "20261006-112652_H02_s0": "20261006-111700_H02_onucus_s0",
    "20261006-112656_H02_s1": "20261006-112156_H02_onucus_s1",
    "20261006-104218_H00-k8_onucus_s0": "20261006-083619_H00-k8_onucus_s0",
    "20261006-104223_H00-k8_onucus_s1": "20261006-091138_H00-k8_onucus_s1",
    "20261006-111651_H00-k8_onucus_s0": "20261006-083619_H00-k8_onucus_s0",
    "20261006-111655_H00-k8_onucus_s1": "20261006-091138_H00-k8_onucus_s1",
}
Z1 = {40, 47, 35, 44, 41, 36, 16, 11, 45, 49}  # hata_analizi.py KUME (post-hoc; yalniz betimsel)


def jl(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def eslesmis(a, b):
    d = np.array(a) - np.array(b)
    n = len(d)
    r = {"n": n, "farklar_puan": [round(100 * x, 3) for x in d], "ort_puan": round(100 * d.mean(), 4)}
    if n >= 2 and d.std(ddof=1) > 0:
        t = d.mean() / (d.std(ddof=1) / math.sqrt(n))
        r.update(sd_puan=round(100 * d.std(ddof=1), 4), t=round(t, 3),
                 p=round(float(2 * stats.t.sf(abs(t), n - 1)), 4))
    return r


def main():
    env = {r["filename"]: r for r in csv.DictReader(open(WS / "data/esc50_envanter.csv", encoding="utf-8"))}
    man = jl(WS / "data/data_manifest.json")
    coklu = set(man["sizinti"]["coklu_fold_src_klipleri"])
    O = {"uretim": datetime.now().isoformat(timespec="seconds")}

    # ---------- bit-bit: onbellek kopyalari ve seedler arasi ----------
    bit = {"kopya_orijinal_ayni": {}, "seedler_arasi_ayni": []}
    for k, v in KOPYA.items():
        a = np.load(WS / "runs" / k / "preds_dev.npz")["olasilik"]
        b = np.load(WS / "runs" / v / "preds_dev.npz")["olasilik"]
        bit["kopya_orijinal_ayni"][k] = bool(np.array_equal(a, b))
    for var, rl in RUNS.items():
        P = [np.load(WS / "runs" / r / "preds_dev.npz")["olasilik"] for r in rl]
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                if np.array_equal(P[i], P[j]):
                    bit["seedler_arasi_ayni"].append([rl[i], rl[j]])
    # plasebo vs H00 (ayni alt kume, farkli tohum) bit-bit ayni olmamali
    bit["plasebo_vs_H00_ayni"] = [bool(np.array_equal(
        np.load(WS / "runs" / a / "preds_dev.npz")["olasilik"], np.load(WS / "runs" / b / "preds_dev.npz")["olasilik"]))
        for a, b in zip(RUNS["H00-k8-P"], RUNS["H00-k8"][:3])]
    O["bit_bit"] = bit

    # ---------- kosum basina olcum ----------
    K = {}
    for var, rl in RUNS.items():
        K[var] = []
        for r in rl:
            rd = WS / "runs" / r
            m = jl(rd / "metrics.json")
            eg = jl(rd / "egriler.json")["bolumler"]["dev"]
            z = np.load(rd / "preds_dev.npz")
            p, h, dos = z["olasilik"], z["hedef"].astype(int), [str(x) for x in z["dosya"]]
            son = p[-1]
            tah = son.argmax(-1)
            dogru = (tah == h).astype(float)
            acc_npz = float(dogru.mean())
            q = logit_softmax(son)
            conf_sm = q.max(-1)
            ece_sm, _ = ece(conf_sm, dogru)
            ece_sg, _ = ece(son.max(-1), dogru)
            nll = float(-np.log(np.clip(q[np.arange(len(h)), h], 1e-12, 1)).mean())
            yanlis = dogru == 0
            z1m = np.isin(h, list(Z1))
            z1_ic_hata = int(((tah != h) & z1m & np.isin(tah, list(Z1))).sum())
            sess = np.array([float(env[d]["sessiz_cerceve_orani"]) for d in dos])
            sure = np.array([float(env[d]["kirpik_sure_s"]) for d in dos])
            acc_c = eg["acc"]
            K[var].append({
                "run": r, "seed": int(r.rsplit("_s", 1)[1]), "val_acc_son_epoch": m["val_acc_son_epoch"],
                "acc_npz_son": acc_npz, "npz_metrics_fark": abs(acc_npz - m["val_acc_son_epoch"]),
                "val_acc_en_iyi": m["val_acc_en_iyi"], "en_iyi_epoch": m["val_acc_en_iyi_epoch"],
                "acc_ep": {e: acc_c[e - 1] for e in (1, 2, 3, 5, 7, 10, 15, 20, 25)},
                "acc25_eksi_acc20_puan": round(100 * (acc_c[24] - acc_c[19]), 3),
                "son_degerin_0.5_puan_icine_ilk_epoch": int(next(i + 1 for i, a in enumerate(acc_c)
                                                                 if a >= acc_c[-1] - 0.005)),
                "train_loss_son": m["egitim_kaybi_son_epoch"], "train_loss_ep": [round(x, 4) for x in eg["train_loss"]],
                "ece_softmax": round(ece_sm, 4), "ece_sigmoid": round(ece_sg, 4), "nll_softmax": round(nll, 4),
                "ort_guven_softmax": round(float(conf_sm.mean()), 4),
                "yanlis_ort_guven_softmax": round(float(conf_sm[yanlis].mean()), 4) if yanlis.any() else None,
                "n_hata": int(yanlis.sum()),
                "z1_acc": round(float(dogru[z1m].mean()), 4), "z1_disi_acc": round(float(dogru[~z1m].mean()), 4),
                "z1_ici_hata": z1_ic_hata,
                "z3_sess075_acc": round(float(dogru[sess > 0.75].mean()), 4), "z3_sess075_n": int((sess > 0.75).sum()),
                "z3_kisa1s_acc": round(float(dogru[sure < 1.0].mean()), 4), "z3_kisa1s_n": int((sure < 1.0).sum()),
                "egitim_sure_sn": m["egitim_sure_sn"], "duvar_sn": m.get("bu_kosum_duvar_sn"),
                "mem_tepe_gib_gpu0": m["mem_tepe_gib_gpu0"], "param_sayisi": m["param_sayisi"],
                "m4_testsiz": m.get("m4_testsiz"),
                "_dogru": dogru, "_tah": tah, "_h": h, "_dos": dos,
            })
    # karisan ciftler (son epoch, varyant toplam)
    ad = {}
    for r in csv.DictReader(open(WS / "data/splits/dev_split.csv", encoding="utf-8")):
        ad[int(r["target"])] = r["category"]
    cift = {}
    for var in ("H00-k8", "H02", "H01", "H03"):
        say = {}
        for k in K[var][:3] if var != "H00-k8" else K[var][:3]:
            for t, y in zip(k["_h"], k["_tah"]):
                if t != y:
                    key = tuple(sorted((int(t), int(y))))
                    say[key] = say.get(key, 0) + 1
        cift[var] = [{"a": ad[a], "b": ad[b], "n": n} for (a, b), n in sorted(say.items(), key=lambda z: -z[1])[:6]]
    O["karisan_ciftler_ilk6_s0s2_toplam"] = cift
    # Z1 hedef cifti: helicopter-airplane, washing_machine-engine, chainsaw-engine (H00 vs H02, s0-s2 toplam)

    # ---------- H00 taban ----------
    def deg(var, idx=None):
        L = K[var] if idx is None else [K[var][i] for i in idx]
        return [k["val_acc_son_epoch"] for k in L]
    H = {}
    for var in ("H00-k4", "H00-k8", "H00-k16", "H00-k8-P"):
        v = deg(var, [0, 1, 2])
        H[var] = {"n": 3, "degerler": v, "ort": round(float(np.mean(v)), 5), "std": round(float(np.std(v, ddof=1)), 5)}
    v5 = deg("H00-k8")
    H["H00-k8_n5"] = {"n": 5, "degerler": v5, "ort": round(float(np.mean(v5)), 5), "std": round(float(np.std(v5, ddof=1)), 5)}
    dP = np.array(deg("H00-k8", [0, 1, 2])) - np.array(deg("H00-k8-P"))
    sd = float(np.sqrt(np.mean(dP ** 2)))
    H["plasebo"] = {"farklar_puan": [round(100 * x, 3) for x in dP], "sigma_d_RMS_puan": round(100 * sd, 4),
                    "sigma_d_sd_puan": round(100 * float(np.std(dP, ddof=1)), 4),
                    "MDE3_puan": round(100 * 3.09 * sd, 3), "MDE5_puan": round(100 * 1.66 * sd, 3),
                    "eslesmis_H00_vs_P": eslesmis(deg("H00-k8", [0, 1, 2]), deg("H00-k8-P"))}
    s5 = float(np.std(v5, ddof=1))
    H["muhafazakar_sigma_d_sqrt2_sigma_seed_puan"] = round(100 * math.sqrt(2) * s5, 3)
    k8 = K["H00-k8"][:3]
    H["T1"] = {"acc25_eksi_acc20_ort_puan": round(float(np.mean([k["acc25_eksi_acc20_puan"] for k in k8])), 3),
               "train_loss_son_ort": round(float(np.mean([k["train_loss_son"] for k in k8])), 4)}
    H["T1"]["tetiklendi"] = bool(H["T1"]["acc25_eksi_acc20_ort_puan"] >= 0.75 or H["T1"]["train_loss_son_ort"] >= 0.15)
    H["T2"] = {"MDE5_puan": H["plasebo"]["MDE5_puan"], "tetiklendi": H["plasebo"]["MDE5_puan"] > 3.0}
    H["T3"] = {"k8_ort_n3": H["H00-k8"]["ort"], "k8_ort_n5": H["H00-k8_n5"]["ort"],
               "tetiklendi": H["H00-k8"]["ort"] >= 0.94 or H["H00-k8_n5"]["ort"] >= 0.94}
    kb = {}
    kb["k<=8_herhangi>=0.956"] = any(x >= 0.956 for x in deg("H00-k4") + deg("H00-k8") + deg("H00-k8-P"))
    kb["k16_ort>0.94"] = H["H00-k16"]["ort"] > 0.94
    kb["k16_herhangi_seed>0.94"] = [x for x in deg("H00-k16") if x > 0.94]
    kb["asagi_k16<0.75|k8<0.60|k4<0.40"] = (min(deg("H00-k16")) < 0.75 or min(deg("H00-k8")) < 0.60
                                           or min(deg("H00-k4")) < 0.40)
    kb["monotonluk_ihlali_>1puan"] = bool(H["H00-k4"]["ort"] - H["H00-k8"]["ort"] > 0.01
                                          or H["H00-k8"]["ort"] - H["H00-k16"]["ort"] > 0.01)
    kb["seed_basina_monoton"] = [bool(a <= b <= c) for a, b, c in zip(deg("H00-k4"), deg("H00-k8", [0, 1, 2]), deg("H00-k16"))]
    H["kirmizi_bayrak"] = kb
    O["H00"] = H

    # ---------- kartlar: eslesmis ----------
    ebe = deg("H00-k8")
    C = {}
    for var in ("H02", "H03", "H01"):
        v = deg(var)
        n = len(v)
        C[var] = {"degerler": v, "ort": round(float(np.mean(v)), 5),
                  "std": round(float(np.std(v, ddof=1)), 5) if n > 1 else None,
                  "ebeveyn_ayni_seed": ebe[:n], "eslesmis": eslesmis(v, ebe[:n]),
                  "maks_seed": max(v)}
    # H01 s2 ile n=3'te Δ̄>0 icin gereken s2 farki
    d01 = np.array(deg("H01")) - np.array(ebe[:2])
    C["H01"]["n3_de_ort>0_icin_gereken_s2_farki_puan"] = round(-100 * d01.sum(), 3)
    d03 = np.array(deg("H03")) - np.array(ebe[:2])
    C["H03"]["n3_de_ort<=0_olmasi_icin_s2_farki_puan_en_cok"] = round(-100 * d03.sum(), 3)
    C["H03"]["n3_de_ort>=0.5_icin_gereken_s2_farki_puan"] = round(100 * (0.015 - d03.sum()), 3)
    O["kartlar"] = C

    # ---------- ikincil ozet (s0-s2 veya mevcut) ----------
    ik = {}
    for var in ("H00-k4", "H00-k8", "H00-k16", "H00-k8-P", "H02", "H03", "H01"):
        L = K[var][:3]
        anah = ["ece_softmax", "ece_sigmoid", "nll_softmax", "ort_guven_softmax", "yanlis_ort_guven_softmax", "n_hata",
                "z1_acc", "z1_disi_acc", "z1_ici_hata", "z3_sess075_acc", "z3_kisa1s_acc", "train_loss_son",
                "acc25_eksi_acc20_puan", "son_degerin_0.5_puan_icine_ilk_epoch", "en_iyi_epoch",
                "egitim_sure_sn", "duvar_sn", "mem_tepe_gib_gpu0"]
        ik[var] = {"n": len(L), **{a: round(float(np.mean([k[a] for k in L if k[a] is not None])), 4) for a in anah}}
        ik[var]["z3_n"] = [L[0]["z3_sess075_n"], L[0]["z3_kisa1s_n"]]
        ik[var]["acc_ep_ort"] = {e: round(float(np.mean([k["acc_ep"][e] for k in L])), 4) for e in L[0]["acc_ep"]}
    # eslesmis ikincil farklar H02 - H00 (s0-s2)
    ik["H02_eksi_H00k8_eslesmis"] = {a: [round(x["%s" % a] - y["%s" % a], 4) for x, y in zip(K["H02"], K["H00-k8"][:3])]
                                    for a in ("ece_softmax", "nll_softmax", "z1_acc", "z1_disi_acc", "z3_sess075_acc",
                                              "z3_kisa1s_acc")}
    for var in ("H01", "H03"):
        ik[f"{var}_eksi_H00k8_eslesmis_s0s1"] = {a: [round(x[a] - y[a], 4) for x, y in zip(K[var], K["H00-k8"][:2])]
                                                for a in ("ece_softmax", "ece_sigmoid", "nll_softmax", "z1_acc",
                                                          "z1_disi_acc", "z3_sess075_acc", "z3_kisa1s_acc",
                                                          "train_loss_son", "egitim_sure_sn")}
    O["ikincil"] = ik
    O["kosum_detay"] = {var: [{k2: v2 for k2, v2 in k.items() if not k2.startswith("_")} for k in L] for var, L in K.items()}

    # ---------- H02 sizinti / protokol denetimi ----------
    dn = {}
    dev = {r["filename"]: r for r in csv.DictReader(open(WS / "data/splits/dev_split.csv", encoding="utf-8"))}
    for var in ("H02", "H00-k8", "H00-k4", "H00-k16", "H00-k8-P", "H01", "H03"):
        for k in K[var][:3]:
            rd = WS / "runs" / k["run"]
            cfg = jl(rd / "config.json")
            ecsv = cfg["komut"][cfg["komut"].index("--egitim-csv") + 1]
            sp = [r["filename"] for r in csv.DictReader(open(WS / ecsv, encoding="utf-8"))]
            tr = [Path(x["wav"]).name for x in jl(rd / "datafiles/esc_train_data_dev.json")["data"]]
            ev = [Path(x["wav"]).name for x in jl(rd / "datafiles/esc_eval_data_dev.json")["data"]]
            trf = sorted({env[x]["fold"] for x in tr})
            evf = sorted({env[x]["fold"] for x in ev})
            sinif_basi = np.bincount([int(env[x]["target"]) for x in tr], minlength=50)
            src_tr = {env[x]["src_file"] for x in tr}
            src_ev = {env[x]["src_file"] for x in ev}
            # etiket: json label /m/07rwjNN -> NN == envanter target
            etk_ok = all(int(x["labels"][-2:]) == int(env[Path(x["wav"]).name]["target"])
                         for x in jl(rd / "datafiles/esc_train_data_dev.json")["data"])
            dn[k["run"]] = {
                "egitim_csv": ecsv, "seed_eslesir": ecsv.endswith(f"_s{k['seed']}_dev.csv"),
                "egitim_n": len(tr), "egitim_csv_ile_ayni_kume": set(tr) == set(sp),
                "egitim_foldlar": trf, "sinif_basi_min_maks": [int(sinif_basi.min()), int(sinif_basi.max())],
                "deg_n": len(ev), "deg_foldlar": evf, "kesisim_klip": len(set(tr) & set(ev)),
                "kesisim_src_file": len(src_tr & src_ev), "fold5_var": "5" in trf or "5" in evf,
                "deg_kumesi_dev_split_ic_val_ile_ayni": set(ev) == {f for f, r in dev.items() if r["rol"] == "ic_val"},
                "coklu_fold_src_egitimde": sorted(set(tr) & coklu), "coklu_fold_src_degde": sorted(set(ev) & coklu),
                "etiket_eslesmesi": etk_ok, "m4_testsiz": k["m4_testsiz"],
                "preds_dosya_ayni_sira_H00": None,
            }
    for a, b in zip(K["H02"], K["H00-k8"][:3]):
        dn[a["run"]]["preds_dosya_ayni_sira_H00"] = a["_dos"] == b["_dos"]
    dn["dev_split_rolleri"] = sorted({r["rol"] for r in dev.values()})
    dn["dev_split_ic_val_foldlari"] = sorted({r["fold"] for r in dev.values() if r["rol"] == "ic_val"})
    O["H02_denetim"] = dn

    # ---------- butce ----------
    B = {}
    for q in ("tur0", "tur1", "tur1-h02"):
        b = jl(WS / f"runs/kuyruklar/{q}.baslat.json")
        d = jl(WS / f"runs/kuyruklar/{q}.KUYRUK.done")
        t0 = datetime.fromisoformat(b["baslangic"])
        t1 = datetime.fromisoformat(d["bitis"])
        B[q] = {"baslangic": b["baslangic"], "bitis": d["bitis"], "sure_sn_done": d["sure_sn"],
                "fark_sn": (t1 - t0).total_seconds(), "sa": round(d["sure_sn"] / 3600, 3)}
    B["kuyruk_toplam_sa"] = round(sum(B[q]["sure_sn_done"] for q in ("tur0", "tur1", "tur1-h02")) / 3600, 3)
    O["butce"] = B

    out = WS / "sonuclar/tahlil-tur1-sayilar.json"
    out.write_text(json.dumps(O, ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)),
                   encoding="utf-8")
    # konsol ozeti
    print(json.dumps({k: O[k] for k in ("bit_bit", "H00", "kartlar", "butce")}, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(O["ikincil"], ensure_ascii=False, indent=1, default=str))
    print(json.dumps(O["karisan_ciftler_ilk6_s0s2_toplam"], ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in O["H02_denetim"].items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

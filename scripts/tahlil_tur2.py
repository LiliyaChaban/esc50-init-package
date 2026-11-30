# -*- coding: utf-8 -*-
"""K4c tur tahlili (deney-tahlilci, mod 2) — tur 2 (H04, H05) + tur 1 kapanislari (H01 n=3, H03 n=5, H02 n=5).

Yeniden uretim (WS kokunden):
    PYTHONIOENCODING=utf-8 python scripts/tahlil_tur2.py
Cikti: sonuclar/tahlil-tur2-sayilar.json (tahlil-tur2.md'deki her sayinin kaynagi)

Yalniz okur: runs/<id>/{metrics.json, egriler.json, preds_dev.npz, datafiles/*.json, config.json, kosum_bilgi.json},
data/splits/*.csv, data/esc50_envanter.csv, data/data_manifest.json, runs/kuyruklar/*, sonuclar/kosul-tur2.log.
Yontem tahlil_tur1.py ile ayni (kalibrasyon: hata_analizi.ece/logit_softmax; eslestirme seed s = (alt kume s, tohum s)).
Varyant adlari asamaya gore bolunmus (X_onucus s0/s1 + X s2..): kart kararlari icin ORIJINAL egitim kosumlari birlestirilir;
onbellek kopyalari (duvar ~2 s) yalniz bit-bit kontrolunde kullanilir.
Oturum: kosum_bilgi.json -> audio_16k.parmakizi (R3: sox dither oturuma ozgu).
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
    "H00-k8": ["20261006-083619_H00-k8_onucus_s0", "20261006-091138_H00-k8_onucus_s1", "20261006-095334_H00-k8_s2",
               "20261006-102245_H00-k8_s3", "20261006-103106_H00-k8_s4"],
    "H02": ["20261006-111700_H02_onucus_s0", "20261006-112156_H02_onucus_s1", "20261006-112701_H02_s2",
            "20261006-132403_H02_s3", "20261006-132846_H02_s4"],
    "H01": ["20261006-105905_H01_onucus_s0", "20261006-110739_H01_onucus_s1", "20261006-134143_H01_s2"],
    "H03": ["20261006-104227_H03_onucus_s0", "20261006-105046_H03_onucus_s1", "20261006-133339_H03_s2",
            "20261006-143135_H03_s3", "20261006-143932_H03_s4"],
    "H04": ["20261006-135031_H04_onucus_s0", "20261006-135536_H04_onucus_s1", "20261006-140052_H04_s2",
            "20261006-140600_H04_s3", "20261006-141105_H04_s4"],
    "H05": ["20261006-141648_H05_onucus_s0", "20261006-142137_H05_onucus_s1", "20261006-142640_H05_s2"],
}
KOPYA = {  # tur 2 onbellek kopyalari -> orijinal
    "20261006-140042_H04_s0": "20261006-135031_H04_onucus_s0",
    "20261006-140047_H04_s1": "20261006-135536_H04_onucus_s1",
    "20261006-142632_H05_s0": "20261006-141648_H05_onucus_s0",
    "20261006-142636_H05_s1": "20261006-142137_H05_onucus_s1",
}
DUMAN = {"H02": "20261006-111614_H02_duman_s0", "H04": "20261006-134954_H04_duman_s0",
         "H05": "20261006-141612_H05_duman_s0", "H00-k8": "20261006-083527_H00-k8_duman_s0"}
Z1 = {40, 47, 35, 44, 41, 36, 16, 11, 45, 49}  # hata_analizi.py KUME (post-hoc; yalniz betimsel)
QUEUES = ("tur2-kapanis", "tur2-h04", "tur2-h05", "tur1-n5-h03")


def jl(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def eslesmis(a, b, ga=False):
    d = np.array(a, float) - np.array(b, float)
    n = len(d)
    r = {"n": n, "farklar_puan": [round(100 * x, 3) for x in d], "ort_puan": round(100 * d.mean(), 4)}
    if n >= 2 and d.std(ddof=1) > 0:
        se = d.std(ddof=1) / math.sqrt(n)
        t = d.mean() / se
        r.update(sd_puan=round(100 * d.std(ddof=1), 4), t=round(t, 3),
                 p=round(float(2 * stats.t.sf(abs(t), n - 1)), 5))
        if ga:
            q = stats.t.ppf(0.975, n - 1)
            r["ga95_puan"] = [round(100 * (d.mean() - q * se), 3), round(100 * (d.mean() + q * se), 3)]
    return r


def kural(es, inc_d, inc_seed_max, maks_seed, asama, ek_inc=False):
    """Kartlarin ortak on-kayitli kurali. es: eslesmis(); asama 1 (n=3) / 2 (n=5)."""
    d = es["ort_puan"]
    p = es.get("p", 1.0)
    if asama == 1:
        if d > inc_d or maks_seed >= inc_seed_max or ek_inc:
            return "INCELE"
        if d <= 0:
            return "OLDUR"
        if d >= 0.5 and p < 0.05:
            return "TUT"
        return "ASAMA 2"
    return "TUT" if (d >= 0.5 and p < 0.05) else "OLDUR"


def main():
    env = {r["filename"]: r for r in csv.DictReader(open(WS / "data/esc50_envanter.csv", encoding="utf-8"))}
    dev = {r["filename"]: r for r in csv.DictReader(open(WS / "data/splits/dev_split.csv", encoding="utf-8"))}
    ad = {int(r["target"]): r["category"] for r in dev.values()}
    O = {"uretim": datetime.now().isoformat(timespec="seconds")}

    # ---------------- kosum basina olcum ----------------
    K = {}
    for var, rl in RUNS.items():
        K[var] = []
        for r in rl:
            rd = WS / "runs" / r
            m = jl(rd / "metrics.json")
            kb = jl(rd / "kosum_bilgi.json")
            eg = jl(rd / "egriler.json")["bolumler"]["dev"]
            z = np.load(rd / "preds_dev.npz")
            p, h, dos = z["olasilik"], z["hedef"].astype(int), [str(x) for x in z["dosya"]]
            son = p[-1]
            tah = son.argmax(-1)
            dogru = (tah == h).astype(float)
            q = logit_softmax(son)
            conf = q.max(-1)
            ece_sm, _ = ece(conf, dogru)
            ece_sg, _ = ece(son.max(-1), dogru)
            nll = float(-np.log(np.clip(q[np.arange(len(h)), h], 1e-12, 1)).mean())
            z1m = np.isin(h, list(Z1))
            acc_c = eg["acc"]
            K[var].append({
                "run": r, "seed": int(r.rsplit("_s", 1)[1]), "val_acc_son_epoch": m["val_acc_son_epoch"],
                "acc_npz_son": float(dogru.mean()), "npz_metrics_fark": abs(float(dogru.mean()) - m["val_acc_son_epoch"]),
                "oturum_audio16": kb["audio_16k"]["parmakizi"][:8],
                "eat_norm": m.get("eat_norm"), "varyant_tarif": kb.get("varyant_tarif"),
                "eat_ckpt_sha256": (m.get("eat_ckpt_sha256") or "")[:8] or None,
                "acc_ep": {e: acc_c[e - 1] for e in (1, 2, 3, 5, 10, 15, 20, 25)},
                "acc25_eksi_acc20_puan": round(100 * (acc_c[24] - acc_c[19]), 3),
                "son_degerin_0.5_puan_icine_ilk_epoch": int(next(i + 1 for i, a in enumerate(acc_c)
                                                                 if a >= acc_c[-1] - 0.005)),
                "val_acc_en_iyi": m["val_acc_en_iyi"], "en_iyi_epoch": m["val_acc_en_iyi_epoch"],
                "train_loss_son": m["egitim_kaybi_son_epoch"],
                "train_loss_ep": [round(x, 4) for x in eg["train_loss"]],
                "train_loss_ep20_25_dusus": round(eg["train_loss"][19] - eg["train_loss"][24], 4),
                "lr_son": eg["lr"][-1] if eg.get("lr") else None,
                "ece_softmax": round(ece_sm, 4), "ece_sigmoid": round(ece_sg, 4), "nll_softmax": round(nll, 4),
                "ort_guven_softmax": round(float(conf.mean()), 4),
                "n_hata": int((dogru == 0).sum()),
                "z1_acc": round(float(dogru[z1m].mean()), 4), "z1_disi_acc": round(float(dogru[~z1m].mean()), 4),
                "z1_ici_hata": int(((tah != h) & z1m & np.isin(tah, list(Z1))).sum()),
                "egitim_sure_sn": m["egitim_sure_sn"], "duvar_sn": m.get("bu_kosum_duvar_sn"),
                "onbellekten": m.get("onbellekten_fold"),
                "mem_tepe_gib_gpu0": m["mem_tepe_gib_gpu0"], "param_sayisi": m["param_sayisi"],
                "m4_testsiz": m.get("m4_testsiz"),
                "_dogru": dogru, "_tah": tah, "_h": h, "_dos": dos, "_p": son,
            })

    def deg(var, idx=None):
        L = K[var] if idx is None else [K[var][i] for i in idx]
        return [k["val_acc_son_epoch"] for k in L]

    # ---------------- butunluk ----------------
    bt = {"npz_metrics_maks_fark": max(k["npz_metrics_fark"] for L in K.values() for k in L),
          "orijinal_onbellekten_olan": [k["run"] for L in K.values() for k in L if k["onbellekten"]],
          "kopya_orijinal_bitbit_ayni": {}, "seedler_arasi_bitbit_ayni": [], "kart_vs_ebeveyn_bitbit_ayni": [],
          "m4_testsiz_hepsi_1": all(k["m4_testsiz"] == 1 for L in K.values() for k in L)}
    for k_, v in KOPYA.items():
        a = np.load(WS / "runs" / k_ / "preds_dev.npz")["olasilik"]
        b = np.load(WS / "runs" / v / "preds_dev.npz")["olasilik"]
        bt["kopya_orijinal_bitbit_ayni"][k_] = bool(np.array_equal(a, b))
    for var, L in K.items():
        for i in range(len(L)):
            for j in range(i + 1, len(L)):
                if np.array_equal(L[i]["_p"], L[j]["_p"]):
                    bt["seedler_arasi_bitbit_ayni"].append([L[i]["run"], L[j]["run"]])
    for var, ebe in (("H04", "H02"), ("H05", "H02"), ("H05", "H04"), ("H01", "H00-k8"), ("H03", "H00-k8"),
                     ("H02", "H00-k8")):
        for a, b in zip(K[var], K[ebe]):
            if np.array_equal(a["_p"], b["_p"]):
                bt["kart_vs_ebeveyn_bitbit_ayni"].append([a["run"], b["run"]])
    # duman: H05 ep2 = H02 ep2 = 0.565 -> olasilik tensoru ayni mi?
    dm = {}
    for v, r in DUMAN.items():
        z = np.load(WS / "runs" / r / "preds_dev.npz")["olasilik"]
        dm[v] = z[-1]
    bt["duman_H05_H02_son_epoch_bitbit_ayni"] = bool(np.array_equal(dm["H05"], dm["H02"]))
    bt["duman_H05_H02_maks_olasilik_farki"] = float(np.abs(dm["H05"] - dm["H02"]).max())
    bt["duman_H05_H02_tahmin_ayni_klip"] = int((dm["H05"].argmax(-1) == dm["H02"].argmax(-1)).sum())
    bt["varyant_tarif_H05"] = [k["varyant_tarif"] for k in K["H05"]]
    bt["varyant_tarif_H02_s3s4"] = [k["varyant_tarif"] for k in K["H02"][3:]]
    bt["eat_ckpt_H04"] = sorted({k["eat_ckpt_sha256"] for k in K["H04"]})
    O["butunluk"] = bt

    # ---------------- veri yolu denetimi (yeni kosumlar) ----------------
    dn = {}
    ic_val = {f for f, r in dev.items() if r["rol"] == "ic_val"}
    for var in K:
        for k in K[var]:
            rd = WS / "runs" / k["run"]
            cfg = jl(rd / "config.json")
            ecsv = cfg["komut"][cfg["komut"].index("--egitim-csv") + 1]
            sp = {r["filename"] for r in csv.DictReader(open(WS / ecsv, encoding="utf-8"))}
            trj = jl(rd / "datafiles/esc_train_data_dev.json")["data"]
            tr = [Path(x["wav"]).name for x in trj]
            ev = [Path(x["wav"]).name for x in jl(rd / "datafiles/esc_eval_data_dev.json")["data"]]
            dn[k["run"]] = {
                "seed_eslesir": ecsv.endswith(f"_s{k['seed']}_dev.csv"), "egitim_n": len(tr),
                "egitim_csv_ile_ayni": set(tr) == sp, "deg_ic_val_ile_ayni": set(ev) == ic_val,
                "egitim_foldlar": sorted({env[x]["fold"] for x in tr}), "deg_foldlar": sorted({env[x]["fold"] for x in ev}),
                "kesisim_klip": len(set(tr) & set(ev)),
                "kesisim_src": len({env[x]["src_file"] for x in tr} & {env[x]["src_file"] for x in ev}),
                "etiket_ok": all(int(x["labels"][-2:]) == int(env[Path(x["wav"]).name]["target"]) for x in trj),
                "dosya_sirasi_H00_ile_ayni": k["_dos"] == K["H00-k8"][0]["_dos"],
            }
    dn["sorunlu"] = [r for r, v in dn.items() if isinstance(v, dict) and not (
        v["seed_eslesir"] and v["egitim_csv_ile_ayni"] and v["deg_ic_val_ile_ayni"] and v["kesisim_klip"] == 0
        and v["kesisim_src"] == 0 and "5" not in v["egitim_foldlar"] + v["deg_foldlar"] and v["etiket_ok"]
        and v["dosya_sirasi_H00_ile_ayni"])]
    O["veri_denetimi"] = dn

    # ---------------- oturum (R3) ----------------
    O["oturum"] = {var: {k["seed"]: k["oturum_audio16"] for k in L} for var, L in K.items()}

    def oturum_ayrimi(var, ebe):
        a, s = [], []
        for x, y in zip(K[var], K[ebe]):
            (a if x["oturum_audio16"] == y["oturum_audio16"] else s).append(
                {"seed": x["seed"], "fark_puan": round(100 * (x["val_acc_son_epoch"] - y["val_acc_son_epoch"]), 3)})
        return {"ayni_oturum": a, "farkli_oturum": s,
                "ayni_ort": round(float(np.mean([z["fark_puan"] for z in a])), 3) if a else None,
                "farkli_ort": round(float(np.mean([z["fark_puan"] for z in s])), 3) if s else None}

    # ---------------- kart kararlari ----------------
    C = {}
    ebe = deg("H00-k8")
    # H01 (n=3, asama 1): inc Δ̄ > +5.0, seed >= 0.956
    es = eslesmis(deg("H01"), ebe[:3])
    C["H01"] = {"degerler": deg("H01"), "ort": float(np.mean(deg("H01"))), "std": float(np.std(deg("H01"), ddof=1)),
                "eslesmis": es, "karar": kural(es, 5.0, 0.956, max(deg("H01")), 1),
                "oturum": oturum_ayrimi("H01", "H00-k8")}
    # H03 (asama 1 n=3 -> asama 2 n=5): inc Δ̄ > +3.0, seed >= 0.956
    es3 = eslesmis(deg("H03", [0, 1, 2]), ebe[:3])
    es5 = eslesmis(deg("H03"), ebe)
    C["H03"] = {"degerler": deg("H03"), "ort_n5": float(np.mean(deg("H03"))), "std_n5": float(np.std(deg("H03"), ddof=1)),
                "eslesmis_n3": es3, "asama1": kural(es3, 3.0, 0.956, max(deg("H03", [0, 1, 2])), 1),
                "eslesmis_n5": es5, "asama2": kural(es5, 3.0, 0.956, max(deg("H03")), 2),
                "maks_seed": max(deg("H03")), "oturum": oturum_ayrimi("H03", "H00-k8")}
    # H02 (n=5 raporu; TUT n=3'te verildi). inc Δ̄ > +7.0, seed >= 0.960
    es2_3 = eslesmis(deg("H02", [0, 1, 2]), ebe[:3])
    es2_5 = eslesmis(deg("H02"), ebe, ga=True)
    C["H02"] = {"degerler": deg("H02"), "ort_n5": float(np.mean(deg("H02"))), "std_n5": float(np.std(deg("H02"), ddof=1)),
                "eslesmis_n3": es2_3, "eslesmis_n5": es2_5,
                "inc_seed>=0.960": [x for x in deg("H02") if x >= 0.960], "maks_seed": max(deg("H02")),
                "s4_esige_klip": round((0.960 - deg("H02")[4]) * 400, 2),
                "kural_n5_ile_tekrar": kural(es2_5, 7.0, 0.960, max(deg("H02")), 1),
                "oturum": oturum_ayrimi("H02", "H00-k8"),
                "H00_k8_n5_en_iyi": max(ebe), "H02_n5_en_kotu": min(deg("H02"))}
    # H05 (n=3, vs H02 s0-s2): inc Δ̄ > +2.5, seed farki > +4.0, seed >= 0.975
    h02 = deg("H02")
    es = eslesmis(deg("H05"), h02[:3])
    C["H05"] = {"degerler": deg("H05"), "ort": float(np.mean(deg("H05"))), "std": float(np.std(deg("H05"), ddof=1)),
                "eslesmis_vs_H02": es,
                "karar": kural(es, 2.5, 0.975, max(deg("H05")), 1, ek_inc=max(es["farklar_puan"]) > 4.0),
                "eslesmis_vs_H00k8_betimsel": eslesmis(deg("H05"), ebe[:3]),
                "oturum": oturum_ayrimi("H05", "H02")}
    # H04 (A) vs H02: asama 1 n=3 kurali; (B) n=5 ayristirma; (C) tarif uyumsuzlugu
    h04 = deg("H04")
    esA = eslesmis(h04[:3], h02[:3])
    esA5 = eslesmis(h04, h02, ga=True)
    D_den = eslesmis(h02, h04, ga=True)              # H02 - H04
    Dp = eslesmis(h04, ebe, ga=True)                 # H04 - H00-k8
    Dtop = eslesmis(h02, ebe, ga=True)               # H02 - H00-k8

    def etiket(den, dp):
        den_pos = den["ga95_puan"][0] > 0
        den_0 = den["ga95_puan"][0] <= 0 <= den["ga95_puan"][1]
        dp_pos = dp["ga95_puan"][0] > 0
        dp_0_or_neg = dp["ga95_puan"][0] <= 0
        if den_pos and dp_0_or_neg:
            return "L1 denetimli adim baskin"
        if den_pos and dp_pos:
            return "L2 ikisi de katkili"
        if den_0 and dp_pos:
            return "L3 SSL-only paket baskin"
        return "L4 n=5'te ayristirilamadi"
    dpv = np.array(h04) - np.array(ebe)
    dtv = np.array(h02) - np.array(ebe)
    pi = float(dpv.mean() / dtv.mean())
    rng = np.random.default_rng(20261006)
    bs = []
    for _ in range(20000):
        i = rng.integers(0, 5, 5)
        if dtv[i].mean() != 0:
            bs.append(dpv[i].mean() / dtv[i].mean())
    L4 = K["H04"]
    C_tl = float(np.mean([k["train_loss_son"] for k in L4]))
    C_acc = float(np.mean([k["acc25_eksi_acc20_puan"] for k in L4]))
    C_ep = float(np.mean([k["son_degerin_0.5_puan_icine_ilk_epoch"] for k in L4]))
    knn = jl(WS / "varyantlar/h04_eat_ssl_init/donuk_knn.json")
    C["H04"] = {
        "degerler": h04, "ort_n5": float(np.mean(h04)), "std_n5": float(np.std(h04, ddof=1)),
        "A_eslesmis_n3_vs_H02": esA,
        "A_karar": kural(esA, 2.0, 0.975, max(h04[:3]), 1, ek_inc=max(esA["farklar_puan"]) > 4.0),
        "A_eslesmis_n5_vs_H02_betimsel": esA5,
        "B_D_den_H02_eksi_H04": D_den, "B_Dprime_H04_eksi_H00k8": Dp, "B_Dtoplam_H02_eksi_H00k8": Dtop,
        "B_etiket": etiket(D_den, Dp),
        "B_pi_nokta": round(pi, 3),
        "B_pi_bootstrap95": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
        "B_ozdeslik_kontrol_puan": round(100 * (dtv.mean() - (dpv.mean() + (np.array(h02) - np.array(h04)).mean())), 6),
        "C_train_loss_ort": round(C_tl, 4), "C_esik_train_loss": 0.348, "C1": C_tl >= 0.348,
        "C_acc25_eksi_acc20_ort_puan": round(C_acc, 3), "C2": C_acc >= 0.75,
        "C_ilk_epoch_ort": C_ep, "C3": C_ep >= 20,
        "C_etiketi": bool(C_tl >= 0.348 or C_acc >= 0.75 or C_ep >= 20),
        "C_seed_basina": [{"seed": k["seed"], "train_loss": round(k["train_loss_son"], 4),
                           "acc25-20": k["acc25_eksi_acc20_puan"], "ilk_ep": k["son_degerin_0.5_puan_icine_ilk_epoch"],
                           "tl20-25_dusus": k["train_loss_ep20_25_dusus"], "en_iyi_ep": k["en_iyi_epoch"]} for k in L4],
        "beklenen_aralik_D": [-12, 1], "beklenen_aralik_Dprime": [-8, 3],
        "inc_esik": {"D_ort>2.0": bool(esA["ort_puan"] > 2.0), "seed_fark>4.0": bool(max(esA["farklar_puan"]) > 4.0),
                     "seed>=0.975": bool(max(h04) >= 0.975)},
        "mekanik_ep2_min": min(k["acc_ep"][2] for k in L4),
        "donuk_knn": {"H02_cls": knn["H02_ssl_denetimli"]["loo_1nn_cls"], "H04_cls": knn["H04_ssl_only"]["loo_1nn_cls"],
                      "H04_ort_havuz": knn["H04_ssl_only"]["loo_1nn_ort_havuz"],
                      "H02_ort_havuz": knn["H02_ssl_denetimli"]["loo_1nn_ort_havuz"],
                      "fark_cls_puan": knn["fark_cls_puan_H04_eksi_H02"],
                      "okuma_on_kosulu_saglandi(SSL>=H02-5)": knn["H04_ssl_only"]["loo_1nn_cls"]
                      >= knn["H02_ssl_denetimli"]["loo_1nn_cls"] - 0.05},
        "oturum_vs_H02": oturum_ayrimi("H04", "H02"), "oturum_vs_H00k8": oturum_ayrimi("H04", "H00-k8"),
    }
    O["kartlar"] = C
    try:
        O["kosul_log"] = [json.loads(x) for x in (WS / "sonuclar/kosul-tur2.log").read_text(encoding="utf-8").splitlines()
                          if x.strip()]
    except FileNotFoundError:
        O["kosul_log"] = None

    # ---------------- ikincil ----------------
    anah = ["ece_softmax", "ece_sigmoid", "nll_softmax", "ort_guven_softmax", "n_hata", "z1_acc", "z1_disi_acc",
            "z1_ici_hata", "train_loss_son", "acc25_eksi_acc20_puan", "son_degerin_0.5_puan_icine_ilk_epoch",
            "egitim_sure_sn", "duvar_sn", "mem_tepe_gib_gpu0"]
    ik = {}
    for var, L in K.items():
        ik[var] = {"n": len(L), **{a: round(float(np.mean([k[a] for k in L])), 4) for a in anah}}
        ik[var]["acc_ep_ort"] = {e: round(float(np.mean([k["acc_ep"][e] for k in L])), 4) for e in L[0]["acc_ep"]}
        ik[var]["param_sayisi"] = L[0]["param_sayisi"]
    for var, eb, n in (("H01", "H00-k8", 3), ("H03", "H00-k8", 5), ("H02", "H00-k8", 5), ("H05", "H02", 3),
                       ("H04", "H02", 5), ("H04", "H00-k8", 5)):
        ik[f"{var}_eksi_{eb}_eslesmis"] = {a: [round(x[a] - y[a], 4) for x, y in zip(K[var][:n], K[eb][:n])]
                                          for a in ("ece_softmax", "nll_softmax", "z1_acc", "z1_disi_acc",
                                                    "train_loss_son", "egitim_sure_sn")}
        ik[f"{var}_eksi_{eb}_eslesmis"]["ort"] = {a: round(float(np.mean(v)), 4)
                                                 for a, v in ik[f"{var}_eksi_{eb}_eslesmis"].items()}
    # karisan ciftler (varyant toplam)
    cift = {}
    for var in K:
        say = {}
        for k in K[var]:
            for t, y in zip(k["_h"], k["_tah"]):
                if t != y:
                    key = tuple(sorted((int(t), int(y))))
                    say[key] = say.get(key, 0) + 1
        cift[var] = {"n_seed": len(K[var]),
                     "ilk6": [{"a": ad[a], "b": ad[b], "n": n} for (a, b), n in sorted(say.items(), key=lambda z: -z[1])[:6]],
                     "helicopter_airplane": say.get((40, 47), 0)}
    ik["karisan_ciftler"] = cift
    O["ikincil"] = ik
    O["kosum_detay"] = {var: [{k2: v2 for k2, v2 in k.items() if not k2.startswith("_")} for k in L] for var, L in K.items()}

    # ---------------- butce ----------------
    B = {}
    for q in QUEUES:
        b = jl(WS / f"runs/kuyruklar/{q}.baslat.json")
        d = jl(WS / f"runs/kuyruklar/{q}.KUYRUK.done")
        B[q] = {"baslangic": b["baslangic"], "bitis": d["bitis"], "sure_sn": d["sure_sn"], "sa": round(d["sure_sn"] / 3600, 3),
                "kosulan": d["koşulan"], "basarili": d["basarili"]}
    B["kuyruk_toplam_sn"] = round(sum(B[q]["sure_sn"] for q in QUEUES), 1)
    B["kuyruk_toplam_sa"] = round(B["kuyruk_toplam_sn"] / 3600, 3)
    ilk = datetime.fromisoformat("2026-10-06T13:20:30")   # zip'te ilk WS dosyasi (kuyruk/*) mtime
    ort = datetime.fromisoformat(jl(WS / "env/kaggle/ortam-kaggle.json")["zaman"])
    son = datetime.fromisoformat("2026-10-06T14:47:28")   # sonuclar/kosul-tur2.log son satiri (zip'teki son dosya)
    B["gorunur_pencere_sa"] = round((son - ilk).total_seconds() / 3600, 3)
    B["gorunur_kurulum_dk"] = round((datetime.fromisoformat(B["tur2-kapanis"]["baslangic"]) - ilk).total_seconds() / 60, 2)
    B["ortam_olcum_zamani"] = ort.isoformat()
    # arama turu birim sureleri (olculmus, egitim_sure_sn ort)
    B["birim_sure_sn"] = {v: ik[v]["egitim_sure_sn"] for v in ("H00-k8", "H02", "H04", "H05", "H03", "H01")}
    O["butce"] = B

    out = WS / "sonuclar/tahlil-tur2-sayilar.json"
    out.write_text(json.dumps(O, ensure_ascii=False, indent=1,
                              default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)), encoding="utf-8")
    print(json.dumps({k: O[k] for k in ("butunluk", "kartlar", "butce")}, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: v for k, v in O["ikincil"].items()}, ensure_ascii=False, indent=1, default=str))
    print("veri_denetimi sorunlu:", O["veri_denetimi"]["sorunlu"])


if __name__ == "__main__":
    main()

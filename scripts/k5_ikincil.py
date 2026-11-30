#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_ikincil.py — K5 (deney-tahlilci, mod 3 karar) yardimci betigi. KARAR DISI, BETIMSEL.

Ne yapar (yalniz on-kayitli kalemler; hipotezler/K5-final.md):
  (1) BAYRAK/SIZINTI DENETIMI (§6 R-a..R-g + veri yolu): 18 tam K5 kosumunun her fold'u icin
      egitim datafile == data/splits/lowres_k{K}_s{S}_fold{F}.csv, csv sha256 == kosum_bilgi'deki,
      degerlendirme == resmi fold F (400), egitim ∩ test (klip ve src_file) sayaci, sinif basina tam K,
      npz 'dosya/hedef' == envanter, npz'den acc5 yeniden hesabi == metrics, ckpt sha256 pinleri,
      on-kayit hash'leri, test_kilidi/m4 alanlari, tek ses16 parmak izi, bit-bit ayni tahmin (R-c).
  (2) §11 IKINCIL METRIKLER: egitim_sure_sn, mem_tepe_gib_gpu0, param_sayisi, egitim_kaybi_son_epoch,
      sinif basina dogruluk (alt_grup; + ESC-50 ust kategori toplami = target//10), softmax-NLL/ECE
      (hata_analizi.py ile ayni tanim: 15 kutu; max-sigmoid ve logit->softmax gorunumleri), Z1 kumesi
      (hata-analizi §1.2/§7; 10 sinif; kume ici hata), test_acc_ast_protokol, dev -> test dususu.
      p DEGERI URETILMEZ (betimsel); seed basina eslestirilmis farklar ve ortalamalari verilir.
  (3) FIGUR/TABLO VERILERI: sonuclar/ablasyon.csv, sonuclar/k5-egri.csv, sonuclar/tur-butce.csv
      (yalniz mevcut JSON/damga kaynaklarindan derlenir; yeni istatistik yok — t-GA kol ortalamasi icin
      betimsel).
Cikti: sonuclar/k5-ikincil.json (+ yukaridaki CSV'ler). Metin: sonuclar/k5-ikincil.md (deney-tahlilci yazar).
  PYTHONIOENCODING=utf-8 python scripts/k5_ikincil.py
"""
import csv
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
KLAR = (4, 8, 16)
KOLLAR = ("AST-P", "H02")
KATEGORI = ["Animals", "Natural soundscapes & water", "Human non-speech", "Interior/domestic", "Exterior/urban"]
# Z1 (hata-analizi.md §1.2 / §7; K3.5'te post-hoc tanimlandi, K5-final §11'de ikincil olarak on-kayitli)
Z1 = {40: "helicopter", 47: "airplane", 35: "washing_machine", 44: "engine", 41: "chainsaw", 36: "vacuum_cleaner",
      16: "wind", 11: "sea_waves", 45: "train", 49: "hand_saw"}
EAT_PIN = "5fa59385650eeb7b6c74414461306e055d943523cd7206c181e2d329969fff1b"


def sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ece(conf, dogru, nbin=15):  # hata_analizi.py ile birebir
    kenar = np.linspace(0, 1, nbin + 1)
    e = 0.0
    for i in range(nbin):
        m = (conf > kenar[i]) & (conf <= kenar[i + 1]) if i else (conf >= 0) & (conf <= kenar[1])
        if m.sum() == 0:
            continue
        e += m.mean() * abs(dogru[m].mean() - conf[m].mean())
    return float(e)


def logit_softmax(p):  # hata_analizi.py ile birebir
    p = np.clip(p.astype(np.float64), 1e-4, 1 - 2 ** -11)
    z = np.log(p / (1 - p))
    z = z - z.max(-1, keepdims=True)
    q = np.exp(z)
    return q / q.sum(-1, keepdims=True)


def ort_sd(x):
    x = np.asarray(x, float)
    return float(x.mean()), (float(x.std(ddof=1)) if len(x) > 1 else 0.0)


def t_ga(x):
    x = np.asarray(x, float)
    m, sd = ort_sd(x)
    h = stats.t.ppf(0.975, len(x) - 1) * sd / math.sqrt(len(x))
    return m - h, m + h


def main():
    A = json.loads((WS / "sonuclar/k5-analiz.json").read_text(encoding="utf-8"))
    env = {}
    with open(WS / "data/esc50_envanter.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            env[r["filename"]] = r
    fold_kume = {F: {fn for fn, r in env.items() if int(r["fold"]) == F} for F in range(1, 6)}
    onkayit = {}
    for satir in (WS / "hipotezler/ONKAYIT-K5.sha256").read_text(encoding="utf-8").splitlines():
        if satir.strip() and not satir.startswith("#"):
            h, ad = satir.split()
            onkayit[ad.lstrip("*")] = h
    onkayit_yerel = {ad: sha(WS / ad) for ad in onkayit}

    R = {"uretim": datetime.now().isoformat(timespec="seconds"), "denetim": {}, "ikincil": {}}
    sorunlar = []
    olas = {}  # (kol,k,s) -> {F: son-epoch olasilik (400,50)}
    hedefler = {}
    parmak = set()
    for k in KLAR:
        for kol in KOLLAR:
            for s, rid in A["k"][str(k)][kol]["kosumlar"].items():
                s = int(s)
                d = WS / "runs" / rid
                m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
                kb = json.loads((d / "kosum_bilgi.json").read_text(encoding="utf-8"))
                cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
                den = {"run": rid, "kuyruk": cfg.get("kuyruk"), "folds": {}}
                parmak.add(m.get("ses16_parmakizi"))
                den["test_kilidi"] = m.get("test_kilidi")
                den["m4_testsiz"] = m.get("m4_testsiz")
                den["lowres_k"] = m.get("lowres_k")
                den["egitim_klip_sayisi"] = m.get("egitim_klip_sayisi")
                den["tarif_sapmasi"] = m.get("tarif_sapmasi")
                den["epoch_sayisi"] = m.get("epoch_sayisi")
                den["onkayit_k5_esit"] = all(kb["k5"]["onkayit_k5_tutan"].get(a) == h for a, h in onkayit_yerel.items())
                den["ast_ckpt_sha256"] = kb["ckpt"]["dosya_sha256"]
                if kol == "H02":
                    den["eat_ckpt_sha256_pin"] = kb.get("varyant_girdi", {}).get("eat_ckpt_sha256") == EAT_PIN
                    den["eat_hf_repo"] = "worstchan/EAT-base_epoch30_finetune_AS2M@60d61e8b (AS-2M SSL + AS-2M denetimli; ESC-50 ince ayari YOK)"
                else:
                    den["varyant"] = m.get("varyant")
                acc_np = []
                for F in range(1, 6):
                    tr = json.loads((d / f"datafiles/esc_train_data_fold{F}.json").read_text(encoding="utf-8"))["data"]
                    ev = json.loads((d / f"datafiles/esc_eval_data_fold{F}.json").read_text(encoding="utf-8"))["data"]
                    trf = [Path(x["wav"]).name for x in tr]
                    evf = [Path(x["wav"]).name for x in ev]
                    csvp = WS / f"data/splits/lowres_k{k}_s{s}_fold{F}.csv"
                    with open(csvp, encoding="utf-8") as f:
                        csvf = [r["filename"] for r in csv.DictReader(f)]
                    src_tr = {env[x]["src_file"] for x in trf}
                    src_ev = {env[x]["src_file"] for x in evf}
                    sinif_say = np.bincount([int(env[x]["target"]) for x in trf], minlength=50)
                    z = np.load(d / f"preds_fold{F}.npz")
                    p = z["olasilik"][-1]
                    hed = z["hedef"].astype(int)
                    dos = [str(x) for x in z["dosya"]]
                    acc = float((p.argmax(1) == hed).mean())
                    acc_np.append(acc)
                    olas.setdefault((kol, k, s), {})[F] = p
                    hedefler[F] = (dos, hed)
                    fd = {
                        "egitim_n": len(trf), "egitim_eq_csv": sorted(trf) == sorted(csvf),
                        "csv_sha256_eq_kosum": sha(csvp) == kb["k5"]["lowres_csv_sha256"][f"fold{F}"],
                        "egitim_foldlari": sorted({int(env[x]["fold"]) for x in trf}),
                        "deg_eq_resmi_fold": set(evf) == fold_kume[F] and len(evf) == 400,
                        "kesisim_klip": len(set(trf) & set(evf)),
                        "kesisim_src_file": len(src_tr & src_ev),
                        "sinif_basina_k": bool((sinif_say == k).all()),
                        "npz_dosya_eq_deg": dos == evf,
                        "npz_hedef_eq_envanter": all(int(env[x]["target"]) == h for x, h in zip(dos, hed)),
                        "acc_npz": acc, "acc_metrics": m.get(f"test_acc_son_epoch_fold{F}"),
                    }
                    if fd["kesisim_src_file"]:
                        fd["kesisim_src_kliplari"] = sorted(x for x in trf if env[x]["src_file"] in src_ev)
                    den["folds"][F] = fd
                    ok = (fd["egitim_eq_csv"] and fd["csv_sha256_eq_kosum"] and F not in fd["egitim_foldlari"]
                          and fd["deg_eq_resmi_fold"] and fd["kesisim_klip"] == 0 and fd["sinif_basina_k"]
                          and fd["npz_dosya_eq_deg"] and fd["npz_hedef_eq_envanter"]
                          and abs(acc - fd["acc_metrics"]) < 1e-9 and fd["egitim_n"] == 50 * k)
                    if not ok:
                        sorunlar.append(f"{rid} fold{F}")
                den["acc5_npz"] = float(np.mean(acc_np))
                den["acc5_metrics"] = m.get("test_acc_son_epoch")
                if abs(den["acc5_npz"] - den["acc5_metrics"]) > 1e-9 or den["test_kilidi"] != 1 or not den["onkayit_k5_esit"]:
                    sorunlar.append(rid)
                if kol == "H02" and not den["eat_ckpt_sha256_pin"]:
                    sorunlar.append(rid + " eat pin")
                R["denetim"][f"{kol}-k{k}-s{s}"] = den
    # R-c bit-bit
    bitbit = []
    for k in KLAR:
        for kol in KOLLAR:
            for s1 in range(3):
                for s2 in range(s1 + 1, 3):
                    for F in range(1, 6):
                        if np.array_equal(olas[(kol, k, s1)][F], olas[(kol, k, s2)][F]):
                            bitbit.append(f"{kol} k{k} s{s1}=s{s2} fold{F}")
        for s in range(3):
            for F in range(1, 6):
                if np.array_equal(olas[("AST-P", k, s)][F], olas[("H02", k, s)][F]):
                    bitbit.append(f"AST-P=H02 k{k} s{s} fold{F}")
    src_ozet = {}
    for key, den in R["denetim"].items():
        n = sum(fd["kesisim_src_file"] for fd in den["folds"].values())
        src_ozet[key] = n
    # Duyarlilik (hata-analizi.md §3.2'de K5 icin ONCEDEN planlandi; K5-final §11 listesinde YOK -> ayri isaretli):
    # src_file'i egitim alt kumesinde de bulunan test klipleri (ESC-50'nin coklu-fold kaynaklari) haric acc5 ve D_k.
    duy = {}
    for k in KLAR:
        dlist = []
        for s in range(3):
            r_ = {}
            for kol in KOLLAR:
                den = R["denetim"][f"{kol}-k{k}-s{s}"]
                tot = cor = aff = affc = 0
                for F in range(1, 6):
                    d = WS / "runs" / den["run"]
                    tr = json.loads((d / f"datafiles/esc_train_data_fold{F}.json").read_text(encoding="utf-8"))["data"]
                    st = {env[Path(x["wav"]).name]["src_file"] for x in tr}
                    dos, hed = hedefler[F]
                    ok = olas[(kol, k, s)][F].argmax(1) == hed
                    msk = np.array([env[x]["src_file"] in st for x in dos])
                    tot += int((~msk).sum()); cor += int(ok[~msk].sum()); aff += int(msk.sum()); affc += int(ok[msk].sum())
                r_[kol] = {"acc5_haric": cor / tot, "etkilenen_test_klip": aff, "etkilenen_dogru": affc}
            dlist.append(r_["H02"]["acc5_haric"] - r_["AST-P"]["acc5_haric"])
            duy[f"k{k}-s{s}"] = r_
        duy[f"D{k}_haric_puan"] = float(np.mean(dlist) * 100)
    R["duyarlilik_coklu_fold_src_ONKAYIT_DISI_K35_PLANLI"] = duy
    R["denetim_ozet"] = {
        "kosum": len(R["denetim"]), "sorunlu": sorunlar, "bitbit_ayni": bitbit,
        "ses16_parmakizleri": sorted(parmak), "kesisim_klip_toplam": sum(
            fd["kesisim_klip"] for den in R["denetim"].values() for fd in den["folds"].values()),
        "kesisim_src_file_kosum_basina_toplam": src_ozet,
        "onkayit_k5_yerel_hash_eq_dosya": {a: onkayit_yerel[a] == h for a, h in onkayit.items()},
    }

    # ---------- §11 ikincil ----------
    tum_dosya = []
    tum_hedef = []
    for F in range(1, 6):
        tum_dosya += hedefler[F][0]
        tum_hedef += list(hedefler[F][1])
    tum_hedef = np.array(tum_hedef)
    z1_maske = np.isin(tum_hedef, list(Z1))
    IK = {}
    for k in KLAR:
        for kol in KOLLAR:
            for s in range(3):
                p = np.concatenate([olas[(kol, k, s)][F] for F in range(1, 6)])
                tah = p.argmax(1)
                dogru = (tah == tum_hedef).astype(float)
                q = logit_softmax(p)
                rid = A["k"][str(k)][kol]["kosumlar"][str(s)]
                m = json.loads((WS / "runs" / rid / "metrics.json").read_text(encoding="utf-8"))
                kat = {KATEGORI[c]: float(dogru[tum_hedef // 10 == c].mean()) for c in range(5)}
                sinif = {int(c): float(dogru[tum_hedef == c].mean()) for c in range(50)}
                z1_ici = int(((tah != tum_hedef) & z1_maske & np.isin(tah, list(Z1))).sum())
                IK[(kol, k, s)] = {
                    "acc5": float(dogru.mean()),
                    "ece_softmax": ece(q.max(1), dogru), "ece_sigmoid": ece(p.max(1), dogru),
                    "nll_softmax": float(-np.log(np.clip(q[np.arange(len(q)), tum_hedef], 1e-12, 1)).mean()),
                    "ort_guven_softmax": float(q.max(1).mean()),
                    "kirpik_tavan_payi": float((p >= 1 - 2 ** -11).mean()),
                    "z1_acc": float(dogru[z1_maske].mean()), "z1_disi_acc": float(dogru[~z1_maske].mean()),
                    "z1_ici_hata": z1_ici, "n_hata": int((1 - dogru).sum()),
                    "kategori": kat, "sinif": sinif,
                    "egitim_sure_sn": m.get("egitim_sure_sn"), "bu_kosum_duvar_sn": m.get("bu_kosum_duvar_sn"),
                    "onbellekten_fold": m.get("onbellekten_fold"),
                    "mem_tepe_gib_gpu0": m.get("mem_tepe_gib_gpu0"), "param_sayisi": m.get("param_sayisi"),
                    "param_egitilebilir": m.get("param_egitilebilir"),
                    "egitim_kaybi_son_epoch": m.get("egitim_kaybi_son_epoch"),
                    "test_acc_ast_protokol": m.get("test_acc_ast_protokol"),
                    "test_acc_ast_protokol_epoch": m.get("test_acc_ast_protokol_epoch"),
                }
                # alt_grup (metrics) ile tutarlilik
                ag = m.get("alt_grup", {})
                farklar = [abs(v - sinif[int(a.split("_")[1])]) for a, v in ag.items() if a.startswith("sinif_")]
                IK[(kol, k, s)]["alt_grup_maks_fark"] = float(max(farklar)) if farklar else None
    skalar = ["acc5", "ece_softmax", "ece_sigmoid", "nll_softmax", "ort_guven_softmax", "kirpik_tavan_payi", "z1_acc",
              "z1_disi_acc", "z1_ici_hata", "n_hata", "egitim_sure_sn", "bu_kosum_duvar_sn", "mem_tepe_gib_gpu0",
              "param_sayisi", "param_egitilebilir", "egitim_kaybi_son_epoch", "test_acc_ast_protokol",
              "test_acc_ast_protokol_epoch", "alt_grup_maks_fark"]
    for k in KLAR:
        blok = {}
        for kol in KOLLAR:
            b = {}
            for a in skalar:
                v = [IK[(kol, k, s)][a] for s in range(3)]
                b[a] = {"seed": v, "ort": ort_sd(v)[0], "sd": ort_sd(v)[1]}
            b["kategori"] = {c: ort_sd([IK[(kol, k, s)]["kategori"][c] for s in range(3)]) for c in KATEGORI}
            b["sinif_ort"] = {c: ort_sd([IK[(kol, k, s)]["sinif"][c] for s in range(3)])[0] for c in range(50)}
            blok[kol] = b
        fark = {}
        for a in ["acc5", "ece_softmax", "ece_sigmoid", "nll_softmax", "z1_acc", "z1_disi_acc", "egitim_sure_sn",
                  "mem_tepe_gib_gpu0", "egitim_kaybi_son_epoch", "test_acc_ast_protokol"]:
            d = [IK[("H02", k, s)][a] - IK[("AST-P", k, s)][a] for s in range(3)]
            fark[a] = {"seed": d, "ort": float(np.mean(d))}
        fark["egitim_sure_oran"] = float(np.mean([IK[("H02", k, s)]["egitim_sure_sn"] / IK[("AST-P", k, s)]["egitim_sure_sn"] for s in range(3)]))
        fark["mem_oran"] = float(np.mean([IK[("H02", k, s)]["mem_tepe_gib_gpu0"] / IK[("AST-P", k, s)]["mem_tepe_gib_gpu0"] for s in range(3)]))
        fark["kategori"] = {c: float(np.mean([IK[("H02", k, s)]["kategori"][c] - IK[("AST-P", k, s)]["kategori"][c] for s in range(3)])) for c in KATEGORI}
        sd = {c: blok["H02"]["sinif_ort"][c] - blok["AST-P"]["sinif_ort"][c] for c in range(50)}
        fark["sinif_iyilesen"] = sum(v > 1e-9 for v in sd.values())
        fark["sinif_kotulesen"] = sum(v < -1e-9 for v in sd.values())
        fark["sinif_degismeyen"] = 50 - fark["sinif_iyilesen"] - fark["sinif_kotulesen"]
        fark["sinif_en_cok_kotulesen"] = sorted(((round(v * 100, 2), c) for c, v in sd.items()), key=lambda x: x[0])[:5]
        fark["sinif_en_cok_iyilesen"] = sorted(((round(v * 100, 2), c) for c, v in sd.items()), key=lambda x: -x[0])[:5]
        en_kotu = {kol: sorted(((round(v, 4), c) for c, v in blok[kol]["sinif_ort"].items()))[:5] for kol in KOLLAR}
        blok["fark_H02_eksi_ASTP"] = fark
        blok["en_kotu_5_sinif"] = en_kotu
        R["ikincil"][str(k)] = blok
    # sinif adlari
    ad = {}
    for r in env.values():
        ad[int(r["target"])] = r["category"]
    R["sinif_adlari"] = {c: ad[c] for c in range(50)}

    # dev -> test dususu (§4.6, §11): dev degerleri tahlil-tur1/2 sayilar json'undan
    t1 = json.loads((WS / "sonuclar/tahlil-tur1-sayilar.json").read_text(encoding="utf-8"))
    t2 = json.loads((WS / "sonuclar/tahlil-tur2-sayilar.json").read_text(encoding="utf-8"))
    dev = {("AST-P", 4): t1["H00"]["H00-k4"], ("AST-P", 8): t1["H00"]["H00-k8"], ("AST-P", 16): t1["H00"]["H00-k16"]}
    h02 = t2["kartlar"]["H02"]
    dev[("H02", 8)] = {"n": 3, "degerler": h02["degerler"][:3], "ort": float(np.mean(h02["degerler"][:3]))}
    dd = {}
    for (kol, k), v in dev.items():
        sd3 = v["degerler"][:3]
        test3 = [A["k"][str(k)][kol]["seedler"][str(s)] for s in range(3)]
        dd[f"{kol}-k{k}"] = {"dev_s0s2": sd3, "dev_ort": float(np.mean(sd3)), "test_ort": float(np.mean(test3)),
                             "dev_eksi_test_puan": float((np.mean(sd3) - np.mean(test3)) * 100)}
    dd["Delta_k8"] = {"dev_n5_puan": h02["eslesmis_n5"]["ort_puan"], "dev_n3_puan": h02["eslesmis_n3"]["ort_puan"],
                      "test_D8_puan": A["k"]["8"]["birincil"]["D_puan"],
                      "dev_n5_eksi_test_puan": h02["eslesmis_n5"]["ort_puan"] - A["k"]["8"]["birincil"]["D_puan"]}
    dd["K3_fold4_eksi_5fold_puan"] = 0.8
    R["dev_test"] = dd

    # ---------- CSV: k5-egri ----------
    with open(WS / "sonuclar/k5-egri.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["k", "kol", "init", "s0", "s1", "s2", "ort", "sd", "ga95_alt", "ga95_ust", "D_puan_H02_eksi_ASTP",
                    "D_ga95_alt", "D_ga95_ust", "p_holm", "karar", "test_acc_ast_protokol_ort", "kaynak"])
        for k in KLAR:
            b = A["k"][str(k)]["birincil"]
            for kol in KOLLAR:
                v = [A["k"][str(k)][kol]["seedler"][str(s)] for s in range(3)]
                lo, hi = t_ga(v)
                w.writerow([k, kol, "AST-P (ImageNet+AS denetimli)" if kol == "AST-P" else "EAT-base AS-2M (SSL+AS-2M denetimli)",
                            *[round(x, 4) for x in v], round(np.mean(v), 4), round(np.std(v, ddof=1), 4),
                            round(lo, 4), round(hi, 4),
                            round(b["D_puan"], 2), round(b["ga95_puan"][0], 2), round(b["ga95_puan"][1], 2),
                            round(b["p_holm"], 4), A["kararlar"][str(k)],
                            round(A["k"][str(k)][kol]["ast_protokol_ort"], 4), "k5-analiz.json (test, cv5, son epoch)"])
        w.writerow([32, "AST-P", "AST-P (ImageNet+AS denetimli)", 0.9535, 0.9470, 0.9505, 0.9503, "", "", "", "", "", "",
                    "", "referans", 0.952, "K3 replikasyon tam veri (k=32/sinif, 1600 klip), ayri oturum; acc_son_epoch; H02 tam veri KOSULMADI"])

    # ---------- CSV: ablasyon ----------
    kart = t2["kartlar"]
    H00n5 = t1["H00"]["H00-k8_n5"]
    sat = [
        ["dev", "H00-k8", "AST-P tarifi (taban)", "—", 5, H00n5["ort"], H00n5["std"], "", "", "", "", "TABAN", "tahlil-tur1 §1.1"],
        ["dev", "H02", "init: AST-P -> EAT-base AS-2M (+ as2m on-ucu)", "H00-k8", 5, kart["H02"]["ort_n5"], kart["H02"]["std_n5"],
         kart["H02"]["eslesmis_n5"]["ort_puan"], kart["H02"]["eslesmis_n5"]["p"], *kart["H02"]["eslesmis_n5"]["ga95_puan"], "TUT", "tahlil-tur2 §1.3"],
        ["dev", "H04", "init: EAT SSL-only (AS-2M denetimli adim geri alindi)", "H02", 5, kart["H04"]["ort_n5"], kart["H04"]["std_n5"],
         kart["H04"]["A_eslesmis_n5_vs_H02_betimsel"]["ort_puan"], kart["H04"]["A_eslesmis_n5_vs_H02_betimsel"]["p"],
         *kart["H04"]["A_eslesmis_n5_vs_H02_betimsel"]["ga95_puan"], "OLDUR + L1 + (C) tarif uyumsuzlugu",
         "tahlil-tur2 §3 (karar n=3: -26.67, p=0.0002); D' vs H00-k8 -25.00 GA[-28.98,-21.02]"],
        ["dev", "H05", "on-uc: as2m -> ESC-50 normalizasyonu (-6.627/5.359)", "H02", 3, kart["H05"]["ort"], kart["H05"]["std"],
         kart["H05"]["eslesmis_vs_H02"]["ort_puan"], kart["H05"]["eslesmis_vs_H02"]["p"], "", "", "OLDUR", "tahlil-tur2 §2"],
        ["dev", "H01", "MixUp 0.5 + soft-CE", "H00-k8", 3, kart["H01"]["ort"], kart["H01"]["std"],
         kart["H01"]["eslesmis"]["ort_puan"], kart["H01"]["eslesmis"]["p"], "", "", "OLDUR", "tahlil-tur2 §1.1"],
        ["dev", "H03", "SpecAugment freqm 24 -> 48", "H00-k8", 5, kart["H03"]["ort_n5"], kart["H03"]["std_n5"],
         kart["H03"]["eslesmis_n5"]["ort_puan"], kart["H03"]["eslesmis_n5"]["p"], "", "", "OLDUR (asama 2)", "tahlil-tur2 §1.2"],
    ]
    for k in KLAR:
        b = A["k"][str(k)]["birincil"]
        for kol in KOLLAR:
            a = A["k"][str(k)][kol]
            if kol == "AST-P":
                sat.append(["test", f"AST-P-k{k}", "AST-P tarifi (ablasyon = H02'nin tek degisikligi geri alinmis)", "—", a["n"], a["ort"], a["sd"],
                            "", "", "", "", "BASELINE", "k5-analiz.json"])
            else:
                sat.append(["test", f"H02-k{k}", "init: AST-P -> EAT-base AS-2M (+ as2m on-ucu)", f"AST-P-k{k}", a["n"], a["ort"], a["sd"],
                            b["D_puan"], b["p"], b["ga95_puan"][0], b["ga95_puan"][1],
                            f"{A['kararlar'][str(k)]} (p_Holm={b['p_holm']:.4f})", "k5-analiz.json"])
    with open(WS / "sonuclar/ablasyon.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bolum", "satir", "degisiklik", "ebeveyn", "n", "ort", "std", "delta_puan_vs_ebeveyn", "p_eslestirilmis",
                    "ga95_alt_puan", "ga95_ust_puan", "karar", "kaynak"])
        for r in sat:
            w.writerow([round(x, 5) if isinstance(x, float) else x for x in r])

    # ---------- CSV: tur-butce ----------
    def kuyruk_sure(ad):
        b = json.loads((WS / f"runs/kuyruklar/{ad}.baslat.json").read_text(encoding="utf-8"))
        d = json.loads((WS / f"runs/kuyruklar/{ad}.KUYRUK.done").read_text(encoding="utf-8"))
        t0 = datetime.fromisoformat(b["baslangic"])
        t1_ = datetime.fromisoformat(d["bitis"])
        return b["baslangic"], d["bitis"], (t1_ - t0).total_seconds() / 3600, d.get("sure_sn", 0) / 3600, d.get("basarili"), d.get("toplam")
    K = {ad: kuyruk_sure(ad) for ad in ["k3-baseline", "k3-baseline-v2", "tur0", "tur1", "tur1-h02", "tur2-kapanis",
                                         "tur2-h04", "tur2-h05", "tur1-n5-h03", "k5-A", "k5-B"]}
    R["kuyruk_sure_sa"] = {a: {"baslangic": v[0], "bitis": v[1], "duvar_sa": round(v[2], 3), "done_sure_sa": round(v[3], 3),
                               "basarili": v[4], "toplam": v[5]} for a, v in K.items()}
    oturum = [
        # tur, oturum, kuyruklar, kartlar, delta, karar, kurulum_sa (gunluk/plan), butceye_dahil
        ["K3", "k3 (oturum 1 + v2)", "k3-baseline, k3-baseline-v2", "baseline replikasyon (AST-P tam veri, 3x5-fold)",
         "acc_ast_protokol 0.952 (lit 0.956)", "YESIL", None, "hayir (butce disi)"],
        ["K4-0 + K4-1", "k4-tur01", "tur0, tur1, tur1-h02", "H00 taban (k4/8/16, P, E); H01; H02; H03",
         "H02 +3.92 (n=3); H01 -1.25 (n=2); H03 +0.125 (n=2)", "H02 TUT; H01/H03 YETERSIZ", 3.4, "evet"],
        ["K4-2", "k4-tur2", "tur2-kapanis, tur2-h04, tur2-h05, tur1-n5-h03",
         "H01/H03 kapanis; H02 n=5; H04; H05", "H02 +3.60 (n=5); H01 -1.00; H03 +0.10; H04 -28.60 vs H02; H05 -0.50 vs H02",
         "H02 TUT teyit; H01/H03/H04/H05 OLDUR", 1.85, "evet"],
        ["K5-A", "k5 oturum A", "k5-A", "AST-P vs H02, k=16 (test)", f"D16 {A['k']['16']['birincil']['D_puan']:+.2f}", A["kararlar"]["16"], None, "evet"],
        ["K5-B", "k5 oturum B", "k5-B", "AST-P vs H02, k=4 ve k=8 (test)",
         f"D4 {A['k']['4']['birincil']['D_puan']:+.2f}; D8 {A['k']['8']['birincil']['D_puan']:+.2f}",
         f"{A['kararlar']['4']} / {A['kararlar']['8']}", None, "evet"],
    ]
    kuyruklar_ot = {"K3": ["k3-baseline", "k3-baseline-v2"], "K4-0 + K4-1": ["tur0", "tur1", "tur1-h02"],
                    "K4-2": ["tur2-kapanis", "tur2-h04", "tur2-h05", "tur1-n5-h03"], "K5-A": ["k5-A"], "K5-B": ["k5-B"]}
    # K5 kurulum: K5-final §8 plan payi (gorunur ortam/veri damgasi -> baslat farki yalniz alt sinir)
    kurulum_plan = {"K5-A": 0.45, "K5-B": 0.35}
    kum = 0.0
    with open(WS / "sonuclar/tur-butce.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tur", "oturum", "kuyruklar", "kartlar", "delta_puan", "karar", "kuyruk_sa", "oturum_sa_kurulum_dahil",
                    "kurulum_kaynagi", "butceye_dahil", "kumulatif_butce_sa_20_uzerinden"])
        for r in oturum:
            ks = sum(K[a][2] for a in kuyruklar_ot[r[0]])
            if r[0] == "K3":
                ot = 4.9
                kaynak = "gunluk butce sayaci (oturum1 ~0.1 + v2 4.83)"
            elif r[6] is not None:
                ot = r[6]
                kaynak = "gunluk butce sayaci"
            else:
                ot = ks + kurulum_plan[r[0]]
                kaynak = f"kuyruk duvar (baslat->KUYRUK.done) + K5-final §8 kurulum payi {kurulum_plan[r[0]]} sa"
            if r[7] == "evet":
                kum += ot
            w.writerow([r[0], r[1], r[2], r[3], r[4], r[5], round(ks, 3), round(ot, 3), kaynak, r[7],
                        round(kum, 2) if r[7] == "evet" else ""])
    R["butce"] = {"K4_sa": 5.25, "K5_A_kuyruk_sa": round(K["k5-A"][2], 3), "K5_B_kuyruk_sa": round(K["k5-B"][2], 3),
                  "K5_kurulum_plan_sa": kurulum_plan, "K4_K5_toplam_sa": round(kum, 2)}

    def jd(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, tuple):
            return list(o)
        raise TypeError(type(o))
    (WS / "sonuclar/k5-ikincil.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=jd), encoding="utf-8")
    print("denetim sorunlu:", sorunlar, "| bitbit:", bitbit, "| parmak:", sorted(parmak))
    print(json.dumps(R["denetim_ozet"], ensure_ascii=False, default=jd)[:1500])
    for k in KLAR:
        b = R["ikincil"][str(k)]
        print(k, {kol: {a: round(b[kol][a]["ort"], 4) for a in ["acc5", "ece_softmax", "ece_sigmoid", "nll_softmax", "ort_guven_softmax",
                                                             "kirpik_tavan_payi", "z1_acc", "z1_disi_acc", "z1_ici_hata", "n_hata",
                                                             "egitim_sure_sn", "mem_tepe_gib_gpu0", "egitim_kaybi_son_epoch",
                                                             "test_acc_ast_protokol", "alt_grup_maks_fark"]} for kol in KOLLAR})
        print("  fark", json.dumps(b["fark_H02_eksi_ASTP"], default=jd))
        print("  kat", {kol: {c: round(v[0], 4) for c, v in b[kol]["kategori"].items()} for kol in KOLLAR})
        print("  enkotu", b["en_kotu_5_sinif"])
    print(json.dumps(R["dev_test"]))
    print(json.dumps(R["kuyruk_sure_sa"]))
    print(R["butce"])


if __name__ == "__main__":
    main()

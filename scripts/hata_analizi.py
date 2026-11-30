# -*- coding: utf-8 -*-
"""K3.5 hata analizi (deney-tahlilci, mod 1) — AST-P baseline, 3 seed x resmi 5-fold.

Yeniden uretim (WS kokunden):
    PYTHONIOENCODING=utf-8 python scripts/hata_analizi.py [--runs RUN1 RUN2 ...] [--etiket baseline]

Girdi : runs/<id>/{metrics.json, preds.csv, preds_fold{1..5}.npz, egriler.json, stdout.log}
        data/esc50_envanter.csv, data/data_manifest.json (coklu-fold src klipleri)
Cikti : sonuclar/hata-kirilim.csv           (sinif bazinda kirilim)
        sonuclar/hata-analizi-sayilar.json  (hata-analizi.md'deki her sayinin kaynagi)
K5'te kazanan icin ayni betik --runs ile kosar ("once/sonra" kiyasi).

Not (sema): preds_fold*.npz -> olasilik (25 epoch, 400, 50) float32; AST validate() ciktiyi
torch.sigmoid'den gecirir (src/traintest.py:291) -> satir toplamlari ~23, softmax DEGIL.
Guven = max sigmoid (AST'nin yaydigi deger). Ikinci kalibrasyon gorunumu: logit = log(p/(1-p))
(p, fp16 kuantizasyonu nedeniyle [1e-4, 1-2^-11] araligina kirpilir) -> softmax.
"""
import argparse, csv, json, math, re, hashlib
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy import stats

WS = Path(__file__).resolve().parents[1]
VARSAYILAN_RUNS = ["20261005-195843_baseline_s0", "20261005-211503_baseline_s1",
                   "20261005-225033_baseline_s2"]
KATEGORI = ["Animals", "Natural soundscapes & water", "Human non-speech",
            "Interior/domestic", "Exterior/urban"]  # ESC-50 README tablosu: target//10


def kat(t):
    return KATEGORI[int(t) // 10]


def ece(conf, dogru, nbin=15):
    kenar = np.linspace(0, 1, nbin + 1)
    e, tablo = 0.0, []
    for i in range(nbin):
        m = (conf > kenar[i]) & (conf <= kenar[i + 1]) if i else (conf >= 0) & (conf <= kenar[1])
        if m.sum() == 0:
            continue
        a, c = dogru[m].mean(), conf[m].mean()
        e += m.mean() * abs(a - c)
        tablo.append([round(kenar[i], 3), round(kenar[i + 1], 3), int(m.sum()), round(float(a), 4), round(float(c), 4)])
    return float(e), tablo


def logit_softmax(p):
    p = np.clip(p.astype(np.float64), 1e-4, 1 - 2 ** -11)
    z = np.log(p / (1 - p))
    z = z - z.max(-1, keepdims=True)
    q = np.exp(z)
    return q / q.sum(-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=VARSAYILAN_RUNS)
    ap.add_argument("--etiket", default="baseline")
    ap.add_argument("--cikti-csv", default="sonuclar/hata-kirilim.csv")
    ap.add_argument("--cikti-json", default="sonuclar/hata-analizi-sayilar.json")
    a = ap.parse_args()
    R = {}  # sayilar
    runs = [WS / "runs" / r for r in a.runs]
    S = len(runs)

    # ---------- envanter ----------
    env = {}
    with open(WS / "data/esc50_envanter.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            env[r["filename"]] = r
    man = json.loads((WS / "data/data_manifest.json").read_text(encoding="utf-8"))
    coklu = set()

    def topla(o):
        if isinstance(o, dict):
            for v in o.values():
                topla(v)
        elif isinstance(o, list):
            for v in o:
                topla(v)
        elif isinstance(o, str) and re.fullmatch(r"\d-\d+-[A-Z]-\d+\.wav", o):
            coklu.add(o)
    topla(man.get("sizinti", {}).get("coklu_fold_src_klipleri", man.get("sizinti", {})))
    R["coklu_fold_klip_sayisi_manifestten"] = len(coklu)

    # ---------- yukle ----------
    P = {}  # P[s][fold] = olasilik (E,400,50)
    H, D = {}, {}
    M, E = [], []
    preds = []
    for s, rd in enumerate(runs):
        M.append(json.loads((rd / "metrics.json").read_text(encoding="utf-8")))
        E.append(json.loads((rd / "egriler.json").read_text(encoding="utf-8"))["bolumler"])
        with open(rd / "preds.csv", encoding="utf-8") as f:
            preds.append({r["dosya"]: r for r in csv.DictReader(f)})
        P[s] = {}
        for k in range(1, 6):
            z = np.load(rd / f"preds_fold{k}.npz", allow_pickle=True)
            P[s][k] = z["olasilik"]
            if k not in H:
                H[k], D[k] = z["hedef"].astype(int), [str(x) for x in z["dosya"]]
            else:
                assert np.array_equal(H[k], z["hedef"]) and D[k] == [str(x) for x in z["dosya"]], "fold sirasi seedler arasi farkli"
    NE = P[0][1].shape[0]
    R["sema"] = {"npz_olasilik_sekil": list(P[0][1].shape), "satir_toplami_ort_son_epoch": float(P[0][1][-1].sum(1).mean()),
                 "cikti_turu": "sigmoid (softmax degil)", "preds_csv_satir": len(preds[0]),
                 "preds_csv_sutun": list(next(iter(preds[0].values())).keys())}

    # ---------- tutarlilik: preds <-> metrics <-> egriler ----------
    tut = {"fold_son_epoch_maks_fark": 0.0, "fold_ast_epoch_maks_fark": 0.0, "egri_npz_maks_fark": 0.0,
           "preds_csv_npz_tahmin_uyusmazlik": 0, "alt_grup_maks_fark": 0.0, "acc_son_epoch_maks_fark": 0.0,
           "acc_ast_protokol_maks_fark": 0.0}
    for s in range(S):
        m = M[s]
        ae = int(m["acc_ast_protokol_epoch"])
        accs, accs_ast = [], []
        for k in range(1, 6):
            p = P[s][k]
            acc_ep = (p.argmax(-1) == H[k][None]).mean(1)
            tut["egri_npz_maks_fark"] = max(tut["egri_npz_maks_fark"], float(np.abs(acc_ep - np.array(E[s][f"fold{k}"]["acc"])).max()))
            a_son = float(acc_ep[-1]); a_ast = float(acc_ep[ae - 1])
            accs.append(a_son); accs_ast.append(a_ast)
            tut["fold_son_epoch_maks_fark"] = max(tut["fold_son_epoch_maks_fark"], abs(a_son - m[f"acc_son_epoch_fold{k}"]))
            tut["fold_ast_epoch_maks_fark"] = max(tut["fold_ast_epoch_maks_fark"], abs(a_ast - m[f"acc_ast_protokol_fold{k}"]))
            for i, d in enumerate(D[k]):
                r = preds[s][d]
                if int(r["tahmin_son"]) != int(p[-1, i].argmax()) or int(r["tahmin_ast_epoch"]) != int(p[ae - 1, i].argmax()):
                    tut["preds_csv_npz_tahmin_uyusmazlik"] += 1
        tut["acc_son_epoch_maks_fark"] = max(tut["acc_son_epoch_maks_fark"], abs(np.mean(accs) - m["acc_son_epoch"]))
        tut["acc_ast_protokol_maks_fark"] = max(tut["acc_ast_protokol_maks_fark"], abs(np.mean(accs_ast) - m["acc_ast_protokol"]))
        # alt_grup (sinif) vs preds.csv son epoch
        for key, v in m.get("alt_grup", {}).items():
            t = int(key.split("_")[1])
            rows = [r for r in preds[s].values() if int(r["hedef"]) == t]
            acc = np.mean([int(r["dogru_son"]) for r in rows])
            tut["alt_grup_maks_fark"] = max(tut["alt_grup_maks_fark"], abs(acc - v))
    R["tutarlilik"] = tut

    # ---------- bit-bit ayni denetimi ----------
    bit = {"seedler_arasi_ayni_fold_cifti": [], "ayni_seed_farkli_fold": []}
    for k in range(1, 6):
        for s1, s2 in combinations(range(S), 2):
            if np.array_equal(P[s1][k], P[s2][k]):
                bit["seedler_arasi_ayni_fold_cifti"].append([k, a.runs[s1], a.runs[s2]])
    bit["fold_sha256_ilk12"] = {a.runs[s]: {k: hashlib.sha256(P[s][k].tobytes()).hexdigest()[:12] for k in range(1, 6)} for s in range(S)}
    onucus = WS / "runs/20261005-193938_baseline_onucus_s0/preds_fold1.npz"
    if onucus.exists() and "s0" in a.runs[0]:
        bit["s0_fold1_vs_onucus_fold1_ayni"] = bool(np.array_equal(np.load(onucus)["olasilik"], P[0][1]))
    R["bit_bit"] = bit

    # ---------- klip tablosu (son epoch) ----------
    klip = {}  # dosya -> dict
    for k in range(1, 6):
        for i, d in enumerate(D[k]):
            t = int(H[k][i])
            tah = [int(P[s][k][-1, i].argmax()) for s in range(S)]
            conf = [float(P[s][k][-1, i].max()) for s in range(S)]
            klip[d] = {"fold": k, "t": t, "tah": tah, "conf": conf,
                       "dogru": [int(x == t) for x in tah],
                       "sess": float(env[d]["sessiz_cerceve_orani"]), "sure": float(env[d]["kirpik_sure_s"]),
                       "take": env[d]["take"], "src": env[d]["src_file"], "esc10": env[d]["esc10"] == "True"}
    ad = {}
    for r in preds[0].values():
        ad[int(r["hedef"])] = r["hedef_ad"]
    N = len(klip)

    # ---------- 1. sinif / karisiklik / kategori ----------
    sinif = {}
    for t in range(50):
        ks = [v for v in klip.values() if v["t"] == t]
        acc_s = [np.mean([v["dogru"][s] for v in ks]) for s in range(S)]
        ae_s = []
        for s in range(S):
            ae = int(M[s]["acc_ast_protokol_epoch"])
            cnt = 0
            for k in range(1, 6):
                mk = H[k] == t
                cnt += int((P[s][k][ae - 1][mk].argmax(-1) == t).sum())
            ae_s.append(cnt / len(ks))
        hata_hedef = {}
        for v in ks:
            for s in range(S):
                if not v["dogru"][s]:
                    hata_hedef[v["tah"][s]] = hata_hedef.get(v["tah"][s], 0) + 1
        en = sorted(hata_hedef.items(), key=lambda x: -x[1])
        cw = [v["conf"][s] for v in ks for s in range(S) if not v["dogru"][s]]
        cc = [v["conf"][s] for v in ks for s in range(S) if v["dogru"][s]]
        sinif[t] = {"acc_s": acc_s, "ort": float(np.mean(acc_s)), "std": float(np.std(acc_s, ddof=1)),
                    "ast_ort": float(np.mean(ae_s)), "n_hata": int(sum(1 - x for v in ks for x in v["dogru"])),
                    "en_cok_karistigi": (ad[en[0][0]] if en else ""), "en_cok_n": (en[0][1] if en else 0),
                    "ikinci": (f"{ad[en[1][0]]}:{en[1][1]}" if len(en) > 1 else ""),
                    "sess_ort": float(np.mean([v["sess"] for v in ks])),
                    "conf_dogru_ort": float(np.mean(cc)) if cc else float("nan"),
                    "conf_yanlis_ort": float(np.mean(cw)) if cw else float("nan"),
                    "her_seed_yanlis_klip": int(sum(1 for v in ks if sum(v["dogru"]) == 0)),
                    "en_az_bir_seed_yanlis_klip": int(sum(1 for v in ks if sum(v["dogru"]) < S))}
    R["toplam_hata_klip_seed"] = int(sum(1 - x for v in klip.values() for x in v["dogru"]))
    R["genel_acc_son_epoch_seed"] = [float(np.mean([v["dogru"][s] for v in klip.values()])) for s in range(S)]
    sira = sorted(range(50), key=lambda t: sinif[t]["ort"])
    R["en_kotu_10"] = [{"t": t, "ad": ad[t], "kat": kat(t), "ort": round(sinif[t]["ort"], 4), "std": round(sinif[t]["std"], 4),
                        "seed": [round(x, 3) for x in sinif[t]["acc_s"]], "n_hata": sinif[t]["n_hata"],
                        "karistigi": f'{sinif[t]["en_cok_karistigi"]}:{sinif[t]["en_cok_n"]}', "ikinci": sinif[t]["ikinci"]}
                       for t in sira[:10]]
    R["mukemmel_sinif_sayisi_3seed"] = int(sum(1 for t in range(50) if sinif[t]["ort"] == 1.0))
    hata_kutle = sorted([sinif[t]["n_hata"] for t in range(50)], reverse=True)
    R["hata_kutlesi_en_kotu10_payi"] = float(sum(hata_kutle[:10]) / sum(hata_kutle))
    # karisiklik ciftleri (yonlu ve yonsuz), 3 seed toplam
    yon, yonsuz = {}, {}
    for v in klip.values():
        for s in range(S):
            if not v["dogru"][s]:
                c = (v["t"], v["tah"][s]); yon[c] = yon.get(c, 0) + 1
                u = tuple(sorted(c)); yonsuz[u] = yonsuz.get(u, 0) + 1
    R["karisiklik_yonsuz_ilk10"] = [{"a": ad[x], "b": ad[y], "n": n, "pay": round(n / R["toplam_hata_klip_seed"], 4),
                                     "a->b": yon.get((x, y), 0), "b->a": yon.get((y, x), 0)}
                                    for (x, y), n in sorted(yonsuz.items(), key=lambda z: -z[1])[:10]]
    R["karisiklik_yonsuz_ilk10_payi"] = float(sum(d["n"] for d in R["karisiklik_yonsuz_ilk10"]) / R["toplam_hata_klip_seed"])
    R["kategici_ici_hata_payi"] = float(sum(n for (x, y), n in yon.items() if x // 10 == y // 10) / R["toplam_hata_klip_seed"])
    # surekli/genis-bantli gurultu kumesi — POST-HOC: karisiklik listesi goruldukten SONRA tanimlandi (on-kayitli degil)
    KUME = {40: "helicopter", 47: "airplane", 35: "washing_machine", 44: "engine", 41: "chainsaw", 36: "vacuum_cleaner",
            16: "wind", 11: "sea_waves", 45: "train", 49: "hand_saw"}
    ic = sum(n for (x, y), n in yon.items() if x in KUME and y in KUME)
    R["kume_surekli_gurultu"] = {"siniflar": list(KUME.values()), "kume_ici_hata": int(ic),
                                 "pay": float(ic / R["toplam_hata_klip_seed"]),
                                 "kume_siniflarinin_toplam_hatasi": int(sum(sinif[t]["n_hata"] for t in KUME)),
                                 "kume_klip_payi": len(KUME) / 50}
    # 3-seed olasilik ortalamasi ensemble (yalniz analiz; secimde kullanilmaz)
    ens = []
    for k in range(1, 6):
        qm = np.mean([logit_softmax(P[s][k][-1]) for s in range(S)], 0)
        ens.append(float((qm.argmax(-1) == H[k]).mean()))
    R["seed_ensemble_3_acc_fold"] = ens
    R["seed_ensemble_3_acc"] = float(np.mean(ens))
    R["oracle_ust_sinir_en_az_bir_seed_dogru"] = float(np.mean([max(v["dogru"]) for v in klip.values()]))
    katr = {}
    for c in range(5):
        acc_s = [np.mean([v["dogru"][s] for v in klip.values() if v["t"] // 10 == c]) for s in range(S)]
        katr[KATEGORI[c]] = {"ort": round(float(np.mean(acc_s)), 4), "std": round(float(np.std(acc_s, ddof=1)), 4),
                             "seed": [round(float(x), 4) for x in acc_s],
                             "n_hata_3seed": int(sum(1 - v["dogru"][s] for v in klip.values() if v["t"] // 10 == c for s in range(S)))}
    R["kategori"] = katr

    # ---------- 2. fold / seed varyansi ve MDE ----------
    FS = np.array([[M[s][f"acc_son_epoch_fold{k}"] for k in range(1, 6)] for s in range(S)])  # S x 5
    R["fold_seed_matris_son_epoch"] = FS.round(4).tolist()
    R["fold_ort_seedler_uzerinden"] = FS.mean(0).round(4).tolist()
    R["fold_ici_seed_std"] = FS.std(0, ddof=1).round(4).tolist()
    R["seed_ort_5fold"] = FS.mean(1).round(4).tolist()
    R["seed_arasi_std_5fold_ort"] = float(FS.mean(1).std(ddof=1))
    R["fold_arasi_std_seed_ort"] = float(FS.mean(0).std(ddof=1))
    sig_w = float(np.sqrt(FS.var(0, ddof=1).mean()))  # havuzlanmis fold-ici seed std (tek 400-klip fold)
    R["havuz_fold_ici_seed_std"] = sig_w
    # ampirik plasebo farki: ayni fold, farkli seed -> d = acc_s1 - acc_s2
    dif = [FS[s1, k] - FS[s2, k] for k in range(5) for s1, s2 in combinations(range(S), 2)]
    R["plasebo_fold_farki_sd"] = float(np.sqrt(np.mean(np.square(dif))))  # E[d]=0 varsayimiyla RMS
    # klip duzeyi uyusmazlik (ayni fold, iki seed): b+c
    unc = []
    for k in range(1, 6):
        for s1, s2 in combinations(range(S), 2):
            d1 = (P[s1][k][-1].argmax(-1) == H[k]); d2 = (P[s2][k][-1].argmax(-1) == H[k])
            unc.append(int((d1 != d2).sum()))
    R["seed_cifti_uyusmaz_klip_400de"] = {"ort": float(np.mean(unc)), "min": int(min(unc)), "maks": int(max(unc))}
    R["mcnemar_sd_400"] = float(np.sqrt(np.mean(unc)) / 400)
    t_a = stats.t.ppf(0.975, S - 1); t_b = stats.t.ppf(0.80, S - 1)
    kat_t = float(t_a + t_b)
    z_k = float(stats.norm.ppf(0.975) + stats.norm.ppf(0.80))
    sd_d_dev = math.sqrt(2) * sig_w                 # rho=0 (muhafazakar)
    sd_d_cv5 = math.sqrt(2) * sig_w / math.sqrt(5)  # 5 fold ortalamasi, foldlar bagimsiz
    sd_d_cv5_amp = math.sqrt(2) * R["seed_arasi_std_5fold_ort"]
    R["MDE"] = {
        "varsayim": "eslestirilmis t (iki yonlu a=0.05, guc 0.80), n=3 seed, df=2; sigma_d = sqrt(2)*sigma_seed (rho=0, muhafazakar)",
        "t_katsayi_df2": kat_t, "z_katsayi_buyuk_n": z_k,
        "sigma_seed_tek_fold_400": sig_w, "sigma_seed_5fold_ort_ampirik": R["seed_arasi_std_5fold_ort"],
        "cv5_tam_mde_puan_havuz": 100 * kat_t * sd_d_cv5 / math.sqrt(S),
        "cv5_tam_mde_puan_ampirik": 100 * kat_t * sd_d_cv5_amp / math.sqrt(S),
        "dev_tek_fold_mde_puan": 100 * kat_t * sd_d_dev / math.sqrt(S),
        "dev_tek_fold_mde_puan_n5": 100 * float(stats.t.ppf(0.975, 4) + stats.t.ppf(0.80, 4)) * sd_d_dev / math.sqrt(5),
        "dev_tek_fold_mde_puan_n10": 100 * float(stats.t.ppf(0.975, 9) + stats.t.ppf(0.80, 9)) * sd_d_dev / math.sqrt(10),
        "dev_mcnemar_tek_seed_mde_puan": 100 * z_k * R["mcnemar_sd_400"],
        "uyari": "dev_split 1200 klipte egitir (cv5: 1600); sigma_seed cv5 foldlarindan vekil -> dev'de gercek sigma muhtemelen daha buyuk; k-alt kumelerinde daha da buyuk. Tur 0'da olculmeli.",
    }

    # ---------- 3. klip ozellikleri ----------
    sinif_hata = {t: 1 - sinif[t]["ort"] for t in range(50)}
    def kirilim(maske_f, ad_):
        ks = [v for v in klip.values() if maske_f(v)]
        if not ks:
            return None
        h = float(np.mean([1 - x for v in ks for x in v["dogru"]]))
        bek = float(np.mean([sinif_hata[v["t"]] for v in ks]))
        n_h = int(sum(1 - x for v in ks for x in v["dogru"]))
        # tek yonlu binom (3 seed tahmini bagimsiz sayilir -> p iyimser; yalniz yonlendirici)
        pb = float(stats.binomtest(n_h, len(ks) * S, min(max(bek, 1e-9), 1 - 1e-9), alternative="greater").pvalue)
        return {"grup": ad_, "n_klip": len(ks), "n_hata_3seed": n_h, "hata_orani": round(h, 4), "sinif_beklenen_hata": round(bek, 4),
                "fazla_hata_puan": round(100 * (h - bek), 2), "binom_p_fazla": round(pb, 4)}
    sess_bin = [(-1, 0.0, "sess=0"), (0.0, 0.25, "0<sess<=0.25"), (0.25, 0.5, "0.25<sess<=0.5"),
                (0.5, 0.75, "0.5<sess<=0.75"), (0.75, 1.01, "sess>0.75")]
    R["sessizlik_kirilim"] = [kirilim(lambda v, lo=lo, hi=hi: (v["sess"] > lo) and (v["sess"] <= hi) if lo >= 0 else v["sess"] == 0.0, n)
                              for lo, hi, n in sess_bin]
    q = np.quantile([v["sess"] for v in klip.values()], [0.25, 0.5, 0.75, 0.9])
    R["sessizlik_kantilleri_25_50_75_90"] = q.round(4).tolist()
    R["sure_kirilim"] = [kirilim(lambda v: v["sure"] < 1.0, "etkin<1s"), kirilim(lambda v: 1.0 <= v["sure"] < 2.5, "1-2.5s"),
                         kirilim(lambda v: 2.5 <= v["sure"] < 5.0, "2.5-5s"), kirilim(lambda v: v["sure"] >= 5.0, "tam 5s")]
    R["take_kirilim"] = [kirilim(lambda v: v["take"] == "A", "take A"), kirilim(lambda v: v["take"] != "A", "take B+ (cok parcali kaynak)")]
    R["esc10_kirilim"] = [kirilim(lambda v: v["esc10"], "ESC-10 sinif"), kirilim(lambda v: not v["esc10"], "ESC-10 disi")]
    R["coklu_fold_9_klip"] = [{"dosya": d, "sinif": ad[klip[d]["t"]], "fold": klip[d]["fold"], "dogru_seed": klip[d]["dogru"],
                              "tahmin": [ad[x] for x in klip[d]["tah"]]} for d in sorted(coklu) if d in klip]
    R["coklu_fold_9_klip_hata_sayisi"] = int(sum(3 - sum(x["dogru_seed"]) for x in R["coklu_fold_9_klip"]))
    # bu 9 klip haric acc
    R["acc_9klip_haric_seed"] = [float(np.mean([v["dogru"][s] for d, v in klip.items() if d not in coklu])) for s in range(S)]

    # kalibrasyon
    cal = {}
    for s in range(S):
        conf = np.concatenate([P[s][k][-1].max(-1) for k in range(1, 6)])
        dog = np.concatenate([(P[s][k][-1].argmax(-1) == H[k]) for k in range(1, 6)]).astype(float)
        q_ = np.concatenate([logit_softmax(P[s][k][-1]) for k in range(1, 6)])
        e1, tb1 = ece(conf, dog); e2, tb2 = ece(q_.max(-1), dog)
        y = np.concatenate([H[k] for k in range(1, 6)])
        nll = float(-np.log(np.clip(q_[np.arange(len(y)), y], 1e-12, 1)).mean())
        srt = np.sort(q_, -1); marj = srt[:, -1] - srt[:, -2]
        def auroc(skor, pozitif):  # Mann-Whitney
            r = stats.rankdata(skor); n1 = pozitif.sum(); n0 = len(skor) - n1
            return float((r[pozitif].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
        cal[a.runs[s]] = {"auroc_hata_tespit_sigmoid": auroc(-conf, dog == 0), "auroc_hata_tespit_softmax_marj": auroc(-marj, dog == 0),
                          "ece15_max_sigmoid": e1, "ece15_logit_softmax": e2, "nll_logit_softmax": nll,
                          "ort_guven_sigmoid": float(conf.mean()), "acc": float(dog.mean()),
                          "yanlis_ort_guven_sigmoid": float(conf[dog == 0].mean()),
                          "yanlis_guven_gt_0p9_sayisi": int(((conf > 0.9) & (dog == 0)).sum()),
                          "yanlis_sayisi": int((dog == 0).sum()), "tablo_sigmoid": tb1}
    R["kalibrasyon"] = cal
    R["ece_sigmoid_ort"] = float(np.mean([c["ece15_max_sigmoid"] for c in cal.values()]))
    R["ece_softmax_ort"] = float(np.mean([c["ece15_logit_softmax"] for c in cal.values()]))
    # zor klipler
    zor = [(d, v) for d, v in klip.items() if sum(v["dogru"]) == 0]
    ayni_yanlis = [(d, v) for d, v in zor if len(set(v["tah"])) == 1]
    R["zor_klip_sayisi_3seed_yanlis"] = len(zor)
    R["zor_klip_ayni_yanlis_sinif"] = len(ayni_yanlis)
    R["en_az_bir_seed_yanlis_klip"] = int(sum(1 for v in klip.values() if sum(v["dogru"]) < S))
    R["tam_1_seed_yanlis_klip"] = int(sum(1 for v in klip.values() if sum(v["dogru"]) == S - 1))
    R["hata_kutlesi_zor_klip_payi"] = float(3 * len(zor) / R["toplam_hata_klip_seed"])
    R["zor_klipler"] = sorted([{"dosya": d, "fold": v["fold"], "sinif": ad[v["t"]], "tahmin": [ad[x] for x in v["tah"]],
                                "guven_ort": round(float(np.mean(v["conf"])), 3), "sess": v["sess"], "etkin_sure_s": v["sure"],
                                "coklu_fold": d in coklu} for d, v in zor], key=lambda x: -x["guven_ort"])
    R["zor_klip_guven_gt_0p9"] = int(sum(1 for z in R["zor_klipler"] if z["guven_ort"] > 0.9))

    # ---------- 4. egitim dinamigi ----------
    acc_ep = np.array([[E[s][f"fold{k}"]["acc"] for k in range(1, 6)] for s in range(S)])  # S x 5 x E
    ort_ep = acc_ep.mean((0, 1))
    R["epoch_ort_acc_3seed_5fold"] = ort_ep.round(4).tolist()
    son = ort_ep[-1]
    R["doyma_epoch_son_0p5puan_icinde"] = int(np.argmax(ort_ep >= son - 0.005) + 1)
    R["doyma_epoch_son_0p25puan_icinde"] = int(np.argmax(ort_ep >= son - 0.0025) + 1)
    R["en_iyi_epoch_3seed_ort"] = int(ort_ep.argmax() + 1)
    R["epoch_10_25_aralik_puan"] = float(100 * (ort_ep[9:].max() - ort_ep[9:].min()))
    R["iyimserlik_ast_eksi_son_seed_puan"] = [round(100 * (M[s]["acc_ast_protokol"] - M[s]["acc_son_epoch"]), 3) for s in range(S)]
    R["ast_secilen_epoch_seed"] = [int(M[s]["acc_ast_protokol_epoch"]) for s in range(S)]
    tl = np.array([[E[s][f"fold{k}"]["train_loss"] for k in range(1, 6)] for s in range(S)]).mean((0, 1))
    R["train_loss_ep1_5_10_25"] = [round(float(tl[i]), 4) for i in (0, 4, 9, NE - 1)]
    lr = E[0]["fold1"]["lr"]
    R["lr_ep1_6_15_25"] = [lr[0], lr[5], lr[14], lr[-1]]
    R["lr_son_orani"] = lr[-1] / lr[0]
    vl = np.array([[E[s][f"fold{k}"]["valid_loss"] for k in range(1, 6)] for s in range(S)]).mean((0, 1))
    R["valid_loss_ep1_25_not"] = [round(float(vl[0]), 4), round(float(vl[-1]), 4)]
    # epoch basi NLL/ECE (logit-softmax) ve yanlis guveni — asiri uyum isareti
    dyn = []
    for ep in range(NE):
        nlls, eces, wc = [], [], []
        for s in range(S):
            for k in range(1, 6):
                pp = P[s][k][ep]; qq = logit_softmax(pp); dog = pp.argmax(-1) == H[k]
                nlls.append(-np.log(np.clip(qq[np.arange(400), H[k]], 1e-12, 1)).mean())
                eces.append(ece(pp.max(-1), dog.astype(float))[0])
                if (~dog).any():
                    wc.append(pp.max(-1)[~dog].mean())
        dyn.append({"epoch": ep + 1, "acc": round(float(ort_ep[ep]), 4), "nll_softmax": round(float(np.mean(nlls)), 4),
                    "ece_sigmoid": round(float(np.mean(eces)), 4), "yanlis_guven": round(float(np.mean(wc)), 4)})
    R["dinamik"] = dyn
    R["nll_min_epoch"] = int(np.argmin([d["nll_softmax"] for d in dyn]) + 1)

    # ---------- 5. hesap profili ----------
    sure_fold, ps = [], []
    for rd in runs:
        txt = (rd / "stdout.log").read_text(encoding="utf-8", errors="replace")
        sure_fold += [float(x) for x in re.findall(r"fold\d: bitti ([\d.]+) dk", txt)]
        ps += [float(x) for x in re.findall(r"Per Sample Total Time ([\d.]+)", txt)]
    # duman/onucus: 2 epoch ve 25 epoch tek fold -> epoch basi egim ve sabit
    def ms(rid):
        p = WS / "runs" / rid / "metrics.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    d2a, d2b, o25 = ms("20261005-193610_baseline_duman_s0"), ms("20261005-193751_baseline_duman_s1"), ms("20261005-193938_baseline_onucus_s0")
    hp = {"fold_sure_dk": {"n": len(sure_fold), "ort": float(np.mean(sure_fold)), "min": min(sure_fold), "maks": max(sure_fold)},
          "per_sample_train_sn": {"n": len(ps), "ort": float(np.mean(ps)), "min": min(ps), "maks": max(ps)},
          "egitim_sure_sn_seed": [M[s]["egitim_sure_sn"] for s in range(S)],
          "mem_tepe_gib_gpu0": M[0]["mem_tepe_gib_gpu0"], "mem_toplam_gib_gpu0": M[0]["mem_toplam_gib_gpu0"],
          "mem_marj_gib_gpu0": M[0]["mem_marj_gib_gpu0"], "mem_tepe_gib_gpu1": M[0]["mem_tepe_gib_gpu1"]}
    if d2a and o25:
        t2 = (d2a["egitim_sure_sn"] + d2b["egitim_sure_sn"]) / 2
        egim = (o25["egitim_sure_sn"] - t2) / 23
        sabit = t2 - 2 * egim
        hp.update({"epoch_sn_egim": egim, "fold_sabit_sn": sabit})
        t_tr = hp["per_sample_train_sn"]["ort"]
        ev = egim - 1600 * t_tr
        hp["egitim_1600_epoch_sn"] = 1600 * t_tr
        hp["deger_400_epoch_sn"] = ev
        def kosum_sn(n_tr, ep, n_ev=400):
            return sabit + ep * (n_tr * t_tr + ev * n_ev / 400)
        bt = 20 * 3600.0
        k5 = 3 * float(np.mean([M[s]["egitim_sure_sn"] for s in range(S)]))
        hp["K5_rezerv_3x5fold_sa"] = k5 / 3600
        kalan = bt - k5
        hp["K4_kalan_sa"] = kalan / 3600
        senaryo = []
        for ad_, n in [("dev tam (k=24)", 1200), ("k=16", 800), ("k=8", 400), ("k=4", 200)]:
            adim_ep = math.ceil(n / 48)
            for mod, ep in [("25 epoch sabit", 25), ("adim-esit (850 adim)", math.ceil(850 / adim_ep))]:
                t = kosum_sn(n, ep)
                senaryo.append({"kol": ad_, "n_egitim": n, "mod": mod, "epoch": ep, "adim_toplam": ep * adim_ep,
                                "kosum_dk": round(t / 60, 2), "kosum_x_seed_K4e_sigar": int(kalan // t),
                                "egitim_payi": round(ep * n * t_tr / t, 3)})
        hp["senaryolar"] = senaryo
        hp["tur0_baseline_k4_8_16_x3seed_25ep_sa"] = sum(3 * kosum_sn(n, 25) for n in (200, 400, 800)) / 3600
        hp["tur0_baseline_dev_tam_x3seed_sa"] = 3 * kosum_sn(1200, 25) / 3600
        kol = {4: 200, 8: 400, 16: 800}
        kart_3kol = sum(3 * kosum_sn(n, 25) for n in kol.values())
        hp["kart_basi_3kol_x3seed_25ep_dk"] = kart_3kol / 60
        hp["kart_sayisi_3kol_tur0_sonrasi"] = int((kalan - sum(3 * kosum_sn(n, 25) for n in kol.values())) // kart_3kol)
        kart_3kol_ae = sum(3 * kosum_sn(n, math.ceil(850 / math.ceil(n / 48))) for n in kol.values())
        hp["kart_basi_3kol_x3seed_adimesit_dk"] = kart_3kol_ae / 60
        hp["kart_sayisi_3kol_adimesit_tur0_sonrasi"] = int((kalan - kart_3kol_ae) // kart_3kol_ae)
        tek_k8 = 3 * kosum_sn(400, 25)
        hp["kart_basi_k8_x3seed_25ep_dk"] = tek_k8 / 60
        hp["tam_K4_45kosum_k8_sa"] = 45 * kosum_sn(400, 25) / 3600
        # K5 veri-verimli final: cv5 (5 fold, 1600 havuzdan k/sinif, test 400) x 3 seed, k=4/8/16
        cv5k = {k: 5 * kosum_sn(n, 25) for k, n in kol.items()}
        hp["cv5_kkol_tek_seed_sa"] = {k: v / 3600 for k, v in cv5k.items()}
        hp["cv5_kkol_3seed_bir_sistem_sa"] = 3 * sum(cv5k.values()) / 3600
        hp["cv5_kkol_3seed_baseline_arti_kazanan_sa"] = 2 * 3 * sum(cv5k.values()) / 3600
        hp["cv5_tek_seed_sa_olculen"] = float(np.mean([M[s]["egitim_sure_sn"] for s in range(S)])) / 3600
    R["hesap"] = hp

    # ---------- yaz ----------
    (WS / a.cikti_json).write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(WS / a.cikti_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "sinif", "kategori"] + [f"acc_son_{Path(r).name.split('_')[-1]}" for r in a.runs] +
                   ["acc_son_ort", "acc_son_std", "acc_ast_epoch_ort", "n_hata_3seed", "en_cok_karistigi", "en_cok_n",
                    "ikinci_karisim", "her_seed_yanlis_klip", "en_az_bir_seed_yanlis_klip", "sessizlik_ort",
                    "guven_dogru_ort", "guven_yanlis_ort", "sira_en_kotu"])
        for rank, t in enumerate(sira, 1):
            x = sinif[t]
            w.writerow([t, ad[t], kat(t)] + [round(v, 4) for v in x["acc_s"]] +
                       [round(x["ort"], 4), round(x["std"], 4), round(x["ast_ort"], 4), x["n_hata"], x["en_cok_karistigi"],
                        x["en_cok_n"], x["ikinci"], x["her_seed_yanlis_klip"], x["en_az_bir_seed_yanlis_klip"],
                        round(x["sess_ort"], 4), round(x["conf_dogru_ort"], 4),
                        "" if math.isnan(x["conf_yanlis_ort"]) else round(x["conf_yanlis_ort"], 4), rank])
    print(json.dumps({k: R[k] for k in ["tutarlilik", "bit_bit", "genel_acc_son_epoch_seed", "MDE"]}, ensure_ascii=False, indent=1))
    print("yazildi:", a.cikti_csv, a.cikti_json)


if __name__ == "__main__":
    main()

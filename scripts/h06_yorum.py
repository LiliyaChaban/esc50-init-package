#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
h06_yorum.py — kart H06 (hipotezler/H06.md) §5 YORUM KURALLARI'nin makine uygulamasi. ON-KAYITLI: kuyruk h06
baslamadan once yazildi; hash hipotezler/ONKAYIT-H06.sha256. KOSUM SONRASI DEGISTIRILMEZ (duzeltme -> yeni kart H06b).

Girdi: leaderboard satirlari (konudan-makale leaderboard.py topla(): runs/*/.done rc=0 + metrics_var) -> val_acc_son_epoch;
mekanik denetim icin ayni kosumlarin dosyalari (config.json, .done, kosum_bilgi.json, egriler.json, preds_dev.npz).
Kollar (kuyruk h06*, hipotez H06): a25 = H06-ASTP-k4-25 · e25 = H06-H02-k4-25 · aSE = H06-ASTP-k4-ae · eSE = H06-H02-k4-ae.
Seed s in {0,1,2}; degerler puan (x100).

Sira (kart §5): 0 Gecerlilik (her kolda n=3 + mekanik DUR yok; degilse (iii) YETERSIZ; secenek C/D -> (i*) kurali)
  -> 1 Kirmizi bayrak (kartin esik satiri) -> INCELE (etiket hesaplanir, denetim bitene kadar YAZILMAZ)
  -> 2 Cerceve: D25 < 3.48 -> CERCEVE YOK; D25 > 13 -> INCELE (R-d)
  -> 3 (ii) KUCULDU: [C <= -3.48 ve GA_ust(C) < 0] veya [rho <= 0.5 ve c_s < 0, 3/3]
  -> 4 (i) KORUNDU: DSE >= X ve GA_alt(dSE) >= +1.0 ve dSE_s > 0, 3/3 ; alt etiket (i+) C >= +3.48 ve GA_alt(C) > 0
  -> 5 (iii) BELIRSIZ.
Tanimlar: d25_s = e25_s - a25_s; dSE_s = eSE_s - aSE_s; c_s = dSE_s - d25_s; D25/DSE/C ortalamalar; eslestirilmis t
(df=2, t0.975 = 4.303), %95 GA; rho = DSE/D25 (yalniz D25 >= 3.48); X = max(D25 - 3.48, 0.5*D25); G_A = ort(aSE - a25),
G_E = ort(eSE - e25).
Secenekler (kart §6; --secenek, kosulan plana gore — sonuca gore SECILMEZ): A/B dort kol; A- (a25 yerine H00-k4, beyan);
C (e25, aSE, a25) ve D (e25, aSE; a25 = H00-k4) -> yalniz (i*) ya da (iii).

  python scripts/h06_yorum.py [--kok WS] [--sk <leaderboard.py dizini>] [--secenek A] [--cikti sonuclar/h06-yorum]
Cikti: <cikti>.json + <cikti>.md + stdout. Cikis: 0 etiket uretildi (YETERSIZ dahil) · 2 girdi/arac yok.
"""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS_VARS = Path(__file__).resolve().parents[1]

KOLLAR = {"a25": "H06-ASTP-k4-25", "e25": "H06-H02-k4-25", "aSE": "H06-ASTP-k4-ae", "eSE": "H06-H02-k4-ae"}
SE_SAPMA = {"n-epochs": 170, "lrscheduler_start": 34, "lrscheduler_step": 7}
BEKLENEN = {"a25": {"epoch": 25, "adim": 125, "sapma": {}, "h02": False},
            "e25": {"epoch": 25, "adim": 125, "sapma": {}, "h02": True},
            "aSE": {"epoch": 170, "adim": 850, "sapma": SE_SAPMA, "h02": False},
            "eSE": {"epoch": 170, "adim": 850, "sapma": SE_SAPMA, "h02": True}}
SEEDLER = ("0", "1", "2")
H00K4_YEDEK = {"0": "20261006-085300_H00-k4_onucus_s0", "1": "20261006-092821_H00-k4_onucus_s1",
               "2": "20261006-094657_H00-k4_s2"}  # kart ebeveyn satiri (farkli oturum, sox girdisi 178332ec)
SES16_PIN = "b9956353f6c2f647af694cebe7ff15479d15c0e83dbe6a758ea1e6f6485ffed3"  # env/ses16_donuk_pin.json
EAT_PIN = "5fa59385650eeb7b6c74414461306e055d943523cd7206c181e2d329969fff1b"  # kart: H02 ckpt sha256 5fa59385...
LR_EP35, LR_SON, LR_TOL = 8.5e-6, 1e-5 * 0.85 ** 20, 0.01
MDE3, T975, PRATIK_MARJ = 3.48, {2: 4.303}, 1.0
Z1 = {40, 47, 35, 44, 41, 36, 16, 11, 45, 49}  # scripts/k5_ikincil.py (hata-analizi §1.2)
SECENEK_KOL = {"A": ("a25", "e25", "aSE", "eSE"), "B": ("a25", "e25", "aSE", "eSE"), "A-": ("e25", "aSE", "eSE"),
               "C": ("e25", "aSE", "a25"), "D": ("e25", "aSE")}


# ───────────────────────── istatistik ─────────────────────────
def istat(x):
    n = len(x)
    m = sum(x) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1)) if n > 1 else float("nan")
    df = n - 1
    if n < 2:
        return {"n": n, "ort": m, "sd": sd, "t": None, "p": None, "ga": [None, None], "degerler": x}
    se = sd / math.sqrt(n)
    if se == 0:
        t = math.inf if m != 0 else 0.0
    else:
        t = m / se
    if df == 2:  # Student-t df=2 kapali bicim: p = 1 - |t| / sqrt(t^2 + 2)
        p = 0.0 if math.isinf(t) else 1 - abs(t) / math.sqrt(t * t + 2)
        tk = T975[2]
    else:
        try:
            from scipy import stats
            p = float(2 * stats.t.sf(abs(t), df)) if not math.isinf(t) else 0.0
            tk = float(stats.t.ppf(0.975, df))
        except Exception:  # noqa: BLE001
            p, tk = None, None
    ga = [m - tk * se, m + tk * se] if tk is not None else [None, None]
    return {"n": n, "ort": m, "sd": sd, "t": t, "p": p, "ga": ga, "degerler": x}


def logit_softmax(p):  # scripts/k5_ikincil.py / hata_analizi.py ile birebir
    import numpy as np
    p = np.clip(p.astype(np.float64), 1e-4, 1 - 2 ** -11)
    z = np.log(p / (1 - p))
    z = z - z.max(-1, keepdims=True)
    q = np.exp(z)
    return q / q.sum(-1, keepdims=True)


def ece(conf, dogru, nbin=15):  # scripts/k5_ikincil.py ile birebir
    import numpy as np
    kenar = np.linspace(0, 1, nbin + 1)
    e = 0.0
    for i in range(nbin):
        m = (conf > kenar[i]) & (conf <= kenar[i + 1]) if i else (conf >= 0) & (conf <= kenar[1])
        if m.sum() == 0:
            continue
        e += m.mean() * abs(dogru[m].mean() - conf[m].mean())
    return float(e)


# ───────────────────────── girdi ─────────────────────────
def jy(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def leaderboard_satirlari(kok: Path, sk: Path):
    lb = sk / "leaderboard.py"
    if not lb.exists():
        raise SystemExit(f"HATA: leaderboard.py yok: {lb} (--sk)")
    spec = importlib.util.spec_from_file_location("leaderboard_h06", lb)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.topla(kok)


def h06_kosumlari(kok: Path):
    out = []
    for d in sorted((kok / "runs").glob("*/")):
        c = jy(d / "config.json")
        if not c or c.get("hipotez") != "H06" or not str(c.get("kuyruk") or "").startswith("h06"):
            continue
        dn = jy(d / ".done") or {}
        out.append({"run_id": c.get("run_id", d.name), "dizin": d, "varyant": c.get("varyant"),
                    "seed": str(c.get("seed")), "asama": int(c.get("asama", 3)), "kuyruk": c.get("kuyruk"),
                    "komut": c.get("komut") or [], "rc": dn.get("rc"), "m": dn.get("metrics") or {}})
    return out


def mekanik(kol, k, dur):
    """Kartin 'Mekanik DUR' satiri (kosum basina)."""
    import numpy as np
    b = BEKLENEN[kol]
    m, d, rid = k["m"], k["dizin"], k["run_id"]
    v = m.get("val_acc_son_epoch")
    if v is None or not math.isfinite(float(v)):
        dur.append(("NaN", f"{rid}: val_acc_son_epoch sonlu degil/yok"))
    if m.get("epoch_sayisi") != b["epoch"]:
        dur.append(("epoch", f"{rid}: epoch_sayisi {m.get('epoch_sayisi')} != {b['epoch']}"))
    kb = jy(d / "kosum_bilgi.json") or {}
    adim = m.get("adim_sayilan")
    if adim is None:
        adim = ((kb.get("fold_bilgi") or {}).get("dev") or {}).get("son_adim")
    if adim != b["adim"]:
        dur.append(("adim", f"{rid}: sayilan egitim adimi {adim} != {b['adim']}"))
    eg = jy(d / "egriler.json")
    lr = (((eg or {}).get("bolumler") or {}).get("dev") or {}).get("lr")
    if not lr or len(lr) != b["epoch"]:
        dur.append(("lr", f"{rid}: egriler.json lr dizisi yok/uzunluk {len(lr) if lr else None}"))
    elif kol in ("aSE", "eSE"):
        if abs(lr[34] - LR_EP35) > LR_TOL * LR_EP35:
            dur.append(("lr", f"{rid}: lr(ep35) {lr[34]:.4e} != 8.5e-6 (+-%1)"))
        if abs(lr[169] - LR_SON) > LR_TOL * LR_SON:
            dur.append(("lr", f"{rid}: lr(ep170) {lr[169]:.4e} != 3.876e-7 (+-%1)"))
    sapma = kb.get("tarif_sapmasi")
    if sapma is None:
        dur.append(("tarif", f"{rid}: kosum_bilgi.json tarif_sapmasi yok"))
    else:
        disi = sorted(set(sapma) - set(SE_SAPMA))
        if disi:
            dur.append(("tarif", f"{rid}: tarif_sapmasi izinli kume disinda: {disi}"))
        if {kk: sapma[kk] for kk in sapma} != b["sapma"]:
            dur.append(("tarif", f"{rid}: tarif_sapmasi {sapma} != beklenen {b['sapma']}"))
    mem = m.get("mem_tepe_gib_gpu0")
    if mem is None or float(mem) > 14.0:
        dur.append(("bellek", f"{rid}: mem_tepe_gib_gpu0 {mem} (> 14.0 GiB ya da olcum yok)"))
    if any(str(kk).startswith("test_") for kk in m) or m.get("m4_testsiz") != 1:
        dur.append(("M4", f"{rid}: metrics.json'da test anahtari / m4_testsiz != 1"))
    if m.get("protokol") != "dev":
        dur.append(("protokol", f"{rid}: protokol {m.get('protokol')} != dev"))
    if m.get("ses16_donuk") != 1:
        dur.append(("ses16", f"{rid}: ses16_donuk != 1 (dondurulmus girdi degil)"))
    kmt = [str(x) for x in k["komut"]]
    if f"data/splits/lowres_k4_s{k['seed']}_dev.csv" not in kmt or "--seed" not in kmt or \
            kmt[kmt.index("--seed") + 1] != k["seed"]:
        dur.append(("eslestirme", f"{rid}: komut (alt kume, tohum) != (lowres_k4_s{k['seed']}_dev, {k['seed']})"))
    if b["h02"]:
        if m.get("eat_ckpt_sha256") != EAT_PIN or m.get("varyant") != "h02_eat":
            dur.append(("ckpt", f"{rid}: H02 ckpt sha256 {str(m.get('eat_ckpt_sha256'))[:8]} != 5fa59385 / varyant {m.get('varyant')}"))
    elif m.get("varyant") != "yok":
        dur.append(("ckpt", f"{rid}: AST-P kolunda varyant {m.get('varyant')} != yok"))
    pr = d / "preds_dev.npz"
    k["olas"] = np.load(pr)["olasilik"] if pr.exists() else None
    k["hedef"] = np.load(pr)["hedef"].astype(int) if pr.exists() else None
    if k["olas"] is None:
        dur.append(("preds", f"{rid}: preds_dev.npz yok (bit-bit denetimi yapilamaz)"))
    k["acc_egri"] = (((eg or {}).get("bolumler") or {}).get("dev") or {}).get("acc")
    k["train_loss"] = m.get("egitim_kaybi_son_epoch")


# ───────────────────────── ana ─────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kok", default=str(WS_VARS))
    ap.add_argument("--sk", default=None, help="leaderboard.py dizini (vars. WS/_sk ya da proje .claude/skills/...)")
    ap.add_argument("--secenek", choices=sorted(SECENEK_KOL), default="A",
                    help="kosulan plan (kart §6; kullanici onayi A). Sonuca bakarak SECILMEZ.")
    ap.add_argument("--cikti", default="sonuclar/h06-yorum")
    a = ap.parse_args()
    kok = Path(a.kok).resolve()
    sk = Path(a.sk) if a.sk else next((p for p in (kok / "_sk", kok.parents[1] / ".claude" / "skills" / "konudan-makale" / "scripts")
                                      if (p / "leaderboard.py").exists()), kok / "_sk")
    lb = leaderboard_satirlari(kok, sk)
    lb_ids = {r["run_id"]: r for r in lb}
    H = h06_kosumlari(kok)
    dur, notlar = [], []
    kollar = SECENEK_KOL[a.secenek]
    h00_kullan = a.secenek in ("A-", "D")

    # ── Sira 0: gecerlilik (n=3 her kolda + mekanik DUR yok)
    secili, n_kol, basarisiz = {}, {}, []
    for kol in KOLLAR:
        if kol not in kollar:
            continue
        ad = KOLLAR[kol]
        tum = [k for k in H if k["varyant"] == ad]
        basarisiz += [f"{k['run_id']}(rc={k['rc']})" for k in tum if k["run_id"] not in lb_ids]
        ok = [k for k in tum if k["run_id"] in lb_ids and "val_acc_son_epoch" in lb_ids[k["run_id"]]]
        secili[kol] = {}
        for s in SEEDLER:
            ks = [k for k in ok if k["seed"] == s]
            if len(ks) > 1:
                dur.append(("cift_kayit", f"{ad} s{s}: {len(ks)} basarili kosum ({[k['run_id'] for k in ks]})"))
            if ks:
                secili[kol][s] = ks[-1]
        n_kol[ad] = len(secili[kol])
    for kol, ss in secili.items():
        for s, k in ss.items():
            mekanik(kol, k, dur)
    # tek ses16 parmak izi (H06 satirlarinin hepsi, duman dahil) + pin
    fps = sorted({str(k["m"].get("ses16_parmakizi")) for k in H if k["rc"] == 0 and k["m"]})
    if len(fps) > 1:
        dur.append(("ses16", f"H06 satirlarinda birden fazla ses16_parmakizi: {fps}"))
    if fps and any(f != SES16_PIN[:16] for f in fps):
        dur.append(("ses16", f"ses16_parmakizi {fps} != pin {SES16_PIN[:16]}"))
    # R5 bit-bit: ayni kolda iki seed; ayni seed'de iki kol
    import numpy as np
    def ayni(x, y):
        if x is None or y is None:
            return False
        if x.shape == y.shape:
            return bool(np.array_equal(x, y))
        return bool(x.shape[1:] == y.shape[1:] and np.array_equal(x[-1], y[-1]))
    for kol, ss in secili.items():
        sl = sorted(ss)
        for i, s1 in enumerate(sl):
            for s2 in sl[i + 1:]:
                if ayni(ss[s1].get("olas"), ss[s2].get("olas")):
                    dur.append(("R5", f"{KOLLAR[kol]}: s{s1} ve s{s2} bit-bit ayni"))
    kl = list(secili)
    for i, k1 in enumerate(kl):
        for k2 in kl[i + 1:]:
            for s in set(secili[k1]) & set(secili[k2]):
                if ayni(secili[k1][s].get("olas"), secili[k2][s].get("olas")):
                    dur.append(("R5", f"s{s}: {KOLLAR[k1]} ve {KOLLAR[k2]} bit-bit ayni (degisiklik devreye girmemis)"))

    # degerler (puan)
    V = {kol: {s: 100 * float(lb_ids[k["run_id"]]["val_acc_son_epoch"]) for s, k in ss.items()} for kol, ss in secili.items()}
    h00 = {}
    for s, rid in H00K4_YEDEK.items():
        dn = jy(kok / "runs" / rid / ".done") or {}
        if dn.get("rc") == 0 and "val_acc_son_epoch" in (dn.get("metrics") or {}):
            h00[s] = 100 * float(dn["metrics"]["val_acc_son_epoch"])
    if h00_kullan:
        V["a25"] = dict(h00)
        n_kol[KOLLAR["a25"] + " (yedek H00-k4)"] = len(h00)
        notlar.append("D25'in AST-P tarafi H00-k4 (farkli oturum, sox girdisi 178332ec; R3 gurultusu) — beyan edilir.")
    gerekli = set(kollar) | ({"a25"} if h00_kullan else set())
    eksik = {KOLLAR[kol]: len(V.get(kol, {})) for kol in gerekli if len(V.get(kol, {})) < 3}
    gecerli = not eksik and not dur

    sonuc = {"kart": "H06", "secenek": a.secenek, "n_kol": n_kol, "basarisiz_kosumlar": basarisiz,
             "mekanik_dur": [{"kod": c, "mesaj": msg} for c, msg in dur], "eksik_kol": eksik,
             "kosumlar": {KOLLAR[kol]: {s: k["run_id"] for s, k in ss.items()} for kol, ss in secili.items()},
             "degerler_puan": {KOLLAR.get(k, k): v for k, v in V.items()}, "notlar": notlar}
    if h00_kullan:
        sonuc["kosumlar"]["H00-k4 (yedek)"] = H00K4_YEDEK

    if not gecerli:
        sonuc["etiket"] = "(iii) YETERSIZ"
        sonuc["gerekce"] = ("Sira 0: " + (f"n<3 kol(lar): {eksik}. " if eksik else "")
                            + (f"mekanik DUR {len(dur)}: " + "; ".join(m for _, m in dur[:6]) if dur else ""))
        sonuc["cumle"] = ("Adim-esit dev kontrolu (n=3) tamamlanamadi; k=4 farkinin korunup korunmadigi bu kontrolle "
                          "ayirt edilemedi (yalniz beyan).")
        return yaz(kok, a.cikti, sonuc)

    S = SEEDLER
    a25 = [V["a25"][s] for s in S]
    e25 = [V["e25"][s] for s in S]
    aSE = [V["aSE"][s] for s in S]
    eSE = [V["eSE"][s] for s in S] if "eSE" in V else None
    d25 = [e - a_ for e, a_ in zip(e25, a25)]
    D25 = istat(d25)
    X = max(D25["ort"] - MDE3, 0.5 * D25["ort"])
    sonuc["D25"] = D25
    sonuc["X"] = X
    sonuc["G_A"] = istat([x - y for x, y in zip(aSE, a25)])
    bayrak = []
    for s, x in zip(S, aSE):
        if x >= 92.0:
            bayrak.append(f"AST-P-SE s{s} = {x:.2f} >= 92.0")
    for s, x, y in zip(S, aSE, a25):
        if x < y - 5:
            bayrak.append(f"asagi yon: AST-P-SE s{s} {x:.2f} < 25-ep {y:.2f} - 5 (cizelge/lr log denetimi)")

    if eSE is not None:  # tam dort kol (A/B/A-)
        dSE = [e - a_ for e, a_ in zip(eSE, aSE)]
        c = [x - y for x, y in zip(dSE, d25)]
        DSE, C = istat(dSE), istat(c)
        rho = DSE["ort"] / D25["ort"] if D25["ort"] >= MDE3 else None
        sonuc.update({"DSE": DSE, "C": C, "rho": rho, "G_E": istat([x - y for x, y in zip(eSE, e25)])})
        for s, x in zip(S, eSE):
            if x >= 94.9:
                bayrak.append(f"H02-SE s{s} = {x:.2f} >= 94.9")
        for s, x, y in zip(S, eSE, e25):
            if x < y - 5:
                bayrak.append(f"asagi yon: H02-SE s{s} {x:.2f} < 25-ep {y:.2f} - 5 (cizelge/lr log denetimi)")
        if DSE["ort"] > 13:
            bayrak.append(f"DSE {DSE['ort']:+.2f} > +13 (K5 R-d k4 tavani)")
        if C["ort"] >= 6:
            bayrak.append(f"C {C['ort']:+.2f} >= +6")
        if DSE["ort"] < -5:
            bayrak.append(f"asagi yon: DSE {DSE['ort']:+.2f} < -5 (cizelge/lr log denetimi)")

        def kural_3_5():
            if D25["ort"] < MDE3:
                return "CERCEVE YOK", f"Sira 2: D25 {D25['ort']:+.2f} < +3.48 (MDE3); test +8.23 ile tutarsiz -> tahlilci teshis"
            if D25["ort"] > 13:
                return "INCELE", f"Sira 2: D25 {D25['ort']:+.2f} > +13 (R-d)"
            iia = C["ort"] <= -MDE3 and C["ga"][1] < 0
            iib = rho is not None and rho <= 0.5 and all(x < 0 for x in c)
            if iia or iib:
                return "(ii) KUCULDU", ("Sira 3: " + ("(a) C <= -3.48 ve GA_ust(C) < 0" if iia else "")
                                        + (" ; " if iia and iib else "") + ("(b) rho <= 0.5 ve c_s < 0 3/3" if iib else ""))
            ii = DSE["ort"] >= X and DSE["ga"][0] >= PRATIK_MARJ and all(x > 0 for x in dSE)
            if ii:
                if C["ort"] >= MDE3 and C["ga"][0] > 0:
                    return "(i+) KORUNDU-BUYUDU", f"Sira 4 + ek kural: DSE {DSE['ort']:+.2f} >= X {X:.2f}; C {C['ort']:+.2f} >= +3.48, GA_alt(C) > 0"
                return "(i) KORUNDU", f"Sira 4: DSE {DSE['ort']:+.2f} >= X {X:.2f}, GA_alt(dSE) {DSE['ga'][0]:+.2f} >= +1.0, dSE_s > 0 3/3"
            return "(iii) BELIRSIZ", "Sira 5: ne (ii) ne (i)"
    else:  # C / D: (i*) kurali
        dalt = [e - x for e, x in zip(e25, aSE)]
        DALT = istat(dalt)
        sonuc["D_alt"] = DALT
        notlar.append("Secenek C/D: H02-SE kosulmadi -> yalniz (i*) ya da (iii); (ii) uretilemez. (i*) 'H02 adim-esitte "
                      "gerilemez' [T] varsayimina dayanir (beyan).")

        def kural_3_5():
            if D25["ort"] < MDE3:
                return "CERCEVE YOK", f"Sira 2: D25 {D25['ort']:+.2f} < +3.48"
            if D25["ort"] > 13:
                return "INCELE", f"Sira 2: D25 {D25['ort']:+.2f} > +13 (R-d)"
            if DALT["ort"] >= X and DALT["ga"][0] >= PRATIK_MARJ and all(x > 0 for x in dalt):
                return "(i*) KORUNDU (alt sinir)", f"(i*): D_alt {DALT['ort']:+.2f} >= X {X:.2f}, GA_alt {DALT['ga'][0]:+.2f} >= +1.0, 3/3 > 0"
            return "(iii) BELIRSIZ", "(i*) saglanmadi"

    sonuc["kirmizi_bayrak"] = bayrak
    etiket, gerekce = kural_3_5()
    if bayrak:
        sonuc["etiket"] = "INCELE"
        sonuc["gerekce"] = "Sira 1 kirmizi bayrak: " + "; ".join(bayrak) + " -> sizinti/veri yolu denetimi (egitim-csv ∩ fold4, src_file, onbellek imzasi, ckpt sha256)"
        sonuc["askidaki_etiket_YAZILMAZ"] = f"{etiket} ({gerekce})"
    else:
        sonuc["etiket"], sonuc["gerekce"] = etiket, gerekce
        if etiket == "INCELE":
            sonuc["askidaki_etiket_YAZILMAZ"] = "Sira 3-5 D25 > 13 nedeniyle askida"

    # betimsel (etiketi degistirmez)
    bet = []
    GA_ = sonuc["G_A"]["ort"]
    if GA_ <= 0.5:
        bet.append("G_A <= +0.5: AST-P adim-esitte iyilesmedi; yetersiz egitim aciklamasi AST-P icin zayif")
    if "G_E" in sonuc and sonuc["G_E"]["ort"] < -1.0:
        bet.append("G_E < -1.0: H02 adim-esitte geriledi")
    ikincil = {}
    for kol, ss in secili.items():
        ek = {"egitim_sure_sn": [], "mem_tepe_gib_gpu0": [], "train_loss_son": [], "ece_softmax": [], "nll_softmax": [],
              "z1_acc": [], "acc170_eksi_acc136_puan": [], "son_degerin_0.5_puan_icine_ilk_epoch": []}
        for s, k in sorted(ss.items()):
            m = k["m"]
            ek["egitim_sure_sn"].append(m.get("egitim_sure_sn"))
            ek["mem_tepe_gib_gpu0"].append(m.get("mem_tepe_gib_gpu0"))
            ek["train_loss_son"].append(k.get("train_loss"))
            if k.get("olas") is not None:
                p, h = k["olas"][-1], k["hedef"]
                q = logit_softmax(p)
                dogru = (q.argmax(1) == h)
                ek["ece_softmax"].append(ece(q.max(1), dogru))
                ek["nll_softmax"].append(float(-np.log(np.clip(q[np.arange(len(h)), h], 1e-12, None)).mean()))
                z = np.isin(h, list(Z1))
                ek["z1_acc"].append(float(dogru[z].mean()) if z.any() else None)
            acc = k.get("acc_egri")
            if acc and kol in ("aSE", "eSE") and len(acc) == 170:
                ek["acc170_eksi_acc136_puan"].append(100 * (acc[169] - acc[135]))
            if acc:
                ek["son_degerin_0.5_puan_icine_ilk_epoch"].append(
                    next(i + 1 for i, x in enumerate(acc) if abs(x - acc[-1]) <= 0.005))
        ikincil[KOLLAR[kol]] = ek
        y = ek["acc170_eksi_acc136_puan"]
        if y and sum(y) / len(y) >= 0.5:
            bet.append(f"{KOLLAR[kol]}: acc(170) - acc(136) = {sum(y)/len(y):+.2f} >= +0.5 -> adim-esit cizelge de yakinsamadi")
    sonuc["ikincil"] = ikincil
    if a.secenek in ("A", "B") and len(h00) == 3:
        sonuc["sigma_rep_puan"] = math.sqrt(sum((V["a25"][s] - h00[s]) ** 2 for s in S) / 3)
        sonuc["sigma_rep_not"] = "RMS(AST-P-25 yeni - H00-k4 eski), oturum + girdi farki dahil; betimsel, karar disi"
    sonuc["betimsel"] = bet
    sonuc["cumle"] = cumle(sonuc)
    return yaz(kok, a.cikti, sonuc)


def ga_s(x):
    return f"[{x['ga'][0]:+.2f}, {x['ga'][1]:+.2f}]"


def cumle(r):
    e = r["etiket"]
    if e.startswith("(ii)"):
        return (f"Adım-eşit çizelgeyle (850 güncelleme) yapılan test-sonrası dev kontrolünde k=4 farkı "
                f"{r['D25']['ort']:+.2f}'ten {r['DSE']['ort']:+.2f}'ye geriledi (C = {r['C']['ort']:+.2f}, %95 GA "
                f"{ga_s(r['C'])}, n=3). k=4 test farkının (+8.23, 25 epoch) bir bölümü, iki kolun da yakınsamadığı kısa "
                f"çizelgenin AST-P aleyhine işlemesinden kaynaklanır. Bu değer AST-P'nin tam veri tarifine özgüdür.")
    if e.startswith("(i+)") or e.startswith("(i) "):
        return (f"Test-sonrası dev kontrolünde, iki kol da adım-eşit çizelgeyle (850 güncelleme) eğitildiğinde k=4 farkı "
                f"{r['DSE']['ort']:+.2f} puan kaldı (25-epoch farkının %{100 * r['rho']:.0f}'si; n=3). k=4 kazancı kısa "
                f"çizelge artefaktı olarak açıklanamaz.")
    if e.startswith("(i*)"):
        return (f"Test-sonrası dev kontrolünde AST-P adım-eşit çizelgeyle (850 güncelleme) eğitildiğinde H02'nin 25-epoch "
                f"değeri ile farkı {r['D_alt']['ort']:+.2f} puan kaldı (alt sınır; H02'nin adım-eşitte gerilemediği "
                f"varsayımıyla; n=3).")
    if e.startswith("(iii) BELIRSIZ"):
        if "DSE" in r:
            return (f"Adım-eşit dev kontrolü (n=3) k=4 farkının korunup korunmadığını ayırt edemedi (DSE = "
                    f"{r['DSE']['ort']:+.2f}, C = {r['C']['ort']:+.2f}, %95 GA {ga_s(r['C'])}).")
        return "Adım-eşit dev kontrolü (n=3) k=4 farkının korunup korunmadığını ayırt edemedi."
    if e == "CERCEVE YOK":
        return f"Dev'de 25-epoch k=4 farkı (D25 = {r['D25']['ort']:+.2f}) MDE₃'ün altında; kontrol çerçevesi kurulamadı (yalnız beyan)."
    if e == "INCELE":
        return "İNCELE: denetim bitene kadar etiket ve cümle yazılmaz."
    return r.get("cumle", "")


def yaz(kok, cikti, r):
    p = Path(cikti)
    p = p if p.is_absolute() else kok / p
    p.parent.mkdir(parents=True, exist_ok=True)

    def temiz(o):
        if isinstance(o, float) and (math.isinf(o) or math.isnan(o)):
            return str(o)
        if isinstance(o, dict):
            return {k: temiz(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [temiz(v) for v in o]
        return o
    p.with_suffix(".json").write_text(json.dumps(temiz(r), ensure_ascii=False, indent=1), encoding="utf-8")
    L = [f"# H06 yorum (scripts/h06_yorum.py, on-kayitli) — **{r['etiket']}**", "",
         f"- Secenek: {r['secenek']} · n/kol: {r['n_kol']}", f"- Gerekce: {r.get('gerekce')}"]
    if r.get("askidaki_etiket_YAZILMAZ"):
        L.append(f"- Askidaki etiket (denetim bitene kadar YAZILMAZ): {r['askidaki_etiket_YAZILMAZ']}")
    for ad in ("D25", "DSE", "C", "G_A", "G_E", "D_alt"):
        if ad in r and isinstance(r[ad], dict):
            x = r[ad]
            L.append(f"- {ad} = {x['ort']:+.2f} (sd {x['sd']:.2f}, t {x['t'] if x['t'] is None else round(x['t'], 2)}, "
                     f"p {x['p'] if x['p'] is None else round(x['p'], 4)}, %95 GA {ga_s(x)}; seed {[round(v, 2) for v in x['degerler']]})")
    if "X" in r:
        L.append(f"- X = {r['X']:.2f} · rho = {r.get('rho')}")
    if r.get("mekanik_dur"):
        L.append(f"- Mekanik DUR: " + "; ".join(d["mesaj"] for d in r["mekanik_dur"]))
    if r.get("kirmizi_bayrak"):
        L.append(f"- Kirmizi bayrak: {r['kirmizi_bayrak']}")
    if r.get("betimsel"):
        L.append(f"- Betimsel: {r['betimsel']}")
    if "sigma_rep_puan" in r:
        L.append(f"- sigma_rep = {r['sigma_rep_puan']:.2f} puan (betimsel)")
    L += ["", f"**Makale cumlesi (kart §5 sablonu):** {r.get('cumle')}", "",
          "*D1: Bu kontrol K5 test kilidi acildiktan sonra tasarlandi; test seti bu kararda goruldu. K5 tablosu ve +8.23 degismez.*"]
    p.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"yazildi: {p.with_suffix('.json')}, {p.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

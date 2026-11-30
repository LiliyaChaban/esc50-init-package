#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
cizelge_kontrol.py — kart H06 [D] dogrulamasi; YEREL CPU, egitim yok, Kaggle saati disinda. OLCUM DEGIL.

1) Pinli rakip/ast/src/traintest.py (sha256 = ast_baslat.py TRAINTEST_SHA256_LF) icinde:
   - MultiStepLR milestones ifadesi = list(range(args.lrscheduler_start, 1000, args.lrscheduler_step)),
     gamma = args.lrscheduler_decay (kartin varsayimi);
   - epoch dongusunde result[epoch-1, :] (lr sutunu dahil) scheduler.step()'ten ONCE yazilir -> result.csv 'lr'
     sutunu = epoch e'nin egitiminde kullanilan lr;
   - aktif (yorum disi) tek scheduler.step() cagrisi; warmup yalniz args.warmup True ise (tarif: False).
   run.py: --lrscheduler_start/--lrscheduler_step type=int; egitim DataLoader'inda drop_last yok -> adim/epoch =
   ceil(N/48); N = lowres_k4_s{0,1,2}_dev.csv satir sayisi.
2) traintest.py'deki MultiStepLR satiri KAYNAKTAN alinip (ayni ifade, eval) gercek torch zamanlayicisiyla, traintest'in
   dongu sirasiyla (lr kaydi -> adim/epoch kadar optimizer.step -> scheduler.step) iki cizelge uretilir:
   SE (170, 34, 7) ve 25-ep (25, 5, 1). Kart beklentileri sinanir: bozunma 20; lr(ep35) = 8.5e-6; lr(ep170) =
   3.876e-7 (+-%1); toplam adim 850 / 125; lr-integrali ~360 / ~52 adim-birimi (tam veri 355).
3) 170 epoch'luk lr dizisi basilir ve cizelge_kontrol.json'a yazilir.
  env/.venv/Scripts/python.exe varyantlar/h06_adim_esit/cizelge_kontrol.py
Cikis: 0 tum kontroller tamam · 1 kartin varsayimi TUTMUYOR (DUR; sefe rapor) · 2 girdi yok.
"""
import csv
import hashlib
import json
import math
import re
import sys
import types
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BURASI = Path(__file__).resolve().parent
WS = BURASI.parents[1]
SRC = WS / "rakip" / "ast" / "src"
AYAR = json.loads((BURASI / "ayar.json").read_text(encoding="utf-8"))


def main():
    import torch
    tt, rp = SRC / "traintest.py", SRC / "run.py"
    if not tt.exists() or not rp.exists():
        print(f"HATA: rakip kodu yok ({SRC})"); return 2
    kontrol = {}
    metin = tt.read_bytes().replace(b"\r\n", b"\n")
    pin = re.search(r'TRAINTEST_SHA256_LF\s*=\s*"([0-9a-f]{64})"',
                    (WS / "scripts" / "ast_baslat.py").read_text(encoding="utf-8")).group(1)
    kontrol["traintest_sha256_pin"] = hashlib.sha256(metin).hexdigest() == pin
    src = metin.decode("utf-8")
    satirlar = src.split("\n")
    aktif = [(i + 1, s) for i, s in enumerate(satirlar) if not s.strip().startswith("#")]
    ms = [(n, s) for n, s in aktif if "MultiStepLR(" in s]
    kontrol["multisteplr_tek_aktif_satir"] = len(ms) == 1
    ms_no, ms_satir = ms[0]
    beklenen_ifade = "list(range(args.lrscheduler_start, 1000, args.lrscheduler_step))"
    kontrol["milestones_range_start_1000_step"] = beklenen_ifade in ms_satir.replace(" ", "").replace(
        "list(range(args.lrscheduler_start,1000,args.lrscheduler_step))", beklenen_ifade)
    kontrol["gamma_lrscheduler_decay"] = "gamma=args.lrscheduler_decay" in ms_satir.replace(" ", "")
    adimlar = [n for n, s in aktif if s.strip() == "scheduler.step()"]
    kontrol["scheduler_step_tek_cagri"] = len(adimlar) == 1
    res_no = [n for n, s in aktif if "result[epoch-1, :]" in s and "optimizer.param_groups[0]['lr']" in s]
    kontrol["lr_sutunu_scheduler_step_oncesi"] = bool(res_no) and all(n < adimlar[0] for n in res_no)
    kontrol["warmup_yalniz_args_warmup"] = any("warmup == True" in s for _, s in aktif)
    rp_src = rp.read_text(encoding="utf-8")
    kontrol["run_py_start_step_int"] = bool(re.search(r'"--lrscheduler_start", type=int', rp_src)) and \
        bool(re.search(r'"--lrscheduler_step", type=int', rp_src))
    egitim_loader = re.findall(r"train_loader = torch\.utils\.data\.DataLoader\((.*?)\)\n", rp_src, flags=re.S)
    kontrol["run_py_drop_last_yok"] = bool(egitim_loader) and all("drop_last" not in x for x in egitim_loader)
    n_klip = {}
    for s in (0, 1, 2):
        with open(WS / "data" / "splits" / f"lowres_k4_s{s}_dev.csv", encoding="utf-8") as f:
            n_klip[s] = sum(1 for _ in csv.DictReader(f))
    adim_ep = {s: math.ceil(n / 48) for s, n in n_klip.items()}
    kontrol["k4_adim_per_epoch_5"] = set(adim_ep.values()) == {AYAR["beklenen"]["adim_per_epoch_k4"]}

    # 2) zamanlayiciyi traintest.py'deki ifadeyle kur ve traintest dongu sirasiyla yuru
    ifade = ms_satir.split("=", 1)[1].strip()  # torch.optim.lr_scheduler.MultiStepLR(optimizer, ..., gamma=...)

    def cizelge(E, bas, adim, decay=0.85, lr=1e-5, adim_per_epoch=5):
        p = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.Adam([p], lr, weight_decay=5e-7, betas=(0.95, 0.999))  # traintest.py ile ayni
        args = types.SimpleNamespace(lrscheduler_start=bas, lrscheduler_step=adim, lrscheduler_decay=decay)
        scheduler = eval(ifade, {"torch": torch}, {"optimizer": optimizer, "args": args})  # noqa: S307 (pinli kaynak)
        lrs, toplam_adim = [], 0
        for _ in range(1, E + 1):
            lrs.append(optimizer.param_groups[0]["lr"])  # result[epoch-1, 9]: scheduler.step()'ten once
            for _ in range(adim_per_epoch):
                optimizer.zero_grad(); (p * 0).sum().backward(); optimizer.step(); toplam_adim += 1
            scheduler.step()
        return lrs, toplam_adim

    lr_se, adim_se = cizelge(170, 34, 7)
    lr_25, adim_25 = cizelge(25, 5, 1)
    tol = AYAR["beklenen"]["lr_toleransi_goreli"]
    yakin = lambda x, y: abs(x - y) <= tol * abs(y)  # noqa: E731
    boz = lambda L: sum(1 for a, b in zip(L, L[1:]) if b < a * (1 - 1e-9))  # noqa: E731
    integral = lambda L: 5 * sum(x / 1e-5 for x in L)  # noqa: E731  (adim-birimi: adim x lr/lr0)
    kontrol["SE_bozunma_20"] = boz(lr_se) == 20
    kontrol["SE_lr_ep35_8.5e-6"] = yakin(lr_se[34], AYAR["beklenen"]["lr_ep35_SE"])
    kontrol["SE_lr_ep34_tam_lr"] = lr_se[33] == 1e-5
    kontrol["SE_lr_ep170_3.876e-7"] = yakin(lr_se[169], AYAR["beklenen"]["lr_son_epoch"])
    kontrol["SE_toplam_adim_850"] = adim_se == AYAR["beklenen"]["adim_toplam_SE"]
    kontrol["SE_lr_integrali_360"] = abs(integral(lr_se) - 360) < 1.0
    kontrol["25_bozunma_20"] = boz(lr_25) == 20
    kontrol["25_lr_ep25_3.876e-7"] = yakin(lr_25[24], AYAR["beklenen"]["lr_son_epoch"])
    kontrol["25_toplam_adim_125"] = adim_25 == AYAR["beklenen"]["adim_toplam_25"]
    kontrol["25_lr_integrali_52"] = abs(integral(lr_25) - 52.2) < 0.5
    tam_veri_integral = 34 * sum(x / 1e-5 for x in lr_25)  # 1600 klip / 48 = 34 adim/epoch
    kontrol["tam_veri_lr_integrali_355"] = abs(tam_veri_integral - 355) < 1.0
    milestones = [b for b in range(34, 1000, 7) if b <= 169]
    ozet = {"traintest_satir": ms_no, "traintest_ifade": ms_satir.strip(), "scheduler_step_satir": adimlar,
            "lr_sutunu_satir": res_no, "milestone_SE_etkin": milestones, "milestone_SE_sayisi": len(milestones),
            "lr_ep34": lr_se[33], "lr_ep35": lr_se[34], "lr_ep170": lr_se[169], "lr_ep25_25ep": lr_25[24],
            "adim_SE": adim_se, "adim_25": adim_25, "lr_integrali_SE": round(integral(lr_se), 2),
            "lr_integrali_25": round(integral(lr_25), 2), "lr_integrali_tam_veri": round(tam_veri_integral, 2),
            "k4_klip": n_klip, "adim_per_epoch": adim_ep, "torch": torch.__version__}
    print("170 epoch lr dizisi (SE; epoch: lr):")
    for i in range(0, 170, 10):
        print("  " + "  ".join(f"{e + 1:>3}:{lr_se[e]:.4e}" for e in range(i, min(i + 10, 170))))
    print(json.dumps(ozet, ensure_ascii=False, indent=1))
    for k, v in kontrol.items():
        print(f"  [{'OK' if v else 'TUTMUYOR'}] {k}")
    tamam = all(kontrol.values())
    (BURASI / "cizelge_kontrol.json").write_text(json.dumps(
        {"tamam": tamam, "kontrol": kontrol, "ozet": ozet, "lr_SE": lr_se, "lr_25": lr_25}, ensure_ascii=False,
        indent=1), encoding="utf-8")
    print("SONUC:", "TUM KONTROLLER TAMAM (kartin cizelge varsayimi tutuyor)" if tamam
          else "KARTIN VARSAYIMI TUTMUYOR -> DUR, sefe rapor")
    return 0 if tamam else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
donuk_knn.py — kart H04 'Donuk-kNN tanisi' (yerel CPU, BETIMSEL, karar degistirmez; Kaggle disi).
Iki ckpt'in (H02: EAT AS-2M SSL+denetimli; H04: EAT AS-2M SSL-only) DONUK kodlayicisinin CLS gommeleriyle
data/splits/lowres_k8_s0_dev.csv'nin 400 EGITIM klibinde (fold1-3) birini-disarida-birak 1-NN dogrulugu (kosinus).
Fold4 (ic-val) ve fold5 (kilitli test) KULLANILMAZ (betik bunu assert eder).
On-uc: AST dataloader'i ile ayni fbank (ckpt_hazirla.fbank: htk, hanning, 128 mel, 10 ms, dither 0, 512 kare),
normalizasyon -4.268/4.569 (iki ckpt icin ayni; kart H04). Ses: yerel audio_16k (torchaudio resample; Kaggle'da sox).
Ek (betimsel): ortalama-havuzlu yama gommeleriyle ayni olcum.
  python varyantlar/h04_eat_ssl_init/donuk_knn.py      -> donuk_knn.json
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BURASI = Path(__file__).resolve().parent
WS = BURASI.parents[1]
sys.path.insert(0, str(BURASI))
sys.path.insert(1, str(WS / "varyantlar" / "h02_eat_init"))
import ckpt_hazirla as C  # noqa: E402  (H04)
import importlib.util  # noqa: E402

_s = importlib.util.spec_from_file_location("h02_hazirla", WS / "varyantlar" / "h02_eat_init" / "ckpt_hazirla.py")
H02H = importlib.util.module_from_spec(_s); _s.loader.exec_module(H02H)  # fbank() (AST dataloader esi)
A = C.A


def klipler():
    satir = list(csv.DictReader(open(WS / "data" / "splits" / "lowres_k8_s0_dev.csv", encoding="utf-8")))
    dev = {r["filename"]: r for r in csv.DictReader(open(WS / "data" / "splits" / "dev_split.csv", encoding="utf-8"))}
    assert len(satir) == 400 and all(dev[r["filename"]]["rol"] == "egitim" for r in satir), "yalniz egitim klipleri"
    assert all(int(dev[r["filename"]]["fold"]) in (1, 2, 3) for r in satir), "fold4/fold5 yok"
    return sorted(satir, key=lambda r: r["filename"])


def gommeler(ckpt, X):
    m, _ = A.eat_yukle("pretrain", ckpt, {})
    m.eval()
    cls, ort = [], []
    with torch.no_grad():
        for i in range(0, len(X), 16):
            z = m.encode(X[i:i + 16].unsqueeze(1))
            cls.append(z[:, 0]); ort.append(z[:, 1:].mean(1))
    return torch.cat(cls), torch.cat(ort)


def loo_1nn(E, y):
    E = torch.nn.functional.normalize(E.float(), dim=1)
    S = E @ E.T
    S.fill_diagonal_(-2.0)
    return float((y[S.argmax(1)] == y).float().mean())


def main():
    t0 = time.time()
    veri = Path(os.environ.get("ESC50_VERI_KOK") or (WS / "data")) / "ESC-50-master" / "audio_16k"
    K = klipler()
    X = torch.stack([H02H.fbank(veri / r["filename"], 512, *A.EAT_NORM) for r in K])  # [400,512,128]
    y = torch.tensor([int(r["target"]) for r in K])
    sonuc = {"klip": len(K), "sinif": int(y.unique().numel()), "split": "lowres_k8_s0_dev.csv (egitim, fold1-3)",
             "normalizasyon": list(A.EAT_NORM), "girdi_mom": [round(float(X.mean()), 4), round(float(X.std()), 4)],
             "ses": json.loads((veri / ".hazir.json").read_text(encoding="utf-8")).get("arac") if (veri / ".hazir.json").exists() else None}
    for ad, ck in (("H02_ssl_denetimli", C.h02_ckpt_yol()), ("H04_ssl_only", C.hedef_yol())):
        c, o = gommeler(ck, X)
        sonuc[ad] = {"ckpt": ck.parent.name[:8], "loo_1nn_cls": round(loo_1nn(c, y), 4),
                     "loo_1nn_ort_havuz": round(loo_1nn(o, y), 4),
                     "cls_norm_ort": round(float(c.norm(dim=1).mean()), 3)}
        print(f"[donuk_knn] {ad}: {sonuc[ad]}", flush=True)
    sonuc["fark_cls_puan_H04_eksi_H02"] = round(100 * (sonuc["H04_ssl_only"]["loo_1nn_cls"] - sonuc["H02_ssl_denetimli"]["loo_1nn_cls"]), 2)
    sonuc["sans"] = 0.02
    sonuc["sure_sn"] = round(time.time() - t0, 1)
    sonuc["okuma_kurali_kart"] = ("donuk-kNN(SSL) >= donuk-kNN(H02) - 5 puan iken ince ayarli D <= -MDE5 ise 'temsil zayif'tan cok "
                                  "'tarif kisa' yonunde kanit; (C) ile birlikte raporlanir, karar degistirmez")
    (BURASI / "donuk_knn.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[donuk_knn] {json.dumps(sonuc, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

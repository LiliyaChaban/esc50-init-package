#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_epoch_egri.py — Madde 5: epoch egrisi figur verisi (k x kol, 5-fold ortalama TEST dogrulugu, epoch 1-25,
3 seed ortalamasi ve seed min-maks; train_loss bilgi amacli).
(makale icin sonradan eklendi — deney-gelistirici, 2026-10-08; teklif §6)

ONKAYIT_DISI_KESIF. Bu egriler TEST egrisidir; secimde KULLANILMADI. Birincil metrik son epoch'tur (25.).
Egrinin tepesi (test_acc_ast_protokol) test-secimlidir (K5-final §4.4) — yalniz literatur kiyasi / replikasyon icin.
Kaynak egriler.json'dur (progress.json yalniz son anlik goruntu; manifest B9).

P kapisi (rc=3), her biri <=1e-9:
  - egriler.json acc[epoch] == preds_fold{F}.npz argmax(olasilik[epoch]) dogrulugu (25 x 5 x 18)
  - acc[-1] (fold) == metrics test_acc_son_epoch_fold{F};  5-fold ort epoch 25 == test_acc_son_epoch
  - egri tepesi (np.argmax, ilk maksimum) +1 == test_acc_ast_protokol_epoch; deger == test_acc_ast_protokol
  - k x kol tepe degerlerinin seed ortalamasi == k5-analiz.json k.<k>.<kol>.ast_protokol_ort
  - her fold 25 epoch (s0 kosumlarinda fold 1 on-ucustan devralindi -> varligi ayrica sayilir)

Calistirma (WS kokunden):  PYTHONIOENCODING=utf-8 python scripts/k5_epoch_egri.py
Cikti: sonuclar/k5-epoch-egri.csv (150 satir), sonuclar/k5-epoch-egri.json
"""
from pathlib import Path

import numpy as np

import k5_ortak as O

BETIK = Path(__file__).resolve()
ONKAYIT = "ONKAYIT_DISI_KESIF"
E = 25


def main():
    G = O.Girdiler()
    K = O.kosumlar(G)
    rapor, M = O.uzlasma(G, K)
    ihl = rapor["ihlaller"]
    an = O.oku_json(O.WS / "sonuclar/k5-analiz.json")
    egri, kayip, eksik, onbellek = {}, {}, [], {}
    for key, run in K.items():
        e = G.json(O.WS / "runs" / run / "egriler.json")["bolumler"]
        m = M[key]
        A, L = [], []
        for F in O.FOLDLAR:
            b = e.get(f"fold{F}")
            if b is None or len(b.get("acc", [])) != E or len(b.get("train_loss", [])) != E:
                eksik.append(f"{run} fold{F}")
                continue
            a = np.array(b["acc"], float)
            A.append(a)
            L.append(np.array(b["train_loss"], float))
            z = np.load(G.ekle(O.WS / "runs" / run / f"preds_fold{F}.npz"))
            acc_npz = (z["olasilik"].argmax(-1) == z["hedef"].astype(int)[None, :]).mean(1)
            rapor["kontrol_sayisi"] += E + 1
            if np.max(np.abs(acc_npz - a)) > O.TOL:
                ihl.append(f"{run} fold{F}: egriler acc != npz (maks fark {np.max(np.abs(acc_npz - a))})")
            if abs(a[-1] - float(m[f"test_acc_son_epoch_fold{F}"])) > O.TOL:
                ihl.append(f"{run} fold{F}: acc[-1] != metrics fold")
        if len(A) != 5:
            continue
        ort = np.mean(A, axis=0)
        egri[key], kayip[key] = ort, np.mean(L, axis=0)
        onbellek[run] = m.get("onbellekten_fold")
        tepe = int(np.argmax(ort))
        rapor["kontrol_sayisi"] += 3
        if abs(ort[-1] - float(m["test_acc_son_epoch"])) > O.TOL:
            ihl.append(f"{run}: epoch25 ort {ort[-1]} != test_acc_son_epoch")
        if tepe + 1 != int(m["test_acc_ast_protokol_epoch"]):
            ihl.append(f"{run}: tepe epoch {tepe + 1} != test_acc_ast_protokol_epoch {m['test_acc_ast_protokol_epoch']}")
        if abs(ort[tepe] - float(m["test_acc_ast_protokol"])) > O.TOL:
            ihl.append(f"{run}: tepe {ort[tepe]} != test_acc_ast_protokol {m['test_acc_ast_protokol']}")
    if eksik:
        ihl.append(f"eksik/kisa egri: {eksik}")
    J = {}
    for k in O.KLAR:
        J[str(k)] = {}
        for kol in O.KOLLAR:
            tepe_d = [float(egri[(kol, k, s)].max()) for s in O.SEEDLER]
            rapor["kontrol_sayisi"] += 1
            if abs(np.mean(tepe_d) - float(an["k"][str(k)][kol]["ast_protokol_ort"])) > O.TOL:
                ihl.append(f"k{k} {kol}: tepe ort != k5-analiz ast_protokol_ort")
            ort_egri = np.mean([egri[(kol, k, s)] for s in O.SEEDLER], axis=0)
            son = ort_egri[-1]
            J[str(k)][kol] = {
                "tepe_epoch_seed": [int(np.argmax(egri[(kol, k, s)])) + 1 for s in O.SEEDLER],
                "tepe_eksi_son_puan_seed": [100 * (float(egri[(kol, k, s)].max()) - float(egri[(kol, k, s)][-1]))
                                            for s in O.SEEDLER],
                "son_degerin_0p5_puan_icine_ilk_epoch_ort_egri": int(np.argmax(np.abs(ort_egri - son) <= 0.005)) + 1,
                "acc_ort_epoch_5_10_15_20_25": [float(ort_egri[i - 1]) for i in (5, 10, 15, 20, 25)]}
    rapor["eksik_fold"] = eksik
    rapor["gecti"] = not ihl
    O.kapi_veya_dur(rapor)

    kaynak_b = f"{BETIK.name}@{O.sha(BETIK)[:8]}"
    rows = []
    for k in O.KLAR:
        for kol in O.KOLLAR:
            for ep in range(E):
                v = [float(egri[(kol, k, s)][ep]) for s in O.SEEDLER]
                tl = float(np.mean([kayip[(kol, k, s)][ep] for s in O.SEEDLER]))
                rows.append([k, kol, ep + 1, *[O.yuv(x) for x in v], O.yuv(np.mean(v)), O.yuv(min(v)), O.yuv(max(v)),
                             O.yuv(tl), ONKAYIT, kaynak_b])
    h = O.yaz_csv("sonuclar/k5-epoch-egri.csv",
                  ["k", "kol", "epoch", "acc_s0", "acc_s1", "acc_s2", "acc_ort", "acc_min", "acc_maks", "train_loss_ort",
                   "onkayit_durumu", "kaynak"], rows)
    out = O.damga(BETIK, G, ONKAYIT, csv="sonuclar/k5-epoch-egri.csv", csv_sha256=h, satir_sayisi=len(rows),
                  **{"not": ("test egrisi; secimde kullanilmadi, birincil metrik son epoch (25.). Tepe (test_acc_ast_protokol) "
                             "test-secimlidir. Sekil basligi icin: 'test curves; not used for model selection'.")},
                  acc_tanim="epoch basina 5 resmi test fold'unun ortalamasi (egriler.json bolumler.fold{F}.acc); seed ort/min/maks",
                  train_loss_tanim="epoch basina 5 fold ortalama egitim kaybi (bilgi amacli)",
                  onbellekten_fold=onbellek, uzlasma=rapor, k=J)
    O.yaz_json("sonuclar/k5-epoch-egri.json", out)
    for k in O.KLAR:
        for kol in O.KOLLAR:
            j = J[str(k)][kol]
            print(f"k{k} {kol}: tepe epoch {j['tepe_epoch_seed']} tepe-son puan "
                  f"{[round(x, 2) for x in j['tepe_eksi_son_puan_seed']]} | 0.5p icine ilk epoch "
                  f"{j['son_degerin_0p5_puan_icine_ilk_epoch_ort_egri']} | ep5..25 "
                  f"{[round(x, 4) for x in j['acc_ort_epoch_5_10_15_20_25']]}")
    print(f"yazildi: sonuclar/k5-epoch-egri.csv ({len(rows)} satir), sonuclar/k5-epoch-egri.json")


if __name__ == "__main__":
    main()

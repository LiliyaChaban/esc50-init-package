#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
esdegerlik_kapisi.py — kart H01'in ON-KAYITLI esdegerlik kapisi (CPU, saniyeler):
  yamali (--varyant h01_softce) + mixup=0, k=8 s0, 2 epoch  <->  H00 k=8 s0 duman (2 epoch, yamasiz)
  GECER: epoch 1 ve 2 train_loss goreli farki <= 1e-3  VE  val_acc farki <= 2 klip (0.5 puan; iki epoch'ta da).
Tutmazsa rc=4 -> kosum.py damgasi rc=4 -> beklenti_kontrol 'mekanik' IHLAL -> kuyruk DURUR (kart: "Tutmazsa DUR").

Kuyruk satiri (asama 1, iki duman satirindan SONRA):
  python varyantlar/h01_mixup05_softce/esdegerlik_kapisi.py --kuyruk tur1 --ref-varyant H00-k8_duman \
      --var-varyant H01-esdeg_duman --cikti {RUN_DIR}/metrics.json
Yerel/elle:  ... --ref-run <run_dir> --var-run <run_dir> --cikti X/metrics.json
Cikis: 0 GECTI · 4 KAPI TUTMADI · 2 girdi hatasi (kosum yok / kosullar eslesmiyor)
"""
import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[2]
ESIK_GORELI = 1e-3
ESIK_KLIP = 2


def run_bul(kuyruk, varyant):
    aday = []
    for d in (WS / "runs").glob("*/"):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cj, dj = json.loads(c.read_text(encoding="utf-8")), json.loads(dn.read_text(encoding="utf-8"))
        if cj.get("kuyruk") == kuyruk and cj.get("varyant") == varyant and dj.get("rc") == 0:
            aday.append(d)
    if not aday:
        raise SystemExit(f"HATA: kuyruk {kuyruk} icinde rc=0 '{varyant}' kosumu yok")
    return sorted(aday)[-1]


def oku(d: Path):
    e = json.loads((d / "egriler.json").read_text(encoding="utf-8"))["bolumler"]["dev"]
    k = json.loads((d / "kosum_bilgi.json").read_text(encoding="utf-8"))
    n_val = len(json.loads((d / "datafiles" / "esc_eval_data_dev.json").read_text(encoding="utf-8"))["data"]) \
        if (d / "datafiles" / "esc_eval_data_dev.json").exists() else 400
    return e, k, n_val


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kuyruk"); ap.add_argument("--ref-varyant"); ap.add_argument("--var-varyant")
    ap.add_argument("--ref-run"); ap.add_argument("--var-run")
    ap.add_argument("--cikti", required=True)
    a = ap.parse_args()
    try:
        ref = Path(a.ref_run) if a.ref_run else run_bul(a.kuyruk, a.ref_varyant)
        var = Path(a.var_run) if a.var_run else run_bul(a.kuyruk, a.var_varyant)
        er, kr, nr = oku(ref)
        ev, kv, nv = oku(var)
    except (SystemExit, OSError, KeyError, json.JSONDecodeError) as e:
        print(f"HATA: {e}")
        return 2
    # kosullar: ayni alt kume/tohum/epoch/tarif; ref yamasiz, var yamali; ikisinde de mixup=0
    sorun = []
    if kr.get("varyant"):
        sorun.append(f"ref varyantli ({kr.get('varyant')})")
    if kv.get("varyant") != "h01_softce":
        sorun.append(f"var varyanti {kv.get('varyant')} != h01_softce")
    for anahtar in ("mixup",):
        if float(kr["tarif"][anahtar]) != 0 or float(kv["tarif"][anahtar]) != 0:
            sorun.append(f"{anahtar} != 0")
    tr, tv = dict(kr["tarif"]), dict(kv["tarif"])
    if tr != tv:
        sorun.append(f"tarif farkli: { {k: (tr.get(k), tv.get(k)) for k in set(tr) | set(tv) if tr.get(k) != tv.get(k)} }")
    if kr["tohum"] != kv["tohum"]:
        sorun.append(f"tohum farkli {kr['tohum']} / {kv['tohum']}")
    if len(er["train_loss"]) != len(ev["train_loss"]) or nr != nv:
        sorun.append("epoch/degerlendirme sayisi farkli")
    if sorun:
        print("HATA (kosullar):", "; ".join(sorun))
        return 2
    goreli = [abs(a_ - b_) / max(abs(a_), 1e-12) for a_, b_ in zip(er["train_loss"], ev["train_loss"])]
    klip = [round(abs(a_ - b_) * nr) for a_, b_ in zip(er["acc"], ev["acc"])]
    gecti = max(goreli) <= ESIK_GORELI and max(klip) <= ESIK_KLIP
    M = {"esdeg_gecti": int(gecti), "esdeg_train_loss_goreli_fark_maks": max(goreli),
         "esdeg_val_klip_fark_maks": max(klip), "esdeg_epoch_sayisi": len(goreli),
         "esdeg_esik_goreli": ESIK_GORELI, "esdeg_esik_klip": ESIK_KLIP,
         "egitim_sure_sn": 0.0, "param_sayisi": 0, "cihaz": "cpu (kapı betiği; eğitim yok)",
         "ref_run": ref.name, "var_run": var.name}
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    Path(a.cikti).write_text(json.dumps(M, ensure_ascii=False, indent=2), encoding="utf-8")
    for i, (g, k) in enumerate(zip(goreli, klip), 1):
        print(f"epoch {i}: train_loss ref {er['train_loss'][i-1]:.6f} var {ev['train_loss'][i-1]:.6f} "
              f"goreli fark {g:.2e} | val_acc ref {er['acc'][i-1]:.4f} var {ev['acc'][i-1]:.4f} ({k} klip)")
    print(("GECTI" if gecti else "KAPI TUTMADI -> DUR (kart H01)") +
          f": goreli maks {max(goreli):.2e} (esik {ESIK_GORELI}), klip maks {max(klip)} (esik {ESIK_KLIP})")
    return 0 if gecti else 4


if __name__ == "__main__":
    sys.exit(main())

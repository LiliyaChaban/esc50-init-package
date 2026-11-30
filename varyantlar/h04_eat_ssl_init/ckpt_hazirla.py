#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ckpt_hazirla.py — H04: EAT-base SSL-only (AS-2M, epoch 30, ince ayarsiz) agirligini PINLI revizyondan indirir,
sha256'yi pine karsi dogrular, H02'nin pinli kodu + adaptoru ile anahtar eslemesi raporu cikarir.
Mantik H02'nin ckpt_hazirla.py'si ile ayni; farklar: KAYNAK = bu dizindeki KAYNAK.json, kayit
env/eat_ssl_ckpt_kaynak.json, SIKI kabul (kart H04 'Mekanik DUR'):
  sha256 == pin · ckpt_anahtar_sayisi == 150 · yuklenen_tensor == 150 · eksik == [] · artan == []
  (AS basi yok; EMA/ogretmen/dekoder anahtari = DUR) · tensor parmak izi != H02 ckpt'i (428c07c1...).
Ek (rapor, karar degil): H02 ckpt'i yerelde varsa ortak tensorlerde goreli fark ||a-b||/||b|| (medyan/min/maks;
sifir farkli tensorlerin adlari), konum gommesi sin-cos farki.

  python varyantlar/h04_eat_ssl_init/ckpt_hazirla.py
Hedef dosya: $EAT_SSL_CKPT veya WS/data/hf_cache/eat/<rev>/model.safetensors. Cikis: 0 hazir · 2 DUR.
"""
import json
import os
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
BURASI = Path(__file__).resolve().parent
WS = BURASI.parents[1]
H02_DIZIN = WS / "varyantlar" / "h02_eat_init"
sys.path.insert(0, str(H02_DIZIN))
import eat_adaptor as A  # noqa: E402  (H02'nin pinli adaptoru, DEGISMEZ)

KAYNAK = json.loads((BURASI / "KAYNAK.json").read_text(encoding="utf-8"))
REV = KAYNAK["hf_rev"]
KAYIT = WS / "env" / "eat_ssl_ckpt_kaynak.json"
H02_KAYIT = WS / "env" / "eat_ckpt_kaynak.json"


def hedef_yol():
    e = os.environ.get("EAT_SSL_CKPT")
    return Path(e) if e else WS / "data" / "hf_cache" / "eat" / REV / KAYNAK["dosya"]


def h02_ckpt_yol():
    e = os.environ.get("EAT_CKPT")
    if e:
        return Path(e)
    k = A.KAYNAK
    return WS / "data" / "hf_cache" / "eat" / k["hf_rev"] / k["agirlik"]["dosya"]


def indir(url, hedef: Path):
    hedef.parent.mkdir(parents=True, exist_ok=True)
    tmp = hedef.with_name(hedef.name + ".indiriliyor")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (k4-deney-yurutucu)"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 22)
            if not b:
                break
            f.write(b)
    os.replace(tmp, hedef)
    print(f"[eat_ssl] indirildi {hedef.stat().st_size/1e6:.1f} MB, {time.time()-t0:.0f}s")


def hazirla():
    y = hedef_yol()
    if not (y.exists() and y.stat().st_size == KAYNAK["boyut"]):
        print(f"[eat_ssl] indiriliyor: {KAYNAK['url']}")
        indir(KAYNAK["url"], y)
    sha = A.sha256_dosya(y)
    if sha != KAYNAK["sha256"]:
        y.unlink(missing_ok=True)
        raise SystemExit(f"H04 MEKANIK DUR: SSL ckpt sha256 {sha} != pin {KAYNAK['sha256']} (silindi)")
    return y, sha


def goreli_fark(sd_ssl, h02_yol):
    import torch
    if not h02_yol.exists():
        return {"yapildi": False, "neden": f"H02 ckpt yok: {h02_yol}"}
    sd_h02 = A.ckpt_oku(h02_yol)
    ortak = sorted(set(sd_ssl) & set(sd_h02))
    fark = {}
    for k in ortak:
        a, b = sd_ssl[k].float(), sd_h02[k].float()
        if a.shape != b.shape:
            fark[k] = None
            continue
        fark[k] = float((a - b).norm() / b.norm().clamp_min(1e-12))
    v = sorted(x for x in fark.values() if x is not None)
    return {"yapildi": True, "ortak_tensor": len(ortak), "sekil_farkli": [k for k, x in fark.items() if x is None],
            "yalniz_h02de": sorted(set(sd_h02) - set(sd_ssl)), "yalniz_sslde": sorted(set(sd_ssl) - set(sd_h02)),
            "medyan": v[len(v) // 2] if v else None, "min": v[0] if v else None, "maks": v[-1] if v else None,
            "sifir_fark": [k for k, x in fark.items() if x == 0.0],
            "en_kucuk5": sorted(((x, k) for k, x in fark.items() if x is not None))[:5],
            "en_buyuk5": sorted(((x, k) for k, x in fark.items() if x is not None))[-5:]}


def main():
    try:
        y, sha = hazirla()
        kod = A.kod_dogrula()
        for ad, s in KAYNAK["kullanilan_kod_sha256"].items():
            if kod.get(ad) != s:
                raise SystemExit(f"H04 MEKANIK DUR: kod sha256 {ad} {kod.get(ad)} != {s}")
        sd = A.ckpt_oku(y)
        parmak = A.tensor_parmakizi(sd)
        rap = {}
        m = A.EATSiniflandirici(50, y, input_fdim=128, input_tdim=512, rapor=rap)
        del m
    except (RuntimeError, OSError) as e:
        print(f"H04 MEKANIK DUR: {e}")
        return 2
    except SystemExit as e:
        print(str(e))
        return 2
    B = KAYNAK["beklenen"]
    h02_parmak = B["h02_tensor_parmakizi_DEGIL"]
    if H02_KAYIT.exists():
        h02_parmak_kayit = json.loads(H02_KAYIT.read_text(encoding="utf-8")).get("tensor_parmakizi")
        if h02_parmak_kayit and h02_parmak_kayit != h02_parmak:
            print(f"UYARI: env/eat_ckpt_kaynak.json parmak izi {h02_parmak_kayit[:16]} != KAYNAK {h02_parmak[:16]}")
    dur = []
    if rap.get("ckpt_anahtar_sayisi") != B["ckpt_anahtar_sayisi"]:
        dur.append(f"ckpt_anahtar_sayisi {rap.get('ckpt_anahtar_sayisi')} != {B['ckpt_anahtar_sayisi']}")
    if rap.get("yuklenen_tensor") != B["yuklenen_tensor"]:
        dur.append(f"yuklenen_tensor {rap.get('yuklenen_tensor')} != {B['yuklenen_tensor']}")
    if rap.get("eksik"):
        dur.append(f"eksik {rap['eksik']}")
    if rap.get("artan"):
        dur.append(f"artan {rap['artan']} (SSL ckpt'de AS basi/EMA/ogretmen/dekoder anahtari beklenmez)")
    if parmak == h02_parmak:
        dur.append("tensor parmak izi = H02 ckpt'i (yanlis dosya)")
    kayit = {"hf_repo": KAYNAK["hf_repo"], "hf_rev": REV, "url": KAYNAK["url"], "dosya": str(y),
             "dosya_sha256": sha, "sha256_pin_esit": True, "boyut_bayt": y.stat().st_size,
             "tensor_parmakizi": parmak, "tensor_sayisi": len(sd),
             "param_ckpt_toplam": int(sum(v.numel() for v in sd.values())),
             "h02_tensor_parmakizi": h02_parmak, "parmakizi_h02den_farkli": parmak != h02_parmak,
             "kod_sha256": kod, "yukleme_raporu_adaptor": rap,
             "goreli_fark_h02_ckpt": goreli_fark(sd, h02_ckpt_yol()),
             "normalizasyon": {"mean": A.EAT_NORM[0], "std": A.EAT_NORM[1], "formul": "(x-mean)/(2*std)"},
             "mekanik_dur": dur, "zaman": datetime.now().isoformat(timespec="seconds")}
    KAYIT.parent.mkdir(parents=True, exist_ok=True)
    KAYIT.write_text(json.dumps(kayit, ensure_ascii=False, indent=2), encoding="utf-8")
    g = kayit["goreli_fark_h02_ckpt"]
    print(f"[eat_ssl] {y} sha256 {sha[:16]}… parmak izi {parmak[:16]}… (H02 {h02_parmak[:16]}…) anahtar "
          f"{rap.get('ckpt_anahtar_sayisi')} yuklenen {rap.get('yuklenen_tensor')} eksik {rap.get('eksik')} artan "
          f"{rap.get('artan')} | goreli fark vs H02: medyan {g.get('medyan')} min {g.get('min')} maks {g.get('maks')} "
          f"sifir {g.get('sifir_fark')} -> {KAYIT}")
    if dur:
        print(f"H04 MEKANIK DUR: {dur}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

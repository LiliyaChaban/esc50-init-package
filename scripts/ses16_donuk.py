#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ses16_donuk.py — K5 finali: 16 kHz girdinin BIR KEZ uretilip DONDURULMASI ve her kosumda dogrulanmasi
(kullanici karari 2026-10-06; tahlil-tur2 §5 R3: sox dither -> oturumlar arasi 16 kHz farki).

Paket bicimi (audio16k_frozen.zip, ZIP_STORED, sabit zaman damgasi):
  MANIFEST_audio16k.json      {"n":2000, "parmakizi":<toplam>, "dosyalar":{ad: sha256}, "arac":"sox", ...}
  audio_16k/<ad>.wav x 2000
Toplam parmak izi = rakip_kos.hazirla_16k ile AYNI formul: sha256( sum_{ad sirali} ad + sha256hex(dosya) )
-> kosum_bilgi.json 'audio_16k.parmakizi' alani onceki oturumlarla ayni anlamdadir.

  python scripts/ses16_donuk.py dondur --kaynak /tmp/esc50_veri/ESC-50-master/audio_16k --zip /kaggle/working/audio16k_frozen.zip
  python scripts/ses16_donuk.py ac     --zip X.zip --hedef /tmp/esc50_donuk            # zip -> dizin (+ dogrulama)
  python scripts/ses16_donuk.py dogrula --dizin /tmp/esc50_donuk [--pin env/ses16_donuk_pin.json]
  python scripts/ses16_donuk.py bul    --kok /kaggle/input                              # dondurulmus paketi ara
Cikis: 0 tamam · 2 girdi yok · 4 DOGRULAMA BASARISIZ (parmak izi / dosya / pin tutmadi -> DUR)
"""
import argparse
import hashlib
import json
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

MANIFEST = "MANIFEST_audio16k.json"
SES_DIZIN = "audio_16k"
ZIP_ADI = "audio16k_frozen.zip"
SABIT_ZAMAN = (2026, 10, 6, 0, 0, 0)


def sha256_bayt(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_dosya(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def toplam_parmakizi(dosya_sha: dict) -> str:
    """rakip_kos.hazirla_16k ile ayni: ad sirasiyla ad + sha256hex."""
    h = hashlib.sha256()
    for ad in sorted(dosya_sha):
        h.update(ad.encode()); h.update(dosya_sha[ad].encode())
    return h.hexdigest()


def dondur(kaynak: Path, zip_yol: Path, meta=None):
    """kaynak/*.wav (2000) -> zip (MANIFEST + audio_16k/). Donus: manifest sozlugu."""
    wavlar = sorted(kaynak.glob("*.wav"))
    if len(wavlar) != 2000:
        raise SystemExit(f"HATA: {kaynak} altinda 2000 wav bekleniyordu, {len(wavlar)} var")
    t0 = time.time()
    dosya_sha = {w.name: sha256_dosya(w) for w in wavlar}
    man = {"n": len(dosya_sha), "parmakizi": toplam_parmakizi(dosya_sha),
           "formul": "sha256(sum_{ad sirali} ad + sha256hex(dosya)) — rakip_kos.hazirla_16k ile ayni",
           "uretim": datetime.now().isoformat(timespec="seconds"), "kaynak_dizin": str(kaynak),
           **(meta or {}), "dosyalar": dosya_sha}
    zip_yol.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_yol.with_name(zip_yol.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        zi = zipfile.ZipInfo(MANIFEST, SABIT_ZAMAN)
        z.writestr(zi, json.dumps(man, ensure_ascii=False, indent=1, sort_keys=True))
        for w in wavlar:
            zi = zipfile.ZipInfo(f"{SES_DIZIN}/{w.name}", SABIT_ZAMAN)
            z.writestr(zi, w.read_bytes())
    tmp.replace(zip_yol)
    man["zip_sha256"] = sha256_dosya(zip_yol)
    man["zip_boyut"] = zip_yol.stat().st_size
    man["dondurma_sn"] = round(time.time() - t0, 1)
    print(f"[ses16] donduruldu: {zip_yol} ({man['zip_boyut']/1e6:.1f} MB) parmakizi {man['parmakizi'][:16]} "
          f"zip_sha256 {man['zip_sha256'][:16]} ({man['dondurma_sn']} s)")
    return man


def ac(zip_yol: Path, hedef: Path):
    """zip -> hedef/ (MANIFEST + audio_16k/). Var olan hedef silinmez; ustune yazilir."""
    hedef.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_yol) as z:
        adlar = z.namelist()
        if MANIFEST not in adlar:
            raise SystemExit(f"HATA: {zip_yol} icinde {MANIFEST} yok (dondurulmus paket degil)")
        z.extractall(hedef)
    return hedef


def bul(kok: Path):
    """kok altinda dondurulmus paketi ara: once acilmis dizin (MANIFEST + audio_16k/), sonra zip.
    Donus: ('dir', yol) | ('zip', yol) | (None, None)."""
    for m in sorted(kok.rglob(MANIFEST)):
        if (m.parent / SES_DIZIN).is_dir():
            return "dir", m.parent
    for z in sorted(kok.rglob(ZIP_ADI)):
        return "zip", z
    return None, None


def dogrula(dizin: Path, pin=None, sessiz=False):
    """Her dosyanin sha256'si manifestle, toplam parmak izi manifestle (ve verilirse pin ile) ayni mi.
    Donus: (tamam: bool, bilgi: dict). pin: {'parmakizi': ...} sozlugu veya parmak izi dizgesi."""
    mp = dizin / MANIFEST
    sd = dizin / SES_DIZIN
    bilgi = {"dizin": str(dizin), "hatalar": []}
    if not mp.exists() or not sd.is_dir():
        bilgi["hatalar"].append(f"{MANIFEST} veya {SES_DIZIN}/ yok: {dizin}")
        return False, bilgi
    man = json.loads(mp.read_text(encoding="utf-8"))
    wavlar = sorted(sd.glob("*.wav"))
    gercek = {w.name: sha256_dosya(w) for w in wavlar}
    beklenen = man.get("dosyalar") or {}
    eksik = sorted(set(beklenen) - set(gercek))
    fazla = sorted(set(gercek) - set(beklenen))
    farkli = sorted(a for a in set(beklenen) & set(gercek) if beklenen[a] != gercek[a])
    fp = toplam_parmakizi(gercek)
    bilgi.update({"n": len(gercek), "parmakizi": fp, "manifest_parmakizi": man.get("parmakizi"),
                  "arac": man.get("arac"), "surum": man.get("surum"), "uretim": man.get("uretim"),
                  "manifest_sha256": sha256_bayt(mp.read_bytes()), "eksik": len(eksik), "fazla": len(fazla),
                  "farkli": len(farkli)})
    if len(gercek) != 2000 or man.get("n") != 2000:
        bilgi["hatalar"].append(f"dosya sayisi {len(gercek)} / manifest {man.get('n')} != 2000")
    if eksik or fazla or farkli:
        bilgi["hatalar"].append(f"dosya uyusmazligi: eksik {eksik[:3]} fazla {fazla[:3]} farkli {farkli[:3]}")
    if fp != man.get("parmakizi"):
        bilgi["hatalar"].append(f"toplam parmak izi {fp[:16]} != manifest {str(man.get('parmakizi'))[:16]}")
    if pin is not None:
        pfp = pin.get("parmakizi") if isinstance(pin, dict) else str(pin)
        bilgi["pin_parmakizi"] = pfp
        if pfp != fp:
            bilgi["hatalar"].append(f"PIN tutmadi: {fp[:16]} != pin {str(pfp)[:16]}")
    tamam = not bilgi["hatalar"]
    if not sessiz:
        print(f"[ses16] dogrulama {'TAMAM' if tamam else 'BASARISIZ'}: {dizin} n={len(gercek)} "
              f"parmakizi {fp[:16]}" + ("" if tamam else f" HATALAR: {bilgi['hatalar']}"))
    return tamam, bilgi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="k", required=True)
    d = sp.add_parser("dondur"); d.add_argument("--kaynak", required=True); d.add_argument("--zip", required=True)
    d.add_argument("--meta", default=None, help="manifeste eklenecek JSON dosyasi (arac/surum vb.)")
    o = sp.add_parser("ac"); o.add_argument("--zip", required=True); o.add_argument("--hedef", required=True)
    g = sp.add_parser("dogrula"); g.add_argument("--dizin", required=True); g.add_argument("--pin", default=None)
    b = sp.add_parser("bul"); b.add_argument("--kok", required=True)
    a = ap.parse_args()
    if a.k == "dondur":
        meta = json.loads(Path(a.meta).read_text(encoding="utf-8")) if a.meta else None
        dondur(Path(a.kaynak), Path(a.zip), meta)
        return 0
    if a.k == "ac":
        h = ac(Path(a.zip), Path(a.hedef))
        return 0 if dogrula(h)[0] else 4
    if a.k == "dogrula":
        pin = json.loads(Path(a.pin).read_text(encoding="utf-8")) if a.pin else None
        return 0 if dogrula(Path(a.dizin), pin)[0] else 4
    tur, yol = bul(Path(a.kok))
    print(json.dumps({"tur": tur, "yol": str(yol) if yol else None}))
    return 0 if tur else 2


if __name__ == "__main__":
    sys.exit(main())

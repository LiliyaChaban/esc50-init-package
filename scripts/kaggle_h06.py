#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
kaggle_h06.py — H06 (test sonrasi tanisal, adim-esit; hipotezler/H06.md) Kaggle 2xT4 defterinin adimlari
(colab/h06_kaggle.ipynb). Kurulum adimlari kaggle_k5.py'den AYNEN alinir (ortam, AST ckpt, dondurulmus 16 kHz Dataset +
PIN, EAT ckpt). WS kokunden calistirilir.

  python scripts/kaggle_h06.py onkayit        # hipotezler/ONKAYIT-H06.sha256 hash'leri tutuyor mu (tutmazsa 76: KOSUM YOK)
  python scripts/kaggle_h06.py ortam|eat|paketle   # = kaggle_k5.py ortam|eat|paketle
  python scripts/kaggle_h06.py veri           # = kaggle_k5.py veri B (Dataset 'esc50-audio16k-frozen' -> PIN dogrulamasi)
  python scripts/kaggle_h06.py plan h06       # satir kestirimleri ve T_max'a gore sigma tablosu (kosum yok)
  python scripts/kaggle_h06.py kos h06        # _sk/kuyruk.py kos h06 --kademeli (duman -> kapi -> on-ucus -> kapi -> tam)

Butce kesmesi (kart H06 'Oldurme kurali'): "onaylanan tavan T_max asilacaksa (gecen sure + 1.2 x satir kestirimi > T_max)
yeni satir baslamaz". Uygulama: K3_SON_TARIH = min(oturum + 11.4 sa, oturum + T_max); her satir rakip_kos.py'ye
--tahmini-fold-dk <kart §6 olculmus kestirimi> --son-tarih-pay 1.2 verir -> satir basinda kalan < 1.2 x kestirim ise
rc=75 (ertelendi, egitim yok). Satirlar kartin oncelik sirasinda (en alttaki ilk duser). Ortam: H06_T_MAX_SA (zorunlu;
kullanici onayli tavan, saat), H06_OTURUM_BASLANGIC (unix sn; defter hucre 0).
Devam: h06 daha once baslatilmissa (baslat/done var) otomatik devam YOK (rc 3) — tek oturum tasarimi; sef + kullanici
karariyla H06_DEVAM_ONAY=1 verilirse yalniz rc!=0/kosulmamis asama>=2 satirlari birebir 'h06-devam<i>' olarak kosar.
Cikis: kuyruk.py rc (0 tamam · 1 bazi satirlar basarisiz/ertelendi · 3 asama kapisi IHLAL) · 75 baslatilmadi (sure) ·
76 on kosul (ONKAYIT / girdi / T_max yok) · 77 zaten tamam.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[1]
SK = WS / "_sk"
sys.path.insert(0, str(WS / "scripts"))
import kaggle_k5 as K5  # noqa: E402

ONKAYIT = WS / "hipotezler" / "ONKAYIT-H06.sha256"


def onkayit():
    if not ONKAYIT.exists():
        print(f"[kaggle_h06] DUR: {ONKAYIT.relative_to(WS).as_posix()} yok (on-kayit yapilmamis) -> kosum yok")
        return 76
    hata, n = [], 0
    for s in ONKAYIT.read_text(encoding="utf-8").splitlines():
        s = s.strip()
        if not s or s.startswith("#"):
            continue
        h, _, ad = s.partition(" ")
        ad = ad.strip().lstrip("*")
        f = WS / ad
        if not f.exists():
            hata.append(f"{ad} yok")
            continue
        g = hashlib.sha256(f.read_bytes()).hexdigest()
        n += 1
        if g != h:
            hata.append(f"{ad}: {g[:12]} != on-kayit {h[:12]}")
    if hata or not n:
        print(f"[kaggle_h06] DUR: ONKAYIT-H06 tutmuyor -> {hata or 'bos'}")
        return 76
    print(f"[kaggle_h06] ONKAYIT-H06 TAMAM ({n} dosya)")
    return 0


def _satirlar(ad):
    return [json.loads(x) for x in (WS / "kuyruk" / f"{ad}.jsonl").read_text(encoding="utf-8").splitlines()
            if x.strip() and not x.startswith("#")]


def satir_dk(j):
    k = j["komut"]
    return float(k[k.index("--tahmini-fold-dk") + 1]) + 0.5 if "--tahmini-fold-dk" in k else 10.0


def plan(ad):
    t_max = os.environ.get("H06_T_MAX_SA")
    bas = float(os.environ.get("H06_OTURUM_BASLANGIC") or time.time())
    gecen = (time.time() - bas) / 60
    print(f"[kaggle_h06] plan {ad}: gecen {gecen:.0f} dk; T_max {t_max} sa")
    t = gecen
    for i, j in enumerate(_satirlar(ad), 1):
        k = satir_dk(j) - 0.5
        sigar = t_max is None or t + 1.2 * k <= float(t_max) * 60
        print(f"  {i:>2} a{j.get('asama')} {j['varyant']:<22} s{j['seed']}  kestirim {k:5.1f} dk  baslangic ~{t:5.0f} dk  "
              f"{'sigar' if sigar else 'KESILIR (T_max)'}")
        if sigar:
            t += satir_dk(j)
    print(f"  tahmini bitis ~{t:.0f} dk ({t/60:.2f} sa)")
    return 0


def _kos(ad, kademeli):
    rc = K5.sh([sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "kos", ad] + (["--kademeli"] if kademeli else []))
    print(f"[kaggle_h06] kuyruk {ad} rc={rc} — 0 tamam · 1 bazi satirlar basarisiz/ertelendi (75 = T_max/sure kesmesi) "
          f"· 3 asama kapisi IHLAL (rapor sonuclar/beklenti-{ad}-asama<k>.md)")
    return rc


def kos(ad):
    for uz in (".jsonl", ".beklenti.json"):
        if not (WS / "kuyruk" / f"{ad}{uz}").exists():
            print(f"[kaggle_h06] HATA: kuyruk/{ad}{uz} yok -> ws_kod.zip eski surum"); return 76
    if onkayit() != 0:
        return 76
    if not os.environ.get("H06_T_MAX_SA"):
        print("[kaggle_h06] DUR: H06_T_MAX_SA (kullanici onayli butce tavani, saat) verilmedi"); return 76
    if not (K5.DONUK / K5.S.MANIFEST).exists() or not K5.KAYIT.exists():
        print(f"[kaggle_h06] {ad} BASLATILMADI: dondurulmus 16 kHz hazir/dogrulanmis degil -> 'veri' adimi"); return 76
    os.environ.setdefault("ESC50_VERI_KOK", "/tmp/esc50_veri")
    os.environ["ESC50_SES16_DONUK"] = str(K5.DONUK)
    os.environ["ESC50_SES16_PIN"] = str(K5.PIN)  # K5 oturum A pini (b9956353...); tutmazsa her satir rc=2
    bas = float(os.environ.get("H06_OTURUM_BASLANGIC") or time.time())
    son_12sa = float(os.environ.get("K3_SON_TARIH") or (bas + 11.4 * 3600))
    t_max_son = bas + float(os.environ["H06_T_MAX_SA"]) * 3600
    os.environ["K3_SON_TARIH"] = str(min(son_12sa, t_max_son))
    kalan = (float(os.environ["K3_SON_TARIH"]) - time.time()) / 60
    print(f"[kaggle_h06] son tarih = min(oturum+11.4 sa, oturum+T_max {os.environ['H06_T_MAX_SA']} sa) -> kalan {kalan:.0f} dk")
    plan(ad)
    if kalan < 30:
        print(f"[kaggle_h06] {ad} BASLATILMADI: kalan {kalan:.0f} dk < 30 dk"); return 75
    done = WS / "runs" / "kuyruklar" / f"{ad}.KUYRUK.done"
    baslat = WS / "runs" / "kuyruklar" / f"{ad}.baslat.json"
    if not done.exists() and not baslat.exists():
        return _kos(ad, True)
    if os.environ.get("H06_DEVAM_ONAY") != "1":
        print(f"[kaggle_h06] {ad} daha once baslatilmis (baslat/done var). Otomatik devam YOK (tek oturum tasarimi) -> "
              f"cikti sefe; devam yalniz sef + kullanici karariyla H06_DEVAM_ONAY=1")
        return 3
    tamam = set()
    for d in (WS / "runs").glob("*/"):
        c, dn = d / "config.json", d / ".done"
        if c.exists() and dn.exists():
            cj, dj = json.loads(c.read_text(encoding="utf-8")), json.loads(dn.read_text(encoding="utf-8"))
            if str(cj.get("kuyruk") or "").startswith(ad) and dj.get("rc") == 0:
                tamam.add((cj.get("varyant"), str(cj.get("seed"))))
    kalan_s = [j for j in _satirlar(ad) if int(j.get("asama", 3)) >= 2 and (j["varyant"], str(j["seed"])) not in tamam]
    if not kalan_s:
        print(f"[kaggle_h06] {ad}: asama>=2 satirlarinin hepsi basarili"); return 77
    i = 1
    while (WS / "kuyruk" / f"{ad}-devam{i}.jsonl").exists():
        i += 1
    yeni = f"{ad}-devam{i}"
    with open(WS / "kuyruk" / f"{yeni}.jsonl", "w", encoding="utf-8") as f:
        for j in kalan_s:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    (WS / "kuyruk" / f"{yeni}.beklenti.json").write_bytes((WS / "kuyruk" / f"{ad}.beklenti.json").read_bytes())
    print(f"[kaggle_h06] DEVAM (onayli): {len(kalan_s)} satir birebir -> {yeni} (kademesiz)")
    return _kos(yeni, False)


def main():
    k = sys.argv[1] if len(sys.argv) > 1 else ""
    if k in ("kos", "plan") and len(sys.argv) == 3:
        return {"kos": kos, "plan": plan}[k](sys.argv[2])
    if k == "veri" and len(sys.argv) == 2:
        return K5.veri("B")
    if k == "onkayit" and len(sys.argv) == 2:
        return onkayit()
    if k in ("ortam", "eat", "paketle") and len(sys.argv) == 2:
        return {"ortam": K5.ortam, "eat": K5.eat, "paketle": K5.paketle}[k]() or 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())

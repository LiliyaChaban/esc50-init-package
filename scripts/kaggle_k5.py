#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
kaggle_k5.py — K5 FINAL Kaggle (2xT4) defterlerinin adimlari (colab/k5_final_A_kaggle.ipynb, k5_final_B_kaggle.ipynb).
On-kayit: hipotezler/K5-final.md (+ ONKAYIT-K5.sha256). Mantik burada; defter hucreleri yalniz bunu cagirir.
WS kokunden calistirilir. Kurulum adimlari kaggle_k3.py'den aynen alinir.

  python scripts/kaggle_k5.py ortam              # = kaggle_k3.py ortam (2 GPU assert, timm 0.4.5, sox, ortam raporu)
  python scripts/kaggle_k5.py veri A|B           # A: ESC-50 (hash dogrulamali) + AST ckpt + sox 16 kHz -> DONDUR
                                                 #    (/kaggle/working/audio16k_frozen.zip) -> zip'ten /tmp/esc50_donuk'e ac
                                                 #    -> dogrula. Onceki A ciktisi/dataset bagliysa YENIDEN URETMEZ, onu kullanir.
                                                 # B: AST ckpt + Kaggle Dataset 'esc50-audio16k-frozen' -> /tmp/esc50_donuk
                                                 #    -> PIN (env/ses16_donuk_pin.json) ile dogrula; tutmazsa DUR (rc=4).
  python scripts/kaggle_k5.py eat                # H02 agirligi (HF @60d61e8b + sha256) + saglik
  python scripts/kaggle_k5.py kos <kuyruk>       # _sk/kuyruk.py kos <kuyruk> --kademeli (+ devam deseni, sure korumasi)
  python scripts/kaggle_k5.py paketle            # kosum.py durum + $K5_CIKTI_ZIP (runs/, onbellek/, sonuclar/, kuyruk/, env/kaggle/)
  python scripts/kaggle_k5.py pinle              # YEREL (A oturumundan sonra): env/kaggle/ses16_donuk.json -> env/ses16_donuk_pin.json
                                                 #   (A kosumlarinin parmak izi ayni mi denetlenir) -> sonra ws_kod_paketle.py

Ortam: ESC50_SES16_DONUK (vars. /tmp/esc50_donuk), ESC50_SES16_PIN (A: env/kaggle/ses16_donuk.json; B: env/ses16_donuk_pin.json),
K3_SON_TARIH (oturum baslangici + 11.4 sa), ESC50_VERI_KOK (vars. /tmp/esc50_veri), K5_CIKTI_ZIP.
kos devam deseni (kaggle_k3 ile ayni ilke; ayni kuyruk adi yeniden kosulmaz):
  * KUYRUK.done yok, baslat yok          -> <ad> --kademeli
  * baslat var, done yok (oturum oldu)    -> <ad>-r<i>: ayni satirlar + AYNI on-kayitli beklenti (bayt bayt), --kademeli
  * done var, asama 1/2'de DURMUS         -> rc 3 (sef teshis eder; yeni kuyruk sefin isi)
  * done var, asama 3 eksik satir var     -> <ad>-devam<i>: yalniz basarisiz/kosulmamis asama-3 satirlari (birebir),
                                             kademesiz (kapilar <ad>'da gecildi); tamamlanan fold'lar onbellekten
  * hepsi tamam                           -> 77
Sure: kalan oturum < 30 dk ise baslatilmaz (75). Kosum ici koruma: rakip_kos.py fold baslamadan sureyi denetler (rc=75).
Cikis kodu: kuyruk.py'nin rc'si (0 tamam, 1 bazi kosumlar basarisiz/ertelendi, 3 asama kapisi IHLAL) · 4 ses16 DUR ·
75 baslatilmadi (sure) · 76 baslatilmadi (on kosul) · 77 zaten tamam.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[1]
SK = WS / "_sk"
sys.path.insert(0, str(WS / "scripts"))
import ses16_donuk as S  # noqa: E402

GIRDI = Path(os.environ.get("K5_GIRDI_KOK", "/kaggle/input"))
CALISMA = Path(os.environ.get("K5_CALISMA_KOK", "/kaggle/working"))
DONUK = Path(os.environ.get("ESC50_SES16_DONUK", "/tmp/esc50_donuk"))
KAYIT = WS / "env" / "kaggle" / "ses16_donuk.json"
PIN = WS / "env" / "ses16_donuk_pin.json"

# Satir basina tahmini sure (dk): olculmus fold sureleri (tahlil-tur1 §4, tahlil-tur2 §7.4; dev ile ayni boyut:
# egitim 50k klip, degerlendirme 400) + ~0.5 dk kosum basi. EAT k4/k16 kestirim (AST k-oranlariyla).
FOLD_DK = {("AST-P", 4): 6.4, ("AST-P", 8): 8.3, ("AST-P", 16): 12.1,
           ("H02", 4): 3.7, ("H02", 8): 4.8, ("H02", 16): 7.0}


def satir_dk(varyant):
    kol = "H02" if varyant.startswith("H02") else "AST-P"
    k = int(varyant.split("-k")[1].split("-")[0])
    if "duman" in varyant:
        return 1.5
    f = FOLD_DK[(kol, k)]
    return f + 0.5 if "onucus" in varyant else 5 * f + 0.5


def sh(cmd):
    print("$ " + (cmd if isinstance(cmd, str) else " ".join(map(str, cmd))), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), cwd=str(WS)).returncode


def atomik_json(yol: Path, veri):
    yol.parent.mkdir(parents=True, exist_ok=True)
    t = yol.with_name(yol.name + ".tmp")
    t.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(t, yol)


def ortam():
    import kaggle_k3
    return kaggle_k3.ortam() or 0


# ───────────────────────── ses16 (dondurma / dogrulama) ─────────────────────────
def _malzemele(tur, yol):
    """Bulunan paketi DONUK dizinine koy (zip -> ac; dizin -> kopya). Var olan DONUK silinir."""
    if DONUK.exists():
        shutil.rmtree(DONUK)
    if tur == "zip":
        S.ac(Path(yol), DONUK)
    else:
        DONUK.mkdir(parents=True)
        shutil.copy2(Path(yol) / S.MANIFEST, DONUK / S.MANIFEST)
        shutil.copytree(Path(yol) / S.SES_DIZIN, DONUK / S.SES_DIZIN)


def _kaydet(bilgi, kaynak, oturum, ek=None):
    rec = {"oturum": oturum, "kaynak": kaynak, "zaman": datetime.now().isoformat(timespec="seconds"),
           "zaman_unix": time.time(), "dizin": str(DONUK), "dogrulandi": True, "parmakizi": bilgi["parmakizi"],
           "n": bilgi["n"], "arac": bilgi.get("arac"), "surum": bilgi.get("surum"), "uretim": bilgi.get("uretim"),
           "manifest_sha256": bilgi["manifest_sha256"], "pin_parmakizi": bilgi.get("pin_parmakizi"), **(ek or {})}
    atomik_json(KAYIT, rec)
    print(f"[kaggle_k5] ses16 kaydi -> {KAYIT.relative_to(WS).as_posix()}: parmakizi {rec['parmakizi'][:16]} ({kaynak})")
    return rec


def ses16(oturum):
    tur, yol = S.bul(GIRDI) if GIRDI.exists() else (None, None)
    if oturum == "B":
        if not PIN.exists():
            print(f"[kaggle_k5] DUR: {PIN.relative_to(WS).as_posix()} yok. A oturumundan sonra yerelde "
                  f"'python scripts/kaggle_k5.py pinle' + ws_kod_paketle.py, Dataset'i guncelle (KAGGLE-TALIMAT.md)")
            return 4
        if tur is None:
            print("[kaggle_k5] DUR: dondurulmus paket bulunamadi (Input'a Dataset 'esc50-audio16k-frozen' ekle)")
            return 4
        pin = json.loads(PIN.read_text(encoding="utf-8"))
        print(f"[kaggle_k5] B: paket {tur} {yol} -> {DONUK}; pin {pin['parmakizi'][:16]}")
        _malzemele(tur, yol)
        ok, bilgi = S.dogrula(DONUK, pin)
        if not ok:
            print(f"[kaggle_k5] DUR: dondurulmus girdi PIN ile tutmadi -> HICBIR KOSUM BASLAMAZ. {bilgi['hatalar']}")
            return 4
        _kaydet(bilgi, f"dataset:{yol}", "B")
        return 0
    # ── A
    if tur is not None:  # devam oturumu: onceki ciktinin zip'i ya da dataset -> YENIDEN URETME
        onceki = json.loads(KAYIT.read_text(encoding="utf-8")) if KAYIT.exists() else None
        pin = json.loads(PIN.read_text(encoding="utf-8")) if PIN.exists() else onceki
        if pin is None:
            print("[kaggle_k5] DUR: dondurulmus paket bagli ama hangi oturumun urettigine dair kayit/pin yok "
                  "(A devam oturumunda onceki ciktinin runs_k5A.zip'i de eklenmeli)")
            return 4
        print(f"[kaggle_k5] A (devam): mevcut dondurulmus paket kullaniliyor {tur} {yol}; pin {pin['parmakizi'][:16]}")
        _malzemele(tur, yol)
        ok, bilgi = S.dogrula(DONUK, pin)
        if not ok:
            print(f"[kaggle_k5] DUR: paket kayitla tutmadi: {bilgi['hatalar']}")
            return 4
        _kaydet(bilgi, f"onceki:{yol}", "A-devam", {"zip_sha256": (onceki or {}).get("zip_sha256")})
        return 0
    vk = Path(os.environ.get("ESC50_VERI_KOK", "/tmp/esc50_veri"))
    kaynak = vk / "ESC-50-master" / "audio_16k"
    isaret = kaynak / ".hazir.json"
    if not isaret.exists():
        print(f"[kaggle_k5] DUR: {isaret} yok (once 'veri A' ESC-50 + sox adimi)")
        return 4
    h = json.loads(isaret.read_text(encoding="utf-8"))
    if h.get("arac") != "sox":
        print(f"[kaggle_k5] DUR: 16 kHz araci {h.get('arac')} (sox bekleniyordu: resmi prep_esc50.py yolu)")
        return 4
    meta = {"arac": "sox", "surum": h.get("surum"), "komut": h.get("komut"), "sox_parmakizi": h.get("parmakizi"),
            "oturum": "K5-A", "esc50_manifest": "env/kaggle/data_manifest_kaggle.json"}
    zip_yol = CALISMA / S.ZIP_ADI
    man = S.dondur(kaynak, zip_yol, meta)
    if man["parmakizi"] != h.get("parmakizi"):
        print(f"[kaggle_k5] DUR: dondurma parmak izi {man['parmakizi'][:16]} != sox isareti {str(h.get('parmakizi'))[:16]}")
        return 4
    _malzemele("zip", zip_yol)  # A oturumu da KENDI urettigi zip'ten okur (iki oturumun girdisi bit-bit ayni)
    ok, bilgi = S.dogrula(DONUK, {"parmakizi": man["parmakizi"]})
    if not ok:
        print(f"[kaggle_k5] DUR: zip'ten acilan paket dogrulanamadi: {bilgi['hatalar']}")
        return 4
    _kaydet(bilgi, f"uretildi:{zip_yol}", "A", {"zip_sha256": man["zip_sha256"], "zip_boyut": man["zip_boyut"],
                                                "dondurma_sn": man["dondurma_sn"]})
    (CALISMA / "audio16k_frozen.parmakizi.txt").write_text(
        f"parmakizi {man['parmakizi']}\nzip_sha256 {man['zip_sha256']}\n", encoding="utf-8")
    return 0


def veri(oturum):
    if oturum not in ("A", "B"):
        print("kullanim: veri A|B"); return 2
    if oturum == "A" and not (S.bul(GIRDI)[0] if GIRDI.exists() else None):
        import kaggle_k3
        os.environ.pop("ESC50_SES16_DONUK", None)  # --sadece-hazirla sox yolunu kossun (paket henuz yok)
        kaggle_k3.veri()  # ESC-50 hash dogrulamali + AST ckpt + sox 16 kHz (rakip_kos --sadece-hazirla); hata -> SystemExit
    elif sh([sys.executable, "scripts/ast_ckpt_hazirla.py"]) != 0:
        print("[kaggle_k5] HATA: AudioSet checkpoint hazirlanamadi"); return 2
    return ses16(oturum)


def eat():
    rc = sh([sys.executable, "-X", "utf8", "varyantlar/h02_eat_init/ckpt_hazirla.py", "--saglik"])
    if rc != 0:
        print("[kaggle_k5] UYARI: EAT agirligi hazirlanamadi -> H02 dumani rc!=0 -> kuyruk asama 1 kapisinda DURUR")
    return rc


# ───────────────────────── kos (devam deseni) ─────────────────────────
def _done(ad):
    p = WS / "runs" / "kuyruklar" / f"{ad}.KUYRUK.done"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _satirlar(ad):
    return [json.loads(x) for x in (WS / "kuyruk" / f"{ad}.jsonl").read_text(encoding="utf-8").splitlines()
            if x.strip() and not x.startswith("#")]


def _basarili(onek):
    """onek ile baslayan kuyruklarin rc=0 asama-3 kosumlari -> {(varyant, seed)}."""
    out = set()
    for d in (WS / "runs").glob("*/"):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cj, dj = json.loads(c.read_text(encoding="utf-8")), json.loads(dn.read_text(encoding="utf-8"))
        ku = str(cj.get("kuyruk") or "")
        if (ku == onek or ku.startswith(onek + "-")) and int(cj.get("asama", 3)) == 3 and dj.get("rc") == 0:
            out.add((cj.get("varyant"), str(cj.get("seed"))))
    return out


def _yeni_ad(onek):
    i = 1
    while (WS / "kuyruk" / f"{onek}{i}.jsonl").exists():
        i += 1
    return f"{onek}{i}"


def _kos(ad, kademeli, tahmin_dk):
    kalan_dk = (float(os.environ["K3_SON_TARIH"]) - time.time()) / 60
    print(f"[kaggle_k5] kuyruk {ad}: tahmini {tahmin_dk:.0f} dk, kalan oturum {kalan_dk:.0f} dk"
          + (" (UYARI: kalan < tahmin; fold sonlari onbellege yazilir, kalan satirlar rc=75 -> devam oturumu)"
             if kalan_dk < tahmin_dk else ""))
    if kalan_dk < 30:
        print(f"[kaggle_k5] {ad} BASLATILMADI: kalan {kalan_dk:.0f} dk < 30 dk (12 sa korumasi) -> devam oturumu")
        return 75
    t = time.time()
    rc = sh([sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "kos", ad] + (["--kademeli"] if kademeli else []))
    print(f"[kaggle_k5] kuyruk {ad} rc={rc} ({(time.time()-t)/60:.1f} dk) — 0 tamam · 1 bazi kosumlar basarisiz/ertelendi "
          f"· 3 asama kapisi IHLAL (KUYRUK-DURDU; rapor sonuclar/beklenti-{ad}-asama<k>.md)")
    return rc


def kos(ad):
    for uz in (".jsonl", ".beklenti.json"):
        if not (WS / "kuyruk" / f"{ad}{uz}").exists():
            print(f"[kaggle_k5] HATA: kuyruk/{ad}{uz} yok -> ws_kod.zip eski surum"); return 76
    if not (DONUK / S.MANIFEST).exists() or not KAYIT.exists():
        print(f"[kaggle_k5] {ad} BASLATILMADI: dondurulmus 16 kHz hazir/dogrulanmis degil ({DONUK}, {KAYIT.name}) -> 'veri' adimi")
        return 76
    os.environ.setdefault("ESC50_VERI_KOK", "/tmp/esc50_veri")
    os.environ["ESC50_SES16_DONUK"] = str(DONUK)
    os.environ["ESC50_SES16_PIN"] = str(PIN if PIN.exists() else KAYIT)  # B: yerel pin; A: bu oturumun dondurma kaydi
    if not os.environ.get("K3_SON_TARIH"):
        os.environ["K3_SON_TARIH"] = str(time.time() + 11.0 * 3600)
    satirlar = _satirlar(ad)
    ana = _done(ad)
    baslat = WS / "runs" / "kuyruklar" / f"{ad}.baslat.json"
    if ana is None and not baslat.exists():
        return _kos(ad, True, sum(satir_dk(j["varyant"]) for j in satirlar))
    if ana is None:  # onceki oturum kuyruk damgasi yazamadan oldu
        bl = WS / "runs" / "BILDIRIM.log"
        if bl.exists() and f"AŞAMA-GEÇTİ {ad} asama=2" in bl.read_text(encoding="utf-8", errors="replace"):
            # kapilar gecilmis: duman/on-ucus yeniden kosulmaz (onbellekten gelir -> 'onbellekten_fold=0' kurali yanlis IHLAL verirdi)
            tamam = _basarili(ad)
            kalan = [j for j in satirlar if int(j.get("asama", 3)) == 3 and (j["varyant"], str(j["seed"])) not in tamam]
            yeni = _yeni_ad(f"{ad}-r")
            with open(WS / "kuyruk" / f"{yeni}.jsonl", "w", encoding="utf-8") as f:
                for j in kalan:
                    f.write(json.dumps(j, ensure_ascii=False) + "\n")
            shutil.copy2(WS / "kuyruk" / f"{ad}.beklenti.json", WS / "kuyruk" / f"{yeni}.beklenti.json")
            print(f"[kaggle_k5] {ad} damgasiz kalmis ama asama 1-2 kapilari GECILMIS (BILDIRIM.log) -> {yeni}: yalniz "
                  f"{len(kalan)} eksik asama-3 satiri, kademesiz")
            return _kos(yeni, False, sum(satir_dk(j["varyant"]) for j in kalan)) if kalan else 77
        yeni = _yeni_ad(f"{ad}-r")
        shutil.copy2(WS / "kuyruk" / f"{ad}.jsonl", WS / "kuyruk" / f"{yeni}.jsonl")
        shutil.copy2(WS / "kuyruk" / f"{ad}.beklenti.json", WS / "kuyruk" / f"{yeni}.beklenti.json")
        print(f"[kaggle_k5] {ad} damgasiz kalmis -> ayni satirlar ve AYNI on-kayitli beklentiyle {yeni} (kademeli; "
              f"tamamlanan fold'lar onbellekten)")
        return _kos(yeni, True, sum(satir_dk(j["varyant"]) for j in satirlar))
    if ana.get("durduruldu_asama") in (1, 2):
        print(f"[kaggle_k5] {ad} asama {ana['durduruldu_asama']} beklenti kapisinda DURMUS -> tam kosum yok. Sef teshis "
              f"etmeli (sonuclar/beklenti-{ad}-asama{ana['durduruldu_asama']}.md). Yeni kuyruk sefin isi.")
        return 3
    tamam = _basarili(ad)
    kalan = [j for j in satirlar if int(j.get("asama", 3)) == 3 and (j["varyant"], str(j["seed"])) not in tamam]
    if not kalan:
        print(f"[kaggle_k5] {ad}: asama-3 satirlarinin hepsi basarili -> kosulacak bir sey yok")
        return 77
    yeni = _yeni_ad(f"{ad}-devam")
    with open(WS / "kuyruk" / f"{yeni}.jsonl", "w", encoding="utf-8") as f:
        for j in kalan:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    shutil.copy2(WS / "kuyruk" / f"{ad}.beklenti.json", WS / "kuyruk" / f"{yeni}.beklenti.json")
    print(f"[kaggle_k5] devam: {len(kalan)} satir ({sorted({(j['varyant'], j['seed']) for j in kalan})}) -> {yeni} "
          f"(satirlar {ad}.jsonl'dan birebir; asama 1-2 kapilari {ad}'da gecildi; tamamlanan fold'lar onbellekten)")
    return _kos(yeni, False, sum(satir_dk(j["varyant"]) for j in kalan))


# ───────────────────────── paketle / pinle ─────────────────────────
def paketle():
    sh([sys.executable, str(SK / "kosum.py"), "--kok", str(WS), "durum", "--yetim-damgala"])
    sh([sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "liste"])
    hedef = Path(os.environ.get("K5_CIKTI_ZIP", str(CALISMA / "runs_k5.zip")))
    hedef.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(hedef, "w", zipfile.ZIP_DEFLATED) as z:
        for kok in ("runs", "onbellek", "sonuclar", "kuyruk", "env/kaggle"):
            for p in sorted((WS / kok).rglob("*")) if (WS / kok).exists() else []:
                rel = p.relative_to(WS).as_posix()
                if p.is_dir() or "/ckpt/" in f"/{rel}/" or p.suffix in (".pth", ".safetensors", ".wav"):
                    continue
                z.write(p, rel); n += 1
        for tek in ("env/ast_ckpt_kaynak.json", "env/eat_ckpt_kaynak.json"):
            if (WS / tek).exists():
                z.write(WS / tek, tek.replace("env/", "env/kaggle/")); n += 1
    print(f"[kaggle_k5] {hedef} ({hedef.stat().st_size/1e6:.1f} MB, {n} dosya). WS KOKUNE acilir (runs/, onbellek/, "
          f"sonuclar/, kuyruk/, env/kaggle/).")
    if str(WS).startswith("/kaggle"):  # buyuk agirliklar Kaggle ciktisina girmesin (dondurulmus zip KALIR)
        for p in (WS / "rakip" / "ast" / "pretrained_models").glob("*.pth"):
            p.unlink()
        shutil.rmtree(WS / "data" / "hf_cache", ignore_errors=True)
    return 0


def pinle():
    """YEREL: A oturumu zip'i WS'ye acildiktan sonra. env/kaggle/ses16_donuk.json -> env/ses16_donuk_pin.json."""
    if not KAYIT.exists():
        print(f"HATA: {KAYIT} yok (runs_k5A.zip WS kokune acilmadi mi?)"); return 2
    rec = json.loads(KAYIT.read_text(encoding="utf-8"))
    if rec.get("oturum") not in ("A", "A-devam") or not rec.get("dogrulandi"):
        print(f"HATA: kayit A oturumuna ait/dogrulanmis degil: {rec.get('oturum')} {rec.get('dogrulandi')}"); return 2
    fp = rec["parmakizi"]
    kullanilan = {}
    for d in (WS / "runs").glob("*/"):
        c, dn = d / "config.json", d / ".done"
        if c.exists() and dn.exists():
            cj = json.loads(c.read_text(encoding="utf-8"))
            if str(cj.get("kuyruk") or "").startswith("k5-A"):
                m = json.loads(dn.read_text(encoding="utf-8")).get("metrics") or {}
                if m.get("ses16_parmakizi"):
                    kullanilan.setdefault(m["ses16_parmakizi"], []).append(d.name)
    if any(k != fp[:16] for k in kullanilan):
        print(f"HATA: A kosumlarinda kayittan farkli parmak izi var: {sorted(kullanilan)} vs {fp[:16]}"); return 2
    pin = {"parmakizi": fp, "zip_sha256": rec.get("zip_sha256"), "manifest_sha256": rec.get("manifest_sha256"),
           "n": rec.get("n"), "arac": rec.get("arac"), "surum": rec.get("surum"), "uretim": rec.get("uretim"),
           "kaynak": "K5 oturum A (env/kaggle/ses16_donuk.json)", "a_kosum_sayisi": sum(len(v) for v in kullanilan.values()),
           "pinlendi": datetime.now().isoformat(timespec="seconds")}
    atomik_json(PIN, pin)
    print(f"[kaggle_k5] PIN yazildi: {PIN.relative_to(WS).as_posix()} parmakizi {fp[:16]} (A kosumlari: "
          f"{pin['a_kosum_sayisi']}, hepsi ayni). Simdi: python scripts/ws_kod_paketle.py -> Dataset 'esc50-k3-ws-kod' yeni surum")
    return 0


def main():
    k = sys.argv[1] if len(sys.argv) > 1 else ""
    if k == "kos" and len(sys.argv) == 3:
        return kos(sys.argv[2])
    if k == "veri" and len(sys.argv) == 3:
        return veri(sys.argv[2])
    if k == "ses16" and len(sys.argv) == 3:
        return ses16(sys.argv[2])
    if k in ("ortam", "eat", "paketle", "pinle") and len(sys.argv) == 2:
        return {"ortam": ortam, "eat": eat, "paketle": paketle, "pinle": pinle}[k]() or 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())

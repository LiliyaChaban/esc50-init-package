#!/usr/bin/env python3
"""ESC-50 veri hazirlama + denetim + split uretimi (K2, konu 4.1).

Yalniz stdlib + numpy. Yerelde (Windows, Python 3.14) ve Colab/Kaggle'da (Linux, Python 3.10+)
ayni sekilde calisir.

Ne yapar
  1. Resmi kaynaktan (GitHub archive zip) ESC-50'yi programatik indirir, zip SHA256'sini olcer,
     beklenen hash ile karsilastirir, zip yorumundan commit SHA'sini okur, <hedef>/ESC-50-master/
     altina acar.
  2. Butunluk: wav sayisi, toplam boyut, icerik parmak izi (audio/*.wav + meta/esc50.csv dosya
     hash'lerinin sirali ozeti; zip sikistirmasindan bagimsiz).
  3. meta/esc50.csv: fold/sinif/fold x sinif sayilari, ESC-10; wav basliklari (sr, kanal, bit, sure).
  4. Sizinti denetimi: src_file -> tek fold mu; PCM (header haric) hash ile foldlar arasi birebir
     kopya; bas/son sifir kirpilmis PCM hash ile kopya; sessizlik/doluluk istatistigi.
  5. Split dosyalari (<hedef>/splits/): dev_split.csv, cv5_fold{F}.csv, nested_fold{F}.csv,
     lowres_k{K}_s{S}_fold{F}.csv, lowres_k{K}_s{S}_dev.csv, splits_index.json.
  6. Tum sayilari <hedef>/data_manifest.json'a yazar.

Kullanim
  python veri_hazirla.py --hedef /content/data              # Colab
  python veri_hazirla.py --hedef "WS/data" --indirme-atla   # zaten acilmis veriyi yeniden denetle

Cikis kodu: 0 = tum dogrulamalar gecti; 2 = icerik/hash/split dogrulamasi basarisiz.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import io
import json
import os
import platform
import shutil
import sys
import time
import urllib.request
import wave
import zipfile
from collections import Counter, defaultdict

import numpy as np

# ---------------------------------------------------------------------------------------------
# Resmi kaynak ve beklenen degerler (yerel K2 denetiminde 2026-10-05 olculdu; data_manifest.md)
# ---------------------------------------------------------------------------------------------
VARSAYILAN_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
BEKLENEN_COMMIT = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"   # master @ 2023-10-13
# Commit'e sabitlenmis alternatif (master ilerlerse ayni icerik icin):
SABIT_URL = f"https://github.com/karolpiczak/ESC-50/archive/{BEKLENEN_COMMIT}.zip"
BEKLENEN_ZIP_SHA256 = "805afc618aff80eff0641d51311647871fead5807da68bb18e43a27db47a79ce"
BEKLENEN_ICERIK_PARMAKIZI = "6815de987a5131989d5073d6808e03e60a0b236e02eaf8efa69e8fe4f1bb751e"   # audio/*.wav + meta/esc50.csv
BEKLENEN_SPLIT_PARMAKIZI = "9a70ffc0e64141d9ee962301cc93fe5e37b389680b5a7c3815b07e888c0e9147"     # splits/*.csv (dosya adi + sha256)

# K2 denetiminde bulunan resmi-tasarim istisnasi: ayni Freesound kaynagi iki foldda (farkli sinif
# etiketleriyle). Resmi foldlar karsilastirilabilirlik icin DEGISTIRILMEZ; yalniz beyan edilir.
BILINEN_COKLU_FOLD_SRC = {"131943": [2, 3], "134049": [2, 3], "209698": [4, 5], "234879": [4, 5]}

CIKIS_DIZIN_ADI = "ESC-50-master"
KLIP_SR = 44100
KLIP_SURE_S = 5.0
CERCEVE = 2205                     # 50 ms @ 44.1 kHz -> 5 s klipte 100 cerceve
SESSIZ_DBFS = -60.0                # cerceve RMS esigi (tam olcek = 1.0)

# Protokol sabitleri
DEV_EGITIM_FOLDLARI = (1, 2, 3)
DEV_ICVAL_FOLD = 4
DEV_KILITLI_FOLD = 5
LOWRES_K = (4, 8, 16, 32)
LOWRES_SEEDLER = (0, 1, 2, 3, 4)


# ---------------------------------------------------------------------------------------------
def log(*a):
    print("[veri_hazirla]", *a, flush=True)


def sha256_dosya(yol: str, blok: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        while True:
            b = f.read(blok)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def indir(url: str, hedef_dosya: str, deneme: int = 3) -> tuple[str, int]:
    """Akisli indirme; (sha256, bayt) dondurur."""
    for i in range(1, deneme + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "veri_hazirla/1.0"})
            h = hashlib.sha256()
            n = 0
            sonraki = 50 << 20
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=120) as r, open(hedef_dosya + ".part", "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    h.update(b)
                    n += len(b)
                    if n >= sonraki:
                        log(f"  indirilen {n / 2**20:.0f} MiB ({time.time() - t0:.0f} s)")
                        sonraki += 50 << 20
            os.replace(hedef_dosya + ".part", hedef_dosya)
            log(f"  indirme tamam: {n} bayt, {time.time() - t0:.0f} s")
            return h.hexdigest(), n
        except Exception as e:  # noqa: BLE001
            log(f"  indirme denemesi {i}/{deneme} basarisiz: {e!r}")
            time.sleep(5 * i)
    raise SystemExit("indirme basarisiz")


def zip_ac(zip_yolu: str, hedef: str) -> tuple[str, str]:
    """Zip'i <hedef>/ESC-50-master altina acar. (ust_dizin_adi_zipte, zip_yorumu) dondurur."""
    with zipfile.ZipFile(zip_yolu) as z:
        yorum = z.comment.decode("ascii", "replace").strip()
        adlar = z.namelist()
        ust = {a.split("/")[0] for a in adlar}
        if len(ust) != 1:
            raise SystemExit(f"beklenmeyen zip yapisi: {sorted(ust)[:5]}")
        ust = ust.pop()
        for a in adlar:  # zip-slip korumasi
            if a.startswith("/") or ".." in a.split("/"):
                raise SystemExit(f"guvensiz zip girdisi: {a}")
        cikis = os.path.join(hedef, CIKIS_DIZIN_ADI)
        gecici = os.path.join(hedef, "_acma_gecici")
        if os.path.exists(gecici):
            shutil.rmtree(gecici)
        z.extractall(gecici)
    if os.path.exists(cikis):
        shutil.rmtree(cikis)
    os.replace(os.path.join(gecici, ust), cikis)
    shutil.rmtree(gecici)
    return ust, yorum


# ---------------------------------------------------------------------------------------------
def meta_oku(kok: str) -> list[dict]:
    with open(os.path.join(kok, "meta", "esc50.csv"), newline="", encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    for s in satirlar:
        s["fold"] = int(s["fold"])
        s["target"] = int(s["target"])
        s["esc10"] = s["esc10"].strip().lower() == "true"
    return satirlar


def wav_incele(yol: str) -> dict:
    with wave.open(yol, "rb") as w:
        ch, sw, sr, nf = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        ham = w.readframes(nf)
    d = {"sr": sr, "kanal": ch, "bit": sw * 8, "n_frame": nf, "sure_s": nf / sr if sr else 0.0,
         "pcm_sha256": hashlib.sha256(ham).hexdigest()}
    if sw != 2:
        raise SystemExit(f"{yol}: 16-bit disi ornek genisligi ({sw * 8} bit) - betik yalniz int16 destekler")
    x = np.frombuffer(ham, dtype="<i2")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    x = x.astype(np.float64) / 32768.0
    nz = np.flatnonzero(x != 0.0)
    if nz.size == 0:
        kirp = b""
        d.update(sifir_orani=1.0, kirpik_sure_s=0.0)
    else:
        a, b = int(nz[0]), int(nz[-1]) + 1
        kirp = np.frombuffer(ham, dtype="<i2")[a * ch:b * ch].tobytes()
        d.update(sifir_orani=float(1.0 - nz.size / x.size), kirpik_sure_s=(b - a) / sr)
    d["kirpik_pcm_sha256"] = hashlib.sha256(kirp).hexdigest()
    n_cer = x.size // CERCEVE
    if n_cer:
        c = x[: n_cer * CERCEVE].reshape(n_cer, CERCEVE)
        rms = np.sqrt((c ** 2).mean(axis=1))
        esik = 10 ** (SESSIZ_DBFS / 20.0)
        d["sessiz_cerceve_orani"] = float((rms < esik).mean())
        d["rms_dbfs"] = float(20 * np.log10(max(np.sqrt((x ** 2).mean()), 1e-12)))
    else:
        d["sessiz_cerceve_orani"] = 1.0
        d["rms_dbfs"] = -240.0
    return d


def icerik_parmakizi(kok: str, satirlar: list[dict]) -> tuple[str, dict]:
    """audio/*.wav + meta/esc50.csv icin sirali (yol, sha256) listesinin sha256'si."""
    dosya_hash = {}
    for s in sorted(satirlar, key=lambda r: r["filename"]):
        dosya_hash["audio/" + s["filename"]] = sha256_dosya(os.path.join(kok, "audio", s["filename"]))
    dosya_hash["meta/esc50.csv"] = sha256_dosya(os.path.join(kok, "meta", "esc50.csv"))
    ozet = "".join(f"{k}\t{v}\n" for k, v in sorted(dosya_hash.items()))
    return sha256_str(ozet), dosya_hash


# ---------------------------------------------------------------------------------------------
# Split uretimi (RNG yok: siralama sha256(seed|baglam|anahtar) ile -> platform/surum bagimsiz)
# ---------------------------------------------------------------------------------------------
SPLIT_ALANLARI = ["filename", "category", "target", "fold", "src_file", "take", "esc10", "rol"]


def _satir(s: dict, rol: str) -> dict:
    return {"filename": s["filename"], "category": s["category"], "target": s["target"],
            "fold": s["fold"], "src_file": s["src_file"], "take": s["take"],
            "esc10": str(s["esc10"]), "rol": rol}


def csv_yaz(yol: str, satirlar: list[dict], alanlar: list[str]) -> None:
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=alanlar, lineterminator="\n")
        w.writeheader()
        for r in sorted(satirlar, key=lambda r: (r.get("rol", ""), r["target"], r.get("sira", 0), r["filename"])):
            w.writerow(r)


def ic_val_fold(f: int) -> int:
    """Ic-ice sema: dis test fold f icin ic-val = (f mod 5) + 1."""
    return (f % 5) + 1


def grup_duyarli_sira(havuz: list[dict], seed: int, baglam: str) -> list[dict]:
    """Bir sinifin havuz kliplerini src_file-duyarli deterministik siraya dizer.

    1) src_file gruplari sha256(f"{seed}|{baglam}|src|{src_file}") ile siralanir;
    2) grup ici klipler sha256(f"{seed}|{baglam}|clip|{filename}") ile siralanir;
    3) round-robin: once her grubun 1. klibi, sonra 2. klipleri ... -> ilk k klip
       min(k, grup sayisi) farkli kaynaktan gelir. Onek (prefix) almak ic-iceligi garantiler.
    """
    gruplar = defaultdict(list)
    for s in havuz:
        gruplar[s["src_file"]].append(s)
    g_sira = sorted(gruplar, key=lambda g: sha256_str(f"{seed}|{baglam}|src|{g}"))
    for g in g_sira:
        gruplar[g].sort(key=lambda s: sha256_str(f"{seed}|{baglam}|clip|{s['filename']}"))
    sira, tur = [], 0
    while len(sira) < len(havuz):
        for g in g_sira:
            if tur < len(gruplar[g]):
                sira.append(gruplar[g][tur])
        tur += 1
    return sira


def splitleri_uret(satirlar: list[dict], cikis: str) -> dict:
    os.makedirs(cikis, exist_ok=True)
    for ad in os.listdir(cikis):  # eski uretimleri temizle (yalniz bu betigin dosyalari)
        if ad.endswith(".csv") and ad.split("_")[0] in ("dev", "cv5", "nested", "lowres"):
            os.remove(os.path.join(cikis, ad))
    dosyalar = {}

    def kaydet(ad, rows, alanlar=SPLIT_ALANLARI):
        yol = os.path.join(cikis, ad)
        csv_yaz(yol, rows, alanlar)
        dosyalar[ad] = {"satir": len(rows), "rol_sayilari": dict(Counter(r["rol"] for r in rows))}

    # (A) Ana gelistirme protokolu: dev-split
    rows = []
    for s in satirlar:
        f = s["fold"]
        rol = "egitim" if f in DEV_EGITIM_FOLDLARI else ("ic_val" if f == DEV_ICVAL_FOLD else "kilitli_test")
        rows.append(_satir(s, rol))
    kaydet("dev_split.csv", rows)

    # (B) Final resmi 5-fold CV ve (C) ic-ice sema
    for F in range(1, 6):
        kaydet(f"cv5_fold{F}.csv", [_satir(s, "test" if s["fold"] == F else "egitim") for s in satirlar])
        v = ic_val_fold(F)
        kaydet(f"nested_fold{F}.csv",
               [_satir(s, "test" if s["fold"] == F else ("ic_val" if s["fold"] == v else "egitim"))
                for s in satirlar])

    # (D) Dusuk-kaynak alt kumeleri (yalniz egitim kliplerini listeler)
    lr_alan = SPLIT_ALANLARI + ["k", "seed", "sira"]
    baglamlar = {f"fold{F}": [s for s in satirlar if s["fold"] != F] for F in range(1, 6)}
    baglamlar["dev"] = [s for s in satirlar if s["fold"] in DEV_EGITIM_FOLDLARI]
    ic_icelik_ihlali = 0
    kaynak_cesitliligi = {}
    for bag, havuz in baglamlar.items():
        sinif_havuz = defaultdict(list)
        for s in havuz:
            sinif_havuz[s["target"]].append(s)
        min_havuz = min(len(v) for v in sinif_havuz.values())
        for S in LOWRES_SEEDLER:
            siralar = {t: grup_duyarli_sira(h, S, bag) for t, h in sinif_havuz.items()}
            onceki = None
            for K in LOWRES_K:
                if K > min_havuz:
                    continue
                rows, kume = [], set()
                for t in sorted(siralar):
                    for i, s in enumerate(siralar[t][:K]):
                        r = _satir(s, "egitim")
                        r.update(k=K, seed=S, sira=i)
                        rows.append(r)
                        kume.add(s["filename"])
                if onceki is not None and not onceki <= kume:
                    ic_icelik_ihlali += 1
                onceki = kume
                kaydet(f"lowres_k{K}_s{S}_{bag}.csv", rows, lr_alan)
                ks = [len({s["src_file"] for s in siralar[t][:K]}) for t in siralar]
                kaynak_cesitliligi.setdefault(f"{bag}_k{K}", []).append(
                    {"seed": S, "sinif_basi_farkli_kaynak_min": min(ks),
                     "sinif_basi_farkli_kaynak_ort": round(float(np.mean(ks)), 3)})

    # Split parmak izi
    for ad in dosyalar:
        dosyalar[ad]["sha256"] = sha256_dosya(os.path.join(cikis, ad))
    fp = sha256_str("".join(f"{ad}\t{d['sha256']}\n" for ad, d in sorted(dosyalar.items())))
    indeks = {
        "uretim": "scripts/veri_hazirla.py",
        "kural": {
            "dev_split": f"egitim=fold{list(DEV_EGITIM_FOLDLARI)}, ic_val=fold{DEV_ICVAL_FOLD}, "
                         f"kilitli_test=fold{DEV_KILITLI_FOLD} (dongu boyunca bakilmaz)",
            "cv5_fold{F}": "resmi 5-fold CV: test=fold F, egitim=diger 4 fold (final, bir kez)",
            "nested_fold{F}": "test=fold F, ic_val=fold (F mod 5)+1, egitim=kalan 3 fold",
            "lowres_k{K}_s{S}_fold{F}": "havuz=fold F disindaki 4 fold (sinif basi 32); sinif basi K klip",
            "lowres_k{K}_s{S}_dev": "havuz=dev egitim foldlari 1-3 (sinif basi 24); K<=16",
            "secim": "RNG yok; src_file gruplari ve klipler sha256('{seed}|{baglam}|src|{src_file}') / "
                     "sha256('{seed}|{baglam}|clip|{filename}') ile siralanir; round-robin (once her "
                     "kaynaktan 1 klip); K alt kumesi siralamanin ilk K'si -> k4 c k8 c k16 c k32",
            "seedler": list(LOWRES_SEEDLER), "K": list(LOWRES_K),
        },
        "ic_icelik_ihlali": ic_icelik_ihlali,
        "kaynak_cesitliligi": kaynak_cesitliligi,
        "split_parmakizi": fp,
        "dosyalar": dosyalar,
    }
    with open(os.path.join(cikis, "splits_index.json"), "w", encoding="utf-8") as f:
        json.dump(indeks, f, ensure_ascii=False, indent=1)
    return indeks


# ---------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hedef", required=True, help="veri dizini (ESC-50-master/ ve splits/ buraya)")
    ap.add_argument("--url", default=VARSAYILAN_URL, help=f"zip URL (varsayilan master; sabit: {SABIT_URL})")
    ap.add_argument("--beklenen-sha256", default=BEKLENEN_ZIP_SHA256)
    ap.add_argument("--indirme-atla", action="store_true", help="indirme/acma yapma; mevcut dizini denetle")
    ap.add_argument("--zip-sil", action="store_true", help="acildiktan sonra zip'i sil (disk tasarrufu)")
    ap.add_argument("--json", default=None, help="sayilarin yazilacagi json (vars. <hedef>/data_manifest.json)")
    a = ap.parse_args()

    hedef = os.path.abspath(a.hedef)
    os.makedirs(hedef, exist_ok=True)
    kok = os.path.join(hedef, CIKIS_DIZIN_ADI)
    zip_yolu = os.path.join(hedef, "ESC-50-master.zip")
    rapor = {"tarih_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
             "makine": platform.node(), "platform": platform.platform(),
             "python": sys.version.split()[0], "numpy": np.__version__,
             "komut": " ".join([os.path.basename(sys.executable)] + sys.argv)}
    hatalar, uyarilar = [], []

    # 1) Indirme + zip hash + acma ------------------------------------------------------------
    if not a.indirme_atla:
        log(f"indiriliyor: {a.url}")
        zsha, zbayt = indir(a.url, zip_yolu)
        ust, yorum = zip_ac(zip_yolu, hedef)
        rapor["zip"] = {"url": a.url, "sha256": zsha, "bayt": zbayt, "ust_dizin": ust,
                        "commit_zip_yorumu": yorum}
        log(f"zip sha256 = {zsha}  commit = {yorum}")
        if a.beklenen_sha256 and not a.beklenen_sha256.startswith("__"):
            ok = zsha == a.beklenen_sha256
            rapor["zip"]["beklenen_sha256"] = a.beklenen_sha256
            rapor["zip"]["sha256_eslesme"] = ok
            if not ok:
                uyarilar.append("zip sha256 beklenenden farkli (GitHub archive yeniden uretilmis ya da "
                                "master ilerlemis olabilir) -> icerik parmak izine bakiliyor")
        if yorum and yorum != BEKLENEN_COMMIT:
            uyarilar.append(f"commit {yorum} != beklenen {BEKLENEN_COMMIT}")
        if a.zip_sil:
            os.remove(zip_yolu)
    elif os.path.exists(zip_yolu):
        with zipfile.ZipFile(zip_yolu) as z:
            yorum = z.comment.decode("ascii", "replace").strip()
        rapor["zip"] = {"url": a.url, "sha256": sha256_dosya(zip_yolu), "bayt": os.path.getsize(zip_yolu),
                        "commit_zip_yorumu": yorum, "not": "mevcut zip yeniden hashlendi (indirme atlandi)"}
        if a.beklenen_sha256 and not a.beklenen_sha256.startswith("__"):
            rapor["zip"]["sha256_eslesme"] = rapor["zip"]["sha256"] == a.beklenen_sha256

    if not os.path.isdir(kok):
        raise SystemExit(f"{kok} yok")

    # 2) Butunluk ------------------------------------------------------------------------------
    satirlar = meta_oku(kok)
    audio_dir = os.path.join(kok, "audio")
    wavlar = sorted(f for f in os.listdir(audio_dir) if f.lower().endswith(".wav"))
    meta_adlar = {s["filename"] for s in satirlar}
    tum_dosya_say, tum_bayt = 0, 0
    for r, _, fs in os.walk(kok):
        for f in fs:
            tum_dosya_say += 1
            tum_bayt += os.path.getsize(os.path.join(r, f))
    wav_bayt = sum(os.path.getsize(os.path.join(audio_dir, f)) for f in wavlar)
    log("icerik parmak izi hesaplaniyor ...")
    fp, dosya_hash = icerik_parmakizi(kok, satirlar)
    rapor["butunluk"] = {
        "wav_sayisi": len(wavlar), "meta_satir": len(satirlar),
        "meta_disi_wav": sorted(set(wavlar) - meta_adlar), "eksik_wav": sorted(meta_adlar - set(wavlar)),
        "wav_toplam_bayt": wav_bayt, "dizin_dosya_sayisi": tum_dosya_say, "dizin_toplam_bayt": tum_bayt,
        "meta_esc50_csv_sha256": dosya_hash["meta/esc50.csv"],
        "icerik_parmakizi": fp,
    }
    if not BEKLENEN_ICERIK_PARMAKIZI.startswith("__"):
        ok = fp == BEKLENEN_ICERIK_PARMAKIZI
        rapor["butunluk"]["icerik_parmakizi_eslesme"] = ok
        if not ok:
            hatalar.append("ICERIK PARMAK IZI ESLESMEDI (audio/meta farkli)")
    if len(wavlar) != 2000 or rapor["butunluk"]["meta_disi_wav"] or rapor["butunluk"]["eksik_wav"]:
        hatalar.append("wav sayisi/meta tutarsiz")

    # Dosya adi <-> meta tutarliligi: {FOLD}-{CLIP_ID}-{TAKE}-{TARGET}.wav
    ad_uyumsuz = []
    for s in satirlar:
        p = s["filename"][:-4].split("-")
        if not (len(p) == 4 and int(p[0]) == s["fold"] and p[1] == s["src_file"] and p[2] == s["take"]
                and int(p[3]) == s["target"]):
            ad_uyumsuz.append(s["filename"])
    rapor["butunluk"]["dosya_adi_meta_uyumsuz"] = ad_uyumsuz

    # 3) Dagilim ------------------------------------------------------------------------------
    fold_say = Counter(s["fold"] for s in satirlar)
    sinif_say = Counter(s["category"] for s in satirlar)
    fs_say = Counter((s["fold"], s["category"]) for s in satirlar)
    hedef_kat = {}
    for s in satirlar:
        hedef_kat.setdefault(s["target"], set()).add(s["category"])
    esc10 = [s for s in satirlar if s["esc10"]]
    rapor["dagilim"] = {
        "fold": {str(k): v for k, v in sorted(fold_say.items())},
        "sinif_sayisi": len(sinif_say),
        "sinif_basi": {k: v for k, v in sorted(sinif_say.items())},
        "sinif_basi_min_max": [min(sinif_say.values()), max(sinif_say.values())],
        "dengesizlik_orani": max(sinif_say.values()) / min(sinif_say.values()),
        "fold_x_sinif_min_max": [min(fs_say.values()), max(fs_say.values())],
        "fold_x_sinif_hucre_sayisi": len(fs_say),
        "target_kategori_birebir": all(len(v) == 1 for v in hedef_kat.values()) and len(hedef_kat) == 50,
        "target_kategori": {str(t): sorted(v)[0] for t, v in sorted(hedef_kat.items())},
        "esc10_klip": len(esc10), "esc10_sinif": sorted({s["category"] for s in esc10}),
        "esc10_fold": {str(k): v for k, v in sorted(Counter(s["fold"] for s in esc10).items())},
        "take_dagilimi": dict(sorted(Counter(s["take"] for s in satirlar).items())),
    }
    # ust kategori (target // 10): Piczak 2015'in 5 ana grubu
    rapor["dagilim"]["ana_grup_klip"] = {str(k): v for k, v in
                                         sorted(Counter(s["target"] // 10 for s in satirlar).items())}

    # 4) Ses ozellikleri + PCM hash + sessizlik --------------------------------------------------
    log("wav basliklari/PCM hash/sessizlik inceleniyor ...")
    bilgi = {}
    for i, s in enumerate(satirlar):
        bilgi[s["filename"]] = wav_incele(os.path.join(audio_dir, s["filename"]))
        if (i + 1) % 500 == 0:
            log(f"  {i + 1}/{len(satirlar)}")
    sr_c = Counter(b["sr"] for b in bilgi.values())
    ch_c = Counter(b["kanal"] for b in bilgi.values())
    bit_c = Counter(b["bit"] for b in bilgi.values())
    nf_c = Counter(b["n_frame"] for b in bilgi.values())
    rapor["ses"] = {"sr": {str(k): v for k, v in sr_c.items()}, "kanal": {str(k): v for k, v in ch_c.items()},
                    "bit": {str(k): v for k, v in bit_c.items()}, "n_frame": {str(k): v for k, v in nf_c.items()},
                    "sure_s": {f"{k / KLIP_SR:.4f}": v for k, v in nf_c.items()}}
    rapor["ses"]["tutarli"] = (set(sr_c) == {KLIP_SR} and set(ch_c) == {1} and set(bit_c) == {16}
                               and set(nf_c) == {int(KLIP_SR * KLIP_SURE_S)})
    if not rapor["ses"]["tutarli"]:
        uyarilar.append("ses ozellikleri tum kliplerde ayni degil (bkz. rapor['ses'])")

    # 5) Sizinti denetimi -----------------------------------------------------------------------
    meta_by = {s["filename"]: s for s in satirlar}
    src_fold = defaultdict(set)
    src_sinif = defaultdict(set)
    src_n = Counter()
    for s in satirlar:
        src_fold[s["src_file"]].add(s["fold"])
        src_sinif[s["src_file"]].add(s["category"])
        src_n[s["src_file"]] += 1
    cok_foldlu = {k: sorted(v) for k, v in src_fold.items() if len(v) > 1}
    cok_sinifli = {k: sorted(v) for k, v in src_sinif.items() if len(v) > 1}

    def kopya_gruplari(anahtar):
        g = defaultdict(list)
        for fn, b in bilgi.items():
            g[b[anahtar]].append(fn)
        out = []
        for h, fns in g.items():
            if len(fns) > 1:
                fns = sorted(fns)
                out.append({"hash": h[:16], "dosyalar": fns,
                            "foldlar": sorted({meta_by[f]["fold"] for f in fns}),
                            "siniflar": sorted({meta_by[f]["category"] for f in fns}),
                            "src_file": sorted({meta_by[f]["src_file"] for f in fns})})
        return sorted(out, key=lambda d: d["dosyalar"])

    tam = kopya_gruplari("pcm_sha256")
    kirpik = kopya_gruplari("kirpik_pcm_sha256")
    dosya_kopya = defaultdict(list)
    for fn in meta_adlar:
        dosya_kopya[dosya_hash["audio/" + fn]].append(fn)

    def ozet(gr):
        capraz = [g for g in gr if len(g["foldlar"]) > 1]
        return {"grup": len(gr), "klip": sum(len(g["dosyalar"]) for g in gr),
                "foldlar_arasi_grup": len(capraz),
                "foldlar_arasi_klip": sum(len(g["dosyalar"]) for g in capraz),
                "farkli_sinif_grup": sum(1 for g in gr if len(g["siniflar"]) > 1),
                "gruplar": gr}

    sess = np.array([b["sessiz_cerceve_orani"] for b in bilgi.values()])
    sifir = np.array([b["sifir_orani"] for b in bilgi.values()])
    kirpik_s = np.array([b["kirpik_sure_s"] for b in bilgi.values()])
    tam_sifir = sorted(fn for fn, b in bilgi.items() if b["sifir_orani"] >= 1.0)
    sinif_sess = defaultdict(list)
    for fn, b in bilgi.items():
        sinif_sess[meta_by[fn]["category"]].append(b["sessiz_cerceve_orani"])
    sinif_sess_ort = sorted(((k, float(np.mean(v))) for k, v in sinif_sess.items()), key=lambda x: -x[1])
    fold_sess = {str(F): float(np.mean([b["sessiz_cerceve_orani"] for fn, b in bilgi.items()
                                        if meta_by[fn]["fold"] == F])) for F in range(1, 6)}

    rapor["sizinti"] = {
        "src_file_sayisi": len(src_fold),
        "src_file_klip_sayisi_dagilimi": dict(sorted(Counter(src_n.values()).items())),
        "src_file_birden_fazla_foldda": len(cok_foldlu), "src_file_birden_fazla_foldda_liste": cok_foldlu,
        "src_file_birden_fazla_sinifta": len(cok_sinifli), "src_file_birden_fazla_sinifta_liste": cok_sinifli,
        "dosya_sha256_kopya_grup": sum(1 for v in dosya_kopya.values() if len(v) > 1),
        "pcm_tam_kopya": ozet(tam),
        "kirpik_pcm_kopya": ozet(kirpik),
        "sessizlik": {
            "tanim": f"cerceve={CERCEVE} ornek (50 ms), sessiz: cerceve RMS < {SESSIZ_DBFS} dBFS; "
                     f"sifir_orani: tam sifir ornek orani; kirpik sure: ilk-son sifir disi ornek arasi",
            "sessiz_cerceve_orani_ort": float(sess.mean()), "sessiz_cerceve_orani_medyan": float(np.median(sess)),
            "klip_sessiz_ge_0.25": int((sess >= 0.25).sum()), "klip_sessiz_ge_0.50": int((sess >= 0.5).sum()),
            "klip_sessiz_ge_0.75": int((sess >= 0.75).sum()), "klip_sessiz_ge_0.90": int((sess >= 0.9).sum()),
            "sifir_orani_ort": float(sifir.mean()), "klip_sifir_ge_0.50": int((sifir >= 0.5).sum()),
            "tamamen_sifir_klip": tam_sifir,
            "kirpik_sure_s_ort": float(kirpik_s.mean()), "kirpik_sure_s_medyan": float(np.median(kirpik_s)),
            "kirpik_sure_lt_1s": int((kirpik_s < 1.0).sum()), "kirpik_sure_lt_2_5s": int((kirpik_s < 2.5).sum()),
            "kirpik_sure_eq_5s": int((kirpik_s >= KLIP_SURE_S - 1e-6).sum()),
            "fold_ort_sessiz_cerceve": fold_sess,
            "en_sessiz_5_sinif": [[k, round(v, 3)] for k, v in sinif_sess_ort[:5]],
            "en_dolu_5_sinif": [[k, round(v, 3)] for k, v in sinif_sess_ort[-5:]],
        },
    }
    if cok_foldlu:
        etkilenen = sorted(s["filename"] for s in satirlar if s["src_file"] in cok_foldlu)
        rapor["sizinti"]["coklu_fold_src_klipleri"] = etkilenen
        if cok_foldlu == BILINEN_COKLU_FOLD_SRC:
            uyarilar.append(f"{len(cok_foldlu)} src_file ({len(etkilenen)} klip) birden fazla foldda - K2'de "
                            f"belgelenen bilinen istisna (farkli sinif etiketli); resmi foldlar korunur")
        else:
            hatalar.append(f"{len(cok_foldlu)} src_file birden fazla foldda ve bilinen listeden FARKLI")
    if rapor["sizinti"]["pcm_tam_kopya"]["foldlar_arasi_grup"]:
        uyarilar.append("foldlar arasi PCM tam kopya var (bkz. rapor['sizinti']['pcm_tam_kopya'])")

    # Klip envanteri (her klip icin sayilar)
    env_yol = os.path.join(hedef, "esc50_envanter.csv")
    with open(env_yol, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["filename", "fold", "target", "category", "src_file", "take", "esc10", "sr", "kanal", "bit",
                    "n_frame", "file_sha256", "pcm_sha256", "kirpik_pcm_sha256", "sifir_orani",
                    "sessiz_cerceve_orani", "kirpik_sure_s", "rms_dbfs"])
        for s in satirlar:
            b = bilgi[s["filename"]]
            w.writerow([s["filename"], s["fold"], s["target"], s["category"], s["src_file"], s["take"],
                        s["esc10"], b["sr"], b["kanal"], b["bit"], b["n_frame"],
                        dosya_hash["audio/" + s["filename"]], b["pcm_sha256"], b["kirpik_pcm_sha256"],
                        f"{b['sifir_orani']:.4f}", f"{b['sessiz_cerceve_orani']:.4f}",
                        f"{b['kirpik_sure_s']:.4f}", f"{b['rms_dbfs']:.2f}"])

    # 6) Split dosyalari ------------------------------------------------------------------------
    log("split dosyalari uretiliyor ...")
    indeks = splitleri_uret(satirlar, os.path.join(hedef, "splits"))
    rapor["splits"] = {"dizin": "splits/", "dosya_sayisi": len(indeks["dosyalar"]),
                       "split_parmakizi": indeks["split_parmakizi"],
                       "ic_icelik_ihlali": indeks["ic_icelik_ihlali"],
                       "ornek_rol_sayilari": {k: indeks["dosyalar"][k]["rol_sayilari"] for k in
                                              ["dev_split.csv", "cv5_fold1.csv", "nested_fold1.csv",
                                               "lowres_k4_s0_fold1.csv", "lowres_k32_s0_fold1.csv",
                                               "lowres_k16_s0_dev.csv"]},
                       "kaynak_cesitliligi_ozet": {
                           k: {"min": min(d["sinif_basi_farkli_kaynak_min"] for d in v),
                               "ort": round(float(np.mean([d["sinif_basi_farkli_kaynak_ort"] for d in v])), 3)}
                           for k, v in indeks["kaynak_cesitliligi"].items()}}
    if indeks["ic_icelik_ihlali"]:
        hatalar.append("lowres ic-icelik ihlali")
    if not BEKLENEN_SPLIT_PARMAKIZI.startswith("__"):
        ok = indeks["split_parmakizi"] == BEKLENEN_SPLIT_PARMAKIZI
        rapor["splits"]["split_parmakizi_eslesme"] = ok
        if not ok:
            hatalar.append("SPLIT PARMAK IZI ESLESMEDI")

    rapor["uyarilar"], rapor["hatalar"] = uyarilar, hatalar
    rapor["sonuc"] = "GECTI" if not hatalar else "BASARISIZ"
    json_yol = a.json or os.path.join(hedef, "data_manifest.json")
    with open(json_yol, "w", encoding="utf-8") as f:
        json.dump(rapor, f, ensure_ascii=False, indent=1)

    log(f"wav={len(wavlar)}  wav_bayt={wav_bayt}  icerik_fp={fp}")
    log(f"fold={dict(fold_say)}  sinif={len(sinif_say)} (min/max {rapor['dagilim']['sinif_basi_min_max']})")
    log(f"ses tutarli={rapor['ses']['tutarli']}  src_file coklu-fold={len(cok_foldlu)}  "
        f"PCM kopya grup={rapor['sizinti']['pcm_tam_kopya']['grup']} "
        f"(foldlar arasi {rapor['sizinti']['pcm_tam_kopya']['foldlar_arasi_grup']})")
    log(f"split parmak izi={indeks['split_parmakizi']}  dosya={len(indeks['dosyalar'])}")
    for u in uyarilar:
        log("UYARI:", u)
    for h in hatalar:
        log("HATA:", h)
    log(f"SONUC: {rapor['sonuc']}  -> {json_yol}")
    return 0 if not hatalar else 2


if __name__ == "__main__":
    sys.exit(main())

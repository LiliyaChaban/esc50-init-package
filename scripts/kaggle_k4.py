#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
kaggle_k4.py — K4 Kaggle (2xT4) defterlerinin adimlari (tur 0+1: colab/k4_tur01_kaggle.ipynb; tur 2:
colab/k4_tur2_kaggle.ipynb). Mantik burada;
defter hucreleri yalniz bunu cagirir. WS kokunden calistirilir. Kurulum adimlari kaggle_k3.py'den aynen alinir.

  python scripts/kaggle_k4.py ortam            # = kaggle_k3.py ortam (2 GPU assert, timm 0.4.5, sox, ortam raporu)
  python scripts/kaggle_k4.py veri             # = kaggle_k3.py veri (ESC-50 33c8ce9 hash dogrulamali, AST ckpt, 16 kHz)
  python scripts/kaggle_k4.py eat              # EAT-base agirligi (HF pinli rev + sha256) + yukleme raporu + saglik
  python scripts/kaggle_k4.py eat_ssl          # tur 2 / H04: EAT-base SSL-only (HF @6eb95936 + sha256 8623072d) + anahtar raporu
  python scripts/kaggle_k4.py kosul <KART>     # tur 2: kartin on-kayitli asama-1 (n=3) kurali -> rc 0 'asama 2' (n=5 kuyrugu
                                               #   kosulmali) / 10 hayir (OLDUR/TUT/INCELE) / 11 veri eksik. KART: H03 H01 H05
  python scripts/kaggle_k4.py kos <kuyruk>     # _sk/kuyruk.py kos <kuyruk> --kademeli (on kosul + sure korumasi)
  python scripts/kaggle_k4.py paketle          # kosum.py durum + $K4_CIKTI_ZIP (vars. /kaggle/working/runs_k4t01.zip)

kos on kosullari:
  * Kuyruk daha once kosulmussa (runs/kuyruklar/<ad>.KUYRUK.done) yeniden kosulmaz (kosum-izleme.md §2).
  * ON_KOSUL: tur1, tur1-h02, tur1-n5-h02: tur0 KUYRUK.done olmali ve durduruldu_asama bos olmali (kart H00: "Kirmizi
    bayrak -> INCELE acilir, tur 1 kuyrugu baslamaz"). Tur 2 (yeni oturum): tur1-n5-h03 / tur1-n5-h01 (H03/H01 karar asamasi 2)
    -> tur2-kapanis bitmis olmali (s2 olculmus); tur2-n5-h05 -> tur2-h05 bitmis ve DURMAMIS olmali.
    tur2-kapanis, tur2-h04, tur2-h05 BIRBIRINDEN bagimsizdir (biri DURURSA digerleri yine kosar; kart H04 'ayri kuyruk').
  * Sure: kalan oturum suresi (K3_SON_TARIH = baslangic + 11.4 sa) < 1.25 x tahmini kuyruk suresi + 10 dk ise
    kuyruk BASLATILMAZ (rc=75; yarim kuyruk yerine sonraki oturum). Kosum ici koruma: rakip_kos.py (rc=75).
Cikis kodu: kuyruk.py'nin rc'si (0 tamam, 1 bazi kosumlar basarisiz, 3 asama kapisi IHLAL) · 75 baslatilmadi
(sure) · 76 baslatilmadi (on kosul) · 77 zaten kosulmus.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[1]
SK = WS / "_sk"
sys.path.insert(0, str(WS / "scripts"))

# Tahmini kuyruk suresi (dk; hata-analizi §5.3 modeli + kosum basina ~0.7 dk baslatma; onbellek satiri ~0.5 dk)
TAHMINI_DK = {"tur0": 125, "tur1": 60, "tur1-h02": 30, "tur1-n5-h03": 17, "tur1-n5-h01": 18, "tur1-n5-h02": 17,
              # tur 2 (olculen: H02 ~294 s/kosum, H03/H01 ~500 s, duman ~35-50 s; kosum basina ~0.5 dk baslatma)
              "tur2-kapanis": 30, "tur2-h04": 30, "tur2-h05": 18, "tur2-n5-h05": 11}
# kuyruk -> (on kosul kuyrugu, durmamis olmali mi)
ON_KOSUL = {"tur1": ("tur0", True), "tur1-h02": ("tur0", True), "tur1-n5-h02": ("tur0", True),
            "tur1-n5-h03": ("tur2-kapanis", False), "tur1-n5-h01": ("tur2-kapanis", False),
            "tur2-n5-h05": ("tur2-h05", True)}
# kosul <KART>: kartin asama-1 (n=3) kurali (hipotezler/H0x.md 'Oldurme kurali'); esikler PUAN
KOSUL = {"H03": {"ref": "H00-k8", "incele_ort": 3.0, "incele_seed_fark": None, "incele_mutlak": 0.956},
         "H01": {"ref": "H00-k8", "incele_ort": 5.0, "incele_seed_fark": None, "incele_mutlak": 0.956},
         "H05": {"ref": "H02", "incele_ort": 2.5, "incele_seed_fark": 4.0, "incele_mutlak": 0.975}}


def sh(cmd):
    print("$ " + (cmd if isinstance(cmd, str) else " ".join(map(str, cmd))), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), cwd=str(WS)).returncode


def _done(ad):
    p = WS / "runs" / "kuyruklar" / f"{ad}.KUYRUK.done"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def ortam():
    import kaggle_k3
    return kaggle_k3.ortam() or 0


def veri():
    import kaggle_k3
    return kaggle_k3.veri() or 0


def eat():
    rc = sh([sys.executable, "-X", "utf8", "varyantlar/h02_eat_init/ckpt_hazirla.py", "--saglik"])
    if rc != 0:
        print("[kaggle_k4] UYARI: EAT agirligi hazirlanamadi -> tur1-h02 dumani IHLAL verecek; tur0/tur1 etkilenmez")
    return rc


def eat_ssl():
    rc = sh([sys.executable, "-X", "utf8", "varyantlar/h04_eat_ssl_init/ckpt_hazirla.py"])
    if rc != 0:
        print("[kaggle_k4] UYARI: H04 SSL agirligi hazirlanamadi / mekanik DUR -> yalniz tur2-h04 dumani IHLAL verir; "
              "tur2-kapanis ve tur2-h05 etkilenmez")
    return rc


def _degerler(varyant):
    """runs/ altindaki rc=0 kosumlardan varyant (veya <varyant>_onucus) -> {seed: val_acc_son_epoch}; tam kosum oncelikli."""
    out = {}
    for d in sorted((WS / "runs").glob("*/")):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cfg = json.loads(c.read_text(encoding="utf-8")); j = json.loads(dn.read_text(encoding="utf-8"))
        if cfg.get("varyant") not in (varyant, f"{varyant}_onucus") or j.get("rc") != 0:
            continue
        v = (j.get("metrics") or {}).get("val_acc_son_epoch")
        if v is not None and (cfg["varyant"] == varyant or str(cfg["seed"]) not in out):
            out[str(cfg["seed"])] = float(v)
    return out


def kosul(kart):
    """Kartin on-kayitli asama-1 (n=3, s0-s2) kurali. rc 0 = 'aksi halde -> asama 2' (n=5 kuyrugu kosulur);
    10 = OLDUR / TUT / INCELE (n=5 kosulmaz); 11 = veri eksik (kosulmaz).
    Degerler: once kuyruk/tur2-referans.json (tur01 olcumleri, kartlarin adlandirdigi run'lar), eksik seed bu oturumun
    runs/'undan (H03/H01 s2, H05 s0-s2)."""
    if kart not in KOSUL:
        print(f"[kosul] bilinmeyen kart {kart}"); return 2
    k = KOSUL[kart]
    ref = json.loads((WS / "kuyruk" / "tur2-referans.json").read_text(encoding="utf-8"))["degerler"]
    oturum = _degerler(kart)
    var = {s: ref.get(kart, {}).get(s, oturum.get(s)) for s in ("0", "1", "2")}
    eb = {s: ref[k["ref"]].get(s) for s in ("0", "1", "2")}
    if any(v is None for v in list(var.values()) + list(eb.values())):
        print(f"[kosul] {kart}: veri eksik var={var} ebeveyn={eb} -> n=5 kosulmaz"); return 11
    d = [100 * (var[s] - eb[s]) for s in ("0", "1", "2")]
    import statistics
    from scipy import stats
    ort = statistics.mean(d); sd = statistics.stdev(d)
    p = float(2 * stats.t.sf(abs(ort) / (sd / 3 ** 0.5), 2)) if sd > 0 else (0.0 if ort else 1.0)
    neden = []
    if ort > k["incele_ort"]:
        neden.append(f"D-bar {ort:+.2f} > +{k['incele_ort']}")
    if k["incele_seed_fark"] is not None and max(d) > k["incele_seed_fark"]:
        neden.append(f"seed farki {max(d):+.2f} > +{k['incele_seed_fark']}")
    if max(var.values()) >= k["incele_mutlak"]:
        neden.append(f"seed val_acc {max(var.values()):.4f} >= {k['incele_mutlak']}")
    if neden:
        karar = "INCELE (" + "; ".join(neden) + ")"
    elif ort <= 0:
        karar = "OLDUR (D-bar <= 0)"
    elif ort >= 0.5 and p < 0.05:
        karar = "TUT"
    else:
        karar = "ASAMA 2 (n=5)"
    print(f"[kosul] {kart} vs {k['ref']} (n=3; {var} vs {eb}): farklar {[round(x, 2) for x in d]} "
          f"D-bar {ort:+.2f} puan, p={p:.3f} -> {karar}")
    (WS / "sonuclar").mkdir(exist_ok=True)
    with open(WS / "sonuclar" / "kosul-tur2.log", "a", encoding="utf-8") as f:
        f.write(json.dumps({"zaman": time.strftime("%Y-%m-%dT%H:%M:%S"), "kart": kart, "var": var, "ebeveyn": eb,
                            "farklar_puan": d, "ort": ort, "p": p, "karar": karar}, ensure_ascii=False) + "\n")
    return 0 if karar.startswith("ASAMA 2") else 10


def kos(ad):
    for uz in (".jsonl", ".beklenti.json"):
        if not (WS / "kuyruk" / f"{ad}{uz}").exists():
            print(f"[kaggle_k4] HATA: kuyruk/{ad}{uz} yok -> ws_kod.zip eski surum")
            return 76
    if _done(ad) is not None:
        print(f"[kaggle_k4] {ad} zaten kosulmus (KUYRUK.done var) -> yeniden kosulmaz; yeni ad sefin isi")
        return 77
    if ad in ON_KOSUL:
        on, durmamis = ON_KOSUL[ad]
        t0 = _done(on)
        if t0 is None:
            print(f"[kaggle_k4] {ad} BASLATILMADI: on kosul kuyrugu {on} bitmemis/kosulmamis")
            return 76
        if durmamis and t0.get("durduruldu_asama") is not None:
            print(f"[kaggle_k4] {ad} BASLATILMADI: {on} asama {t0['durduruldu_asama']} kapisinda DURDU. Rapor: "
                  f"sonuclar/beklenti-{on}-asama{t0['durduruldu_asama']}.md")
            return 76
    os.environ.setdefault("ESC50_VERI_KOK", "/tmp/esc50_veri")
    if not os.environ.get("K3_SON_TARIH"):
        os.environ["K3_SON_TARIH"] = str(time.time() + 11.0 * 3600)
    kalan_dk = (float(os.environ["K3_SON_TARIH"]) - time.time()) / 60
    gerek = 1.25 * TAHMINI_DK.get(ad, 60) + 10
    print(f"[kaggle_k4] kuyruk {ad}: tahmini {TAHMINI_DK.get(ad, '?')} dk, kalan oturum {kalan_dk:.0f} dk")
    if kalan_dk < gerek:
        print(f"[kaggle_k4] {ad} BASLATILMADI: kalan {kalan_dk:.0f} dk < gereken {gerek:.0f} dk (12 sa korumasi). "
              f"Sonraki oturumda kosulur.")
        return 75
    t = time.time()
    rc = sh([sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "kos", ad, "--kademeli"])
    print(f"[kaggle_k4] kuyruk {ad} rc={rc} ({(time.time()-t)/60:.1f} dk) — 0 tamam · 1 bazi kosumlar basarisiz/ertelendi "
          f"· 3 asama kapisi IHLAL (KUYRUK-DURDU; rapor sonuclar/beklenti-{ad}-asama<k>.md)")
    return rc


def paketle():
    sh([sys.executable, str(SK / "kosum.py"), "--kok", str(WS), "durum", "--yetim-damgala"])
    sh([sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "liste"])
    hedef = Path(os.environ.get("K4_CIKTI_ZIP", "/kaggle/working/runs_k4t01.zip"))
    hedef.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(hedef, "w", zipfile.ZIP_DEFLATED) as z:
        for kok in ("runs", "onbellek", "sonuclar", "kuyruk", "env/kaggle"):
            for p in sorted((WS / kok).rglob("*")) if (WS / kok).exists() else []:
                rel = p.relative_to(WS).as_posix()
                if p.is_dir() or "/ckpt/" in f"/{rel}/" or p.suffix in (".pth", ".safetensors"):
                    continue
                z.write(p, rel); n += 1
        for tek in ("env/ast_ckpt_kaynak.json", "env/eat_ckpt_kaynak.json", "env/eat_ssl_ckpt_kaynak.json"):
            if (WS / tek).exists():
                z.write(WS / tek, tek.replace("env/", "env/kaggle/")); n += 1
    print(f"[kaggle_k4] {hedef} ({hedef.stat().st_size/1e6:.1f} MB, {n} dosya). WS KOKUNE acilir (runs/, onbellek/, "
          f"sonuclar/, kuyruk/, env/kaggle/).")
    if str(WS).startswith("/kaggle"):  # buyuk agirliklar Kaggle ciktisina girmesin
        for p in (WS / "rakip" / "ast" / "pretrained_models").glob("*.pth"):
            p.unlink()
        shutil.rmtree(WS / "data" / "hf_cache", ignore_errors=True)
    return 0


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("ortam", "veri", "eat", "eat_ssl", "kos", "kosul", "paketle") \
            or (sys.argv[1] in ("kos", "kosul") and len(sys.argv) != 3):
        print(__doc__); return 2
    k = sys.argv[1]
    if k == "kos":
        return kos(sys.argv[2])
    if k == "kosul":
        return kosul(sys.argv[2])
    return {"ortam": ortam, "veri": veri, "eat": eat, "eat_ssl": eat_ssl, "paketle": paketle}[k]() or 0


if __name__ == "__main__":
    sys.exit(main())

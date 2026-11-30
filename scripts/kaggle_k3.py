#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
kaggle_k3.py — K3 baseline'inin Kaggle (2xT4) defterindeki adimlari. Defter hucreleri yalniz bunu cagirir;
mantik burada oldugu icin yerelde de sinanabilir. WS kokunden calistirilir.

  python scripts/kaggle_k3.py ortam      # GPU dogrula (2 GPU), pinli paketler, sox, ortam raporu, pip freeze
  python scripts/kaggle_k3.py veri       # ESC-50 (commit 33c8ce9, hash dogrulamali) + 16 kHz + AudioSet ckpt
  python scripts/kaggle_k3.py kos        # $K3_KUYRUK --kademeli; onceki oturumdan devam ediyorsa kalan seed'ler
  python scripts/kaggle_k3.py paketle    # kosum.py durum + $K3_CIKTI_ZIP

Ortam degiskenleri: ESC50_VERI_KOK (vars. /tmp/esc50_veri), K3_SON_TARIH (unix sn; defterin ilk hucresi
oturum baslangici + 11.4 sa olarak ayarlar), K3_KUYRUK (vars. k3-baseline-v2; v1 'k3-baseline' asama 2'de OOM ile
durdu ve YENIDEN KOSULMAZ), K3_CIKTI_ZIP (vars. /kaggle/working/runs_k3v2.zip).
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
KUYRUK = os.environ.get("K3_KUYRUK", "k3-baseline-v2")
SEEDLER = ["0", "1", "2"]


def sh(cmd, check=False, **kw):
    print("$ " + (cmd if isinstance(cmd, str) else " ".join(map(str, cmd))), flush=True)
    r = subprocess.run(cmd, shell=isinstance(cmd, str), cwd=str(WS), **kw)
    if check and r.returncode != 0:
        raise SystemExit(f"KOMUT BASARISIZ rc={r.returncode}")
    return r.returncode


def veri_kok():
    return Path(os.environ.get("ESC50_VERI_KOK", "/tmp/esc50_veri"))


# ───────────────────────── ortam ─────────────────────────
def ortam():
    (WS / "env" / "kaggle").mkdir(parents=True, exist_ok=True)
    sh("nvidia-smi")
    sh("nvidia-smi --query-compute-apps=pid,used_memory --format=csv")
    import torch
    n = torch.cuda.device_count()
    print(f"torch {torch.__version__} cuda {torch.version.cuda} gpu_sayisi={n} "
          f"{[torch.cuda.get_device_name(i) for i in range(n)]}")
    if n != 2:
        raise SystemExit(f"HATA: 2 GPU bekleniyordu (Kaggle 'GPU T4 x2'), {n} bulundu. Accelerator ayarini duzelt. "
                         f"Batch 48 DataParallel kararinin onkosulu (orkestrasyon_durumu.md Kararlar).")
    # timm 0.4.5 resmi requirements.txt pini; AST kodu assert eder. --no-deps: Kaggle torch'una dokunma.
    sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "timm==0.4.5", "wget==3.2"], check=True)
    for paket, pip_ad in (("soundfile", "soundfile"), ("sklearn", "scikit-learn"), ("scipy", "scipy"),
                          ("safetensors", "safetensors")):
        try:
            __import__(paket)
        except ImportError:
            sh([sys.executable, "-m", "pip", "install", "-q", pip_ad], check=True)
    try:
        import torchaudio  # noqa: F401
    except ImportError:
        taban = torch.__version__.split("+")[0]
        print(f"torchaudio yok -> torchaudio=={taban} deneniyor")
        if sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", f"torchaudio=={taban}"]) != 0:
            raise SystemExit("HATA: torchaudio kurulamadi. KAGGLE-TALIMAT.md 'Sorun giderme' bolumune bak.")
    # prep_esc50.py 16 kHz'e sox ile iner -> ayni araci kur (yoksa koprü torchaudio'ya duser ve bunu kaydeder)
    if shutil.which("sox") is None:
        sh("apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y sox >/dev/null 2>&1")
    print("sox:", shutil.which("sox") or "YOK (torchaudio resample kullanilacak -> protokol farki kaydi)")
    sh([sys.executable, str(SK / "ortam_raporu.py"), "--cikti", "env/kaggle/ortam-kaggle.md",
        "--json", "env/kaggle/ortam-kaggle.json"])
    with open(WS / "env" / "kaggle" / "requirements-kaggle.lock", "w", encoding="utf-8") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, cwd=str(WS))
    sh([sys.executable, "-c", "import timm, torchaudio, torch; import torchaudio.compliance.kaldi; "
        "print('timm', timm.__version__, 'torchaudio', torchaudio.__version__, 'torch', torch.__version__)"], check=True)
    r = subprocess.run(["git", "-C", "rakip/ast", "rev-parse", "HEAD"], cwd=str(WS), capture_output=True, text=True)
    print("rakip commit:", r.stdout.strip() or r.stderr.strip())


# ───────────────────────── veri ─────────────────────────
def veri():
    vk = veri_kok()
    vk.mkdir(parents=True, exist_ok=True)
    if not (vk / "ESC-50-master" / "audio").exists():
        rc = sh([sys.executable, "-X", "utf8", "scripts/veri_hazirla.py", "--hedef", str(vk), "--zip-sil",
                 "--json", str(WS / "env" / "kaggle" / "data_manifest_kaggle.json")])
    else:
        rc = sh([sys.executable, "-X", "utf8", "scripts/veri_hazirla.py", "--hedef", str(vk), "--indirme-atla",
                 "--json", str(WS / "env" / "kaggle" / "data_manifest_kaggle.json")])
    if rc != 0:
        raise SystemExit(f"HATA: veri_hazirla.py rc={rc} (hash/split parmak izi dogrulanamadi) -> DUR")
    os.environ["ESC50_VERI_KOK"] = str(vk)
    if sh([sys.executable, "scripts/ast_ckpt_hazirla.py"]) != 0:
        raise SystemExit("HATA: AudioSet checkpoint hazirlanamadi")
    if sh([sys.executable, "scripts/rakip_kos.py", "--sadece-hazirla", "--veri-kok", str(vk)]) != 0:
        raise SystemExit("HATA: 16 kHz hazirligi basarisiz")


# ───────────────────────── kos ─────────────────────────
def _done(ad):
    p = WS / "runs" / "kuyruklar" / f"{ad}.KUYRUK.done"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _basarili_seedler():
    out = set()
    for d in (WS / "runs").glob("*/"):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cj, dj = json.loads(c.read_text(encoding="utf-8")), json.loads(dn.read_text(encoding="utf-8"))
        if (str(cj.get("kuyruk", "")).startswith(KUYRUK) and cj.get("varyant") == "baseline" and dj.get("rc") == 0
                and "acc_ast_protokol" in (dj.get("metrics") or {})):
            out.add(str(cj.get("seed")))
    return out


def _yeni_ad(onek):
    i = 1
    while (WS / "kuyruk" / f"{onek}{i}.jsonl").exists():
        i += 1
    return f"{onek}{i}"


def _kos(ad, kademeli):
    cmd = [sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "kos", ad] + (["--kademeli"] if kademeli else [])
    rc = sh(cmd)
    print(f"[kaggle_k3] kuyruk {ad} rc={rc} (0 tamam, 1 bazi kosumlar basarisiz/ertelendi, 3 asama kapisi IHLAL)")
    return rc


def kos():
    for uz in (".jsonl", ".beklenti.json"):
        if not (WS / "kuyruk" / f"{KUYRUK}{uz}").exists():
            raise SystemExit(f"HATA: kuyruk/{KUYRUK}{uz} yok -> ws_kod.zip eski surum (Dataset'i yeni zip ile guncelle)")
    print(f"[kaggle_k3] kuyruk: {KUYRUK}")
    os.environ.setdefault("ESC50_VERI_KOK", str(veri_kok()))
    if not os.environ.get("K3_SON_TARIH"):
        os.environ["K3_SON_TARIH"] = str(time.time() + 11.0 * 3600)
    print(f"[kaggle_k3] son tarih: {time.ctime(float(os.environ['K3_SON_TARIH']))}")
    ana = _done(KUYRUK)
    baslat = WS / "runs" / "kuyruklar" / f"{KUYRUK}.baslat.json"
    if ana is None and not baslat.exists():
        return _kos(KUYRUK, kademeli=True)
    if ana is None:
        # onceki oturum kuyruk damgasi yazamadan oldu: ayni ad yeniden kosulmaz (kosum-izleme.md §2)
        ad = _yeni_ad(f"{KUYRUK}-r")
        shutil.copy2(WS / "kuyruk" / f"{KUYRUK}.jsonl", WS / "kuyruk" / f"{ad}.jsonl")
        shutil.copy2(WS / "kuyruk" / f"{KUYRUK}.beklenti.json", WS / "kuyruk" / f"{ad}.beklenti.json")  # ayni on-kayit, bayt bayt
        print(f"[kaggle_k3] {KUYRUK} damgasiz kalmis -> ayni satirlar ve AYNI on-kayitli beklentiyle {ad} (kademeli)")
        return _kos(ad, kademeli=True)
    if ana.get("durduruldu_asama") is not None and ana["durduruldu_asama"] in (1, 2):
        print(f"[kaggle_k3] {KUYRUK} asama {ana['durduruldu_asama']} beklenti kapisinda DURMUS -> tam kosum yok. "
              f"Sef teshis etmeli (sonuclar/beklenti-{KUYRUK}-asama{ana['durduruldu_asama']}.md). Yeni kuyruk sefin isi.")
        return 3
    kapilar = {k["asama"]: k["rc"] for k in ana.get("kapi_raporlari", [])}
    if not (kapilar.get(1) in (0, 1) and kapilar.get(2) in (0, 1)):
        print(f"[kaggle_k3] asama 1/2 kapisi gecilmis gorunmuyor ({kapilar}) -> devam edilmez")
        return 3
    kalan = [s for s in SEEDLER if s not in _basarili_seedler()]
    if not kalan:
        print("[kaggle_k3] 3 seed'in tamami basarili -> kosulacak bir sey yok")
        return 0
    satirlar = [json.loads(x) for x in (WS / "kuyruk" / f"{KUYRUK}.jsonl").read_text(encoding="utf-8").splitlines()
                if x.strip() and not x.startswith("#")]
    sec = [j for j in satirlar if int(j.get("asama", 3)) == 3 and str(j["seed"]) in kalan]
    ad = _yeni_ad(f"{KUYRUK}-devam")
    with open(WS / "kuyruk" / f"{ad}.jsonl", "w", encoding="utf-8") as f:
        for j in sec:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    print(f"[kaggle_k3] devam: kalan seed'ler {kalan} -> {ad} (asama 3 satirlari {KUYRUK}.jsonl'dan birebir; "
          f"asama 1-2 kapilari {KUYRUK}'ta gecildi; tamamlanan foldlar onbellekten)")
    return _kos(ad, kademeli=False)


# ───────────────────────── paketle ─────────────────────────
def paketle():
    sh([sys.executable, str(SK / "kosum.py"), "--kok", str(WS), "durum", "--yetim-damgala"])
    sh([sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "liste"])
    hedef = Path(os.environ.get("K3_CIKTI_ZIP", "/kaggle/working/runs_k3v2.zip"))
    hedef.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(hedef, "w", zipfile.ZIP_DEFLATED) as z:
        for kok in ("runs", "onbellek", "sonuclar", "kuyruk", "env/kaggle"):
            for p in sorted((WS / kok).rglob("*")) if (WS / kok).exists() else []:
                rel = p.relative_to(WS).as_posix()
                if p.is_dir() or "/ckpt/" in f"/{rel}/" or p.suffix == ".pth":
                    continue
                z.write(p, rel); n += 1
        for tek in ("env/ast_ckpt_kaynak.json",):
            if (WS / tek).exists():
                z.write(WS / tek, tek); n += 1
    print(f"[kaggle_k3] {hedef} ({hedef.stat().st_size/1e6:.1f} MB, {n} dosya). WS KOKUNE acilir (runs/, onbellek/, "
          f"sonuclar/, kuyruk/, env/kaggle/).")
    # cikti klasorunu hafiflet: buyuk agirliklar Kaggle ciktisina girmesin (yalniz Kaggle'da)
    if not str(WS).startswith("/kaggle"):
        return
    for p in (WS / "rakip" / "ast" / "pretrained_models").glob("*.pth"):
        p.unlink()
    shutil.rmtree(WS / "data" / "hf_cache", ignore_errors=True)


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("ortam", "veri", "kos", "paketle"):
        print(__doc__); return 2
    return {"ortam": ortam, "veri": veri, "kos": kos, "paketle": paketle}[sys.argv[1]]() or 0


if __name__ == "__main__":
    sys.exit(main())

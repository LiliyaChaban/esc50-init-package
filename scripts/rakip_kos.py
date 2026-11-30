#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rakip_kos.py — K3 metrik koprusu: resmi AST-P ESC-50 tarifini (YuanGongND/ast@31088be,
egs/esc50/run_esc.sh) rakip koduna dokunmadan kosar, ciktilarini (result.csv, predictions_*.csv,
get_esc_result.py) ayristirir ve {RUN_DIR}/metrics.json'a standart sozluk yazar.

  python scripts/rakip_kos.py --seed 0 --folds 1-5 --protokol cv5 --cikti {RUN_DIR}/metrics.json
  python scripts/rakip_kos.py --seed 0 --duman   --cikti {RUN_DIR}/metrics.json   # fold1, 1 epoch
  python scripts/rakip_kos.py --seed 0 --duman --duman-epoch 2 --cikti ...          # fold1, 2 epoch (epoch gecisi; k3-baseline-v2)
  python scripts/rakip_kos.py --seed 0 --onucus  --cikti {RUN_DIR}/metrics.json   # fold1, tam 25 epoch
  python scripts/rakip_kos.py --seed 0 --protokol dev --cikti {RUN_DIR}/metrics.json  # K4: fold1-3/val fold4
  python scripts/rakip_kos.py --sadece-hazirla                                     # 16k + checkpoint
  python scripts/rakip_kos.py --seed 0 --yerel-akis --cikti X/metrics.json          # CPU akis testi (OLCUM DEGIL)

Protokoller
  cv5 : resmi 5-fold; egitim = diger 4 fold, degerlendirme = fold F (AST'nin --data-val'i; literaturdeki
        "validation" = test fold). Bu bir BASELINE REPLIKASYONUDUR: sabit tarif, arama yok.
        metrics.json: acc_ast_protokol (get_esc_result.py: 5 fold ortalamasinda en iyi epoch — TEST-SECIMLI,
        yalniz replikasyon kapisi/literatur kiyasi), acc_son_epoch (25. epoch; temiz metrik), fold basina ikisi.
  dev : data/splits/dev_split.csv; egitim fold1-3, degerlendirme = ic_val fold4; kilitli_test (fold5)
        HIC yuklenmez/degerlendirilmez. metrics.json: val_acc (= son epoch), val_acc_en_iyi(+_epoch).
        --egitim-csv ile egitim satirlari bir lowres_k*_dev.csv'den alinabilir (K4 veri-verimli kollar).

Tohum: AST tohum ayarlamaz. Fold F icin alt surec tohumu = seed*1000+F (random/numpy/torch/cuda).
Yeniden baslatilabilirlik: tamamlanan her fold onbellek/fold/<imza>/s<seed>/fold<F>/ altina yazilir;
ayni imzayla (tarif+veri+ckpt+commit) yeniden kosuldugunda fold yeniden egitilmez (Kaggle 12 sa siniri).
--son-tarih / K3_SON_TARIH (unix sn): yeni fold baslamadan once kalan sure tahmini fold suresinden azsa
kosum rc=75 ile ERTELENIR (metrics.json yazilmaz; tamamlanan foldlar onbellekte kalir).

Y5 (bellek; sayisal etki yok, rakip/YAMALAR.md): alt surec ortamina PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
konur (K3_Y5_KAPALI=1 ile kapatilir; yalniz teshis icin). ast_baslat.py validate sonrasi empty_cache yapar ve epoch basina
GPU tepe bellegini olcer -> metrics.json mem_tepe_gib_gpuN / mem_rezerve_tepe_gib_gpuN. YEDEK (vars. KAPALI):
--deg-batch N veya K3_DEG_BATCH=N -> degerlendirme batch'i N (run.py: batch*2=96); acilirsa metrics.deg_batch_sapmasi=1.

K4 varyantlari (--varyant; verilmezse davranis ve onbellek imzasi K3 ile AYNI):
  h01_softce : kart H01. ast_baslat.py V1 — traintest.py:129 olasilik hedefli CE (bellekte tek satir;
               varyantlar/h01_mixup05_softce/softce.diff). mixup=0'da matematiksel olarak ozdes.
  h02_eat    : kart H02. ast_baslat.py V2 — models.ASTModel -> varyantlar/h02_eat_init/eat_adaptor.py (EAT-base
               AS-2M, HF worstchan/EAT-base_epoch30_finetune_AS2M @60d61e8b, sha256 pinli); dataset_mean/std
               -4.268/4.569 (kart H02). Agirlik yoksa varyantlar/h02_eat_init/ckpt_hazirla.py cagrilir ($EAT_CKPT).
  h04_eat_ssl: kart H04 (tur 2). h02_eat ile AYNI adaptor/kod/normalizasyon (-4.268/4.569); TEK fark init ckpt'i:
               HF worstchan/EAT-base_epoch30_pretrain @6eb95936 (SSL-only, sha256 8623072d…; varyantlar/h04_eat_ssl_init/
               KAYNAK.json). Agirlik/kayit yoksa varyantlar/h04_eat_ssl_init/ckpt_hazirla.py ($EAT_SSL_CKPT; $EAT_CKPT
               KULLANILMAZ). Her kosumda dosya sha256 = pin ve parmak izi != H02 ckpt'i denetlenir (degilse rc=2).
  --eat-norm {as2m,esc50}: kart H05 (tur 2). YALNIZ --varyant h02_eat ile (baska varyantla verilirse rc=2).
               as2m (vars.) = H02 davranisi (-4.268/4.569); esc50 = EAT yazarlarinin ESC-50 yolu (-6.627/5.359,
               cwx-worst-one/EAT@06c1c34 data/raw_audio_dataset.py:418-421; varyantlar/h05_eat_escnorm/KAYNAK.json).
               dataset_mean/std AYAR_IZINLI'de DEGIL (AST koluna uygulanamaz).
  Koruma (kart H01 uygulama notu): mixup>0 ∧ loss=CE ∧ varyant!=h01_softce -> rc=2 (AST'de karisik etiket
  `argmax(labels.long())` ile 0='dog' olur; bkz. hipotezler/H01.md).
  varyant onbellek imzasina girer (h02/h04'te ayrica ckpt tensor parmak izi + sha256 + kod sha256'si; h04'te SSL
  ckpt'inin KENDI parmak izi; esc50 normalizasyonu ayrica 'eat_norm' olarak). --eat-norm verilmez/as2m ise h02 imzasi
  tur 1 ile BIREBIR aynidir (onbellek gecerli kalir).
  --sadece-imza: egitim yok; onbellek imzasini ve kaynagini yazdirir (yerel imza testi; CUDA gerekmez).
  metrics.json ek anahtarlar: varyant, m4_testsiz (=1; M4 makine denetimi), param_egitilebilir,
  (h02/h04) eat_bas_disi_eksik / eat_bas_disi_artan / eat_belirtec_sayisi / eat_ckpt_anahtar_sayisi /
  eat_yuklenen_tensor / eat_artan_sayisi / eat_ckpt_sha256 / eat_ckpt_parmakizi / eat_dataset_mean / eat_dataset_std /
  eat_norm / eat_ckpt_h02_parmakizi_ayni (0/1).

K5 finali (hipotezler/K5-final.md; verilmezse davranis ve onbellek imzasi yukaridakiyle AYNI):
  --lowres-k K  : (yalniz cv5 + --test-kilidi) fold F'nin egitim satirlari data/splits/lowres_k{K}_s{seed}_fold{F}.csv
                  (fold F disindaki 4 fold'dan sinif basina K klip); degerlendirme = resmi test fold'u F (400).
                  Dogrulama: satirlar cv5_fold{F} egitim kumesinin alt kumesi, fold F yok, 50*K satir, sinif basina K,
                  csv'nin k/seed sutunlari = K/seed. Imzaya lowres_k + fold csv sha256'lari girer.
  --test-kilidi : K5 test kilidi. Kosul: hipotezler/ONKAYIT-K5.sha256'daki her dosyanin hash'i tutmali (on-kayit
                  bozulmamis); degilse rc=2. metrics.json'da acc_* anahtarlari test_acc_* olur (deney-sozlesmesi
                  'test_<metrik>'), test_kilidi=1, m4_testsiz=0. Varyant adi kuyrukta '-test' ile biter.
  --ses16-donuk DIR ($ESC50_SES16_DONUK): dondurulmus 16 kHz paketi (scripts/ses16_donuk.py; DIR/MANIFEST_audio16k.json +
                  DIR/audio_16k/). Her kosum basinda 2000 dosyanin sha256'si manifestle (ve --ses16-pin / $ESC50_SES16_PIN
                  verilirse pin ile) karsilastirilir; tutmazsa rc=2. hazirla_16k (sox) CAGRILMAZ.
  --ses16-donuk-zorunlu: dondurulmus paket verilmemisse rc=2 (oturum ici sox'a sessiz dusus yok).
  --adim-fold-basi: progress.json 'adim' her fold'da 0'dan baslar (kosum.py --kural min_adim her fold'un ilk
                  epoch'larini korusun; k=4'te AST ep1 acc 0.06-0.08 < 0.10). Sayisal etki yok.
  metrics.json ek: lowres_k, egitim_klip_sayisi, ses16_donuk, ses16_parmakizi (ilk 16), test_kilidi.

H06 (test sonrasi tanisal, adim-esit cizelge; hipotezler/H06.md). Cizelge degisikligi YALNIZ --ayar ile (n-epochs,
  lrscheduler_start, lrscheduler_step; AYAR_IZINLI'de zaten var, tarif uzerinden imzaya girer). Bu surumde eklenenler
  geriye uyumludur — onbellek imzasi DEGISMEZ, sayisal etki yok:
  --son-tarih-pay P (vars. 1.15 = onceki davranis): --son-tarih denetiminde 'kalan < tahmin x P' -> rc=75. H06 kuyrugu
                  1.2 verir (kart: 'gecen sure + 1.2 x satir kestirimi > T_max -> yeni satir baslamaz').
  metrics.json ek anahtarlar (mekanik kanit; kart H06 'Mekanik DUR'): lr_ilk_epoch, lr_son_epoch, lr_bozunma_sayisi,
                  lr_ilk_bozunma_epoch, lr_ep35 (E>=35), adim_per_epoch, adim_toplam (E x adim/epoch), adim_sayilan
                  (tek bolumlu kosum: ast_baslat'in saydigi egitim adimi), run_n_epochs / run_lrscheduler_start /
                  run_lrscheduler_step / run_lrscheduler_decay (run.py'ye GERCEKTEN verilen argumanlar, bilgi.run_args),
                  tarif_sapmasi_n (--ayar anahtar sayisi).

Cikis kodlari: 0 tamam · 2 kurulum/girdi hatasi · 3 egitim alt sureci basarisiz / sonuc eksik · 75 ertelendi.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

WS = Path(__file__).resolve().parents[1]
RAKIP = WS / "rakip" / "ast"
PIN_COMMIT = "31088be8a3f6ef96416145c4b8d43c81f99eba7a"
ETIKET_CSV = RAKIP / "egs" / "esc50" / "data" / "esc_class_labels_indices.csv"
CKPT = RAKIP / "pretrained_models" / "audioset_10_10_0.4593.pth"

# egs/esc50/run_esc.sh @31088be — birebir (imagenetpretrain=True, audiosetpretrain=True -> lr=1e-5)
TARIF = {
    "model": "ast", "dataset": "esc50", "n_class": 50,
    "lr": 1e-5, "n-epochs": 25, "batch-size": 48, "save_model": False,
    "freqm": 24, "timem": 96, "mixup": 0, "bal": "none",
    "tstride": 10, "fstride": 10, "imagenet_pretrain": True, "audioset_pretrain": True,
    "metrics": "acc", "loss": "CE", "warmup": False,
    "lrscheduler_start": 5, "lrscheduler_step": 1, "lrscheduler_decay": 0.85,
    "dataset_mean": -6.6268077, "dataset_std": 5.358466, "audio_length": 512, "noise": False,
}
AYAR_IZINLI = {"lr", "n-epochs", "batch-size", "freqm", "timem", "mixup", "lrscheduler_start",
               "lrscheduler_step", "lrscheduler_decay", "imagenet_pretrain", "audioset_pretrain", "noise"}
VARYANT_DIZIN = {"h01_softce": WS / "varyantlar" / "h01_mixup05_softce",
                 "h02_eat": WS / "varyantlar" / "h02_eat_init",
                 "h04_eat_ssl": WS / "varyantlar" / "h04_eat_ssl_init"}
EAT_VARYANTLAR = ("h02_eat", "h04_eat_ssl")  # ayni adaptor (varyantlar/h02_eat_init/eat_adaptor.py)
EAT_NORM = (-4.268, 4.569)  # kart H02: EAT HF model karti / EAT veri kodu AS normalizasyonu
EAT_NORM_ESC50 = (-6.627, 5.359)  # kart H05: cwx-worst-one/EAT@06c1c34 data/raw_audio_dataset.py:418-421 (birebir)
EAT_KAYIT = {"h02_eat": WS / "env" / "eat_ckpt_kaynak.json", "h04_eat_ssl": WS / "env" / "eat_ssl_ckpt_kaynak.json"}
EAT_HAZIRLA = {"h02_eat": VARYANT_DIZIN["h02_eat"] / "ckpt_hazirla.py",
               "h04_eat_ssl": VARYANT_DIZIN["h04_eat_ssl"] / "ckpt_hazirla.py"}


def eat_ckpt_yol(varyant="h02_eat"):
    if varyant == "h04_eat_ssl":  # ayri ortam degiskeni: $EAT_CKPT yanlislikla H04'e H02 ckpt'ini vermesin
        e = os.environ.get("EAT_SSL_CKPT")
        if e:
            return Path(e)
        k = json.loads((VARYANT_DIZIN["h04_eat_ssl"] / "KAYNAK.json").read_text(encoding="utf-8"))
        return WS / "data" / "hf_cache" / "eat" / k["hf_rev"] / k["dosya"]
    e = os.environ.get("EAT_CKPT")
    if e:
        return Path(e)
    kaynak = json.loads((VARYANT_DIZIN["h02_eat"] / "eat_kod" / "KAYNAK.json").read_text(encoding="utf-8"))
    return WS / "data" / "hf_cache" / "eat" / kaynak["hf_rev"] / kaynak["agirlik"]["dosya"]


def varyant_imza(varyant, eat_norm=None):
    """Varyanta ozgu, sonucu etkileyen girdilerin parmak izi (onbellek imzasina girer).
    h02_eat + eat_norm None/'as2m' -> tur 1 ile birebir ayni sozluk (onbellek gecerli kalir)."""
    if varyant == "h01_softce":
        d = VARYANT_DIZIN[varyant] / "softce.diff"
        return {"softce_diff_sha256": hashlib.sha256(d.read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    if varyant in EAT_VARYANTLAR:
        kd = VARYANT_DIZIN["h02_eat"]  # kod + adaptor H02'nin (H04 kart: 'model kodu yeniden alinmaz')
        kaynak = json.loads((kd / "eat_kod" / "KAYNAK.json").read_text(encoding="utf-8"))
        bilgi = json.loads(EAT_KAYIT[varyant].read_text(encoding="utf-8"))
        d = {"eat_ckpt_tensor_parmakizi": bilgi.get("tensor_parmakizi"), "eat_ckpt_sha256": bilgi.get("dosya_sha256"),
             "eat_kod_sha256": {k: kaynak["sha256"][k] for k in kaynak["calisma_zamaninda_import_edilen"]},
             "eat_adaptor_sha256": hashlib.sha256((kd / "eat_adaptor.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
        if varyant == "h04_eat_ssl":
            d["eat_ckpt_rol"] = "ssl_only_pretrain"
            d["eat_ckpt_hf"] = f"{bilgi.get('hf_repo')}@{bilgi.get('hf_rev')}"
        if eat_norm == "esc50":
            d["eat_norm"] = "esc50"
            d["eat_norm_degerleri"] = list(EAT_NORM_ESC50)
        return d
    return {}


def eat_ckpt_denetle(varyant, yol: Path):
    """H04 kosum basi: dosya = pin (sha256 + boyut), kayit parmak izi != H02 ckpt'i, anahtar eslemesi temiz."""
    k = json.loads((VARYANT_DIZIN[varyant] / "KAYNAK.json").read_text(encoding="utf-8"))
    b = json.loads(EAT_KAYIT[varyant].read_text(encoding="utf-8"))
    hatalar = []
    if yol.stat().st_size != k["boyut"]:
        hatalar.append(f"boyut {yol.stat().st_size} != {k['boyut']}")
    sha = sha256_dosya(yol)
    if sha != k["sha256"] or b.get("dosya_sha256") != k["sha256"]:
        hatalar.append(f"sha256 dosya {sha[:16]} / kayit {str(b.get('dosya_sha256'))[:16]} != pin {k['sha256'][:16]}")
    if b.get("tensor_parmakizi") in (None, k["beklenen"]["h02_tensor_parmakizi_DEGIL"]):
        hatalar.append(f"tensor parmak izi {b.get('tensor_parmakizi')} (yok ya da H02 ckpt'i)")
    if b.get("mekanik_dur"):
        hatalar.append(f"ckpt_hazirla mekanik DUR: {b['mekanik_dur']}")
    return sha, hatalar


def _ebeveyn_olunce_ol():
    """Linux: kosum.py rakip_kos'u (zaman siniri / --kural ile) oldurdugunde egitim alt sureci yetim kalip
    GPU'yu isgal etmesin -> PR_SET_PDEATHSIG=SIGKILL."""
    try:
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG = 1
    except Exception:
        pass


def log(m):
    print(f"[rakip_kos {datetime.now():%H:%M:%S}] {m}", flush=True)


def sha256_dosya(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomik_json(yol: Path, veri, indent=2):
    yol.parent.mkdir(parents=True, exist_ok=True)
    tmp = yol.with_name(yol.name + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=indent), encoding="utf-8")
    os.replace(tmp, yol)


# ───────────────────────── rakip pin / dokunulmazlik ─────────────────────────
def rakip_dogrula():
    """R1/R2: commit pin ve izlenen dosyalarda degisiklik yok."""
    sonuc = {"commit": None, "temiz": None}
    if not (RAKIP / "src" / "run.py").exists():
        raise SystemExit(f"HATA: rakip kodu yok: {RAKIP} (WS/rakip/KURULUM.md)")
    try:
        c = subprocess.run(["git", "-C", str(RAKIP), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        if c.returncode == 0:
            sonuc["commit"] = c.stdout.strip()
            s = subprocess.run(["git", "-C", str(RAKIP), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=60)
            sonuc["temiz"] = (s.returncode == 0 and s.stdout.strip() == "")
            sonuc["degisen"] = s.stdout.strip().splitlines()[:10]
    except (OSError, subprocess.TimeoutExpired):
        pass
    if sonuc["commit"] is not None and sonuc["commit"] != PIN_COMMIT:
        raise SystemExit(f"HATA (R1): rakip commit {sonuc['commit']} != pin {PIN_COMMIT}")
    if sonuc["temiz"] is False:
        raise SystemExit(f"HATA (R2): rakip izlenen dosyalari degismis: {sonuc.get('degisen')}")
    if sonuc["commit"] is None:
        log("UYARI: rakip/ast git deposu degil; commit dogrulanamadi (ws_kod.zip .git icermeli)")
    return sonuc


# ───────────────────────── veri: 16 kHz + AST json ─────────────────────────
def veri_kok_bul(arg):
    k = Path(arg or os.environ.get("ESC50_VERI_KOK") or (WS / "data"))
    if not k.is_absolute():
        k = WS / k
    return k


def hazirla_16k(veri_kok: Path, arac_tercih="oto"):
    """prep_esc50.py esdegeri: `sox <wav> -r 16000 <out>` (sox varsa birebir), yoksa torchaudio resample."""
    ana = veri_kok / "ESC-50-master"
    src, dst = ana / "audio", ana / "audio_16k"
    isaret = dst / ".hazir.json"
    if isaret.exists():
        b = json.loads(isaret.read_text(encoding="utf-8"))
        if b.get("n") == 2000 and len(list(dst.glob("*.wav"))) == 2000:
            return b
        log("audio_16k isareti tutarsiz -> yeniden uretiliyor")
    wavlar = sorted(src.glob("*.wav"))
    if len(wavlar) != 2000:
        raise SystemExit(f"HATA: {src} altinda 2000 wav bekleniyordu, {len(wavlar)} var "
                         f"(once: python scripts/veri_hazirla.py --hedef {veri_kok})")
    dst.mkdir(parents=True, exist_ok=True)
    sox = shutil.which("sox")
    arac = "sox" if (sox and arac_tercih in ("oto", "sox")) else "torchaudio"
    if arac_tercih == "sox" and not sox:
        raise SystemExit("HATA: --resample sox istendi ama sox yok (apt-get install -y sox)")
    t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor
    if arac == "sox":
        surum = subprocess.run([sox, "--version"], capture_output=True, text=True).stdout.strip()

        def tek(w):
            r = subprocess.run([sox, str(w), "-r", "16000", str(dst / w.name)], capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"sox hata {w.name}: {r.stderr[:200]}")
        with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as ex:
            list(ex.map(tek, wavlar))
    else:
        import numpy as np
        import soundfile as sf
        import torch
        import torchaudio
        surum = f"torchaudio {torchaudio.__version__} functional.resample (sinc_interp_hann, varsayilan)"

        def tek(w):
            x, sr = sf.read(str(w), dtype="float32", always_2d=True)
            y = torchaudio.functional.resample(torch.from_numpy(x.T.copy()), sr, 16000)
            q = np.clip(np.round(y.numpy().T * 32768.0), -32768, 32767).astype(np.int16)
            sf.write(str(dst / w.name), q, 16000, subtype="PCM_16")
        with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as ex:
            list(ex.map(tek, wavlar))
    h = hashlib.sha256()
    for w in sorted(dst.glob("*.wav")):
        h.update(w.name.encode()); h.update(sha256_dosya(w).encode())
    b = {"arac": arac, "surum": surum, "n": len(list(dst.glob("*.wav"))), "parmakizi": h.hexdigest(),
         "sure_sn": round(time.time() - t0, 1), "zaman": datetime.now().isoformat(timespec="seconds"),
         "komut": "sox <in.wav> -r 16000 <out.wav> (prep_esc50.py ile ayni)" if arac == "sox" else surum}
    atomik_json(isaret, b)
    log(f"audio_16k hazir: {b['n']} dosya, arac={arac}, {b['sure_sn']}s, parmakizi={b['parmakizi'][:16]}")
    return b


def ses16_donuk_hazirla(dizin: Path, pin_yol):
    """K5: dondurulmus 16 kHz paketi dogrula -> (b16 sozlugu, audio16 dizini). Basarisizsa SystemExit (rc=2)."""
    sys.path.insert(0, str(WS / "scripts"))
    import ses16_donuk as S
    pin = None
    if pin_yol:
        pp = Path(pin_yol) if Path(pin_yol).is_absolute() else WS / pin_yol
        if not pp.exists():
            log(f"HATA: ses16 pin dosyasi yok: {pp}")
            raise SystemExit(2)
        pin = json.loads(pp.read_text(encoding="utf-8"))
    t0 = time.time()
    tamam, bilgi = S.dogrula(dizin, pin, sessiz=True)
    if not tamam:
        log(f"HATA (DUR): dondurulmus 16 kHz paketi dogrulanamadi: {bilgi['hatalar']}")
        raise SystemExit(2)
    b16 = {"arac": bilgi.get("arac") or "?", "surum": bilgi.get("surum"), "n": bilgi["n"],
           "parmakizi": bilgi["parmakizi"], "donuk": True, "donuk_dizin": str(dizin),
           "manifest_sha256": bilgi["manifest_sha256"], "uretim": bilgi.get("uretim"),
           "pin_parmakizi": bilgi.get("pin_parmakizi"), "dogrulama_sn": round(time.time() - t0, 1)}
    log(f"ses16 DONUK dogrulandi: {dizin} n={b16['n']} parmakizi {b16['parmakizi'][:16]} arac={b16['arac']}"
        + (f" pin=OK" if pin else " (pin yok)") + f" ({b16['dogrulama_sn']} s)")
    return b16, dizin / S.SES_DIZIN


def onkayit_k5_dogrula():
    """K5 test kilidi on kosulu: hipotezler/ONKAYIT-K5.sha256'daki her dosya hash'i tutuyor mu."""
    p = WS / "hipotezler" / "ONKAYIT-K5.sha256"
    if not p.exists():
        return False, [f"{p.relative_to(WS).as_posix()} yok (on-kayit yapilmamis)"], {}
    hatalar, tutan = [], {}
    for satir in p.read_text(encoding="utf-8").splitlines():
        satir = satir.strip()
        if not satir or satir.startswith("#"):
            continue
        h, _, ad = satir.partition(" ")
        ad = ad.strip().lstrip("*")
        f = WS / ad
        if not f.exists():
            hatalar.append(f"{ad} yok")
            continue
        g = hashlib.sha256(f.read_bytes()).hexdigest()
        if g != h:
            hatalar.append(f"{ad}: {g[:12]} != on-kayit {h[:12]}")
        else:
            tutan[ad] = h
    if not tutan and not hatalar:
        hatalar.append("ONKAYIT-K5.sha256 bos")
    return not hatalar, hatalar, tutan


def etiket_haritasi():
    """prep_esc50.py ile ayni: display_name -> index (esc_class_labels_indices.csv)."""
    harita, adlar = {}, {}
    with open(ETIKET_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            harita[r["display_name"]] = int(r["index"])
            adlar[int(r["index"])] = r["display_name"]
    return harita, adlar


def split_oku(yol: Path):
    with open(yol, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ast_json_yaz(satirlar, audio16: Path, harita, yol: Path):
    """AST datafile: {"data":[{"wav":..., "labels":"/m/07rwjNN"}]} — sira esc50.csv (dosya adi) sirasi."""
    satirlar = sorted(satirlar, key=lambda r: r["filename"])
    veri = [{"wav": str(audio16 / r["filename"]), "labels": "/m/07rwj" + str(harita[r["category"]]).zfill(2)}
            for r in satirlar]
    atomik_json(yol, {"data": veri}, indent=1)
    return satirlar


# ───────────────────────── yardimcilar ─────────────────────────
def fold_listesi(s: str):
    out = []
    for parca in s.split(","):
        if "-" in parca:
            a, b = parca.split("-")
            out += list(range(int(a), int(b) + 1))
        elif parca.strip():
            out.append(int(parca))
    if not out or any(f < 1 or f > 5 for f in out):
        raise SystemExit(f"HATA: gecersiz fold listesi: {s}")
    return out


def run_args(tarif, tr_json, te_json, exp_dir, workers):
    t = tarif
    b = lambda v: "True" if v else "False"  # noqa: E731
    return ["--model", t["model"], "--dataset", t["dataset"],
            "--data-train", str(tr_json), "--data-val", str(te_json), "--exp-dir", str(exp_dir),
            "--label-csv", "./data/esc_class_labels_indices.csv", "--n_class", str(t["n_class"]),
            "--lr", str(t["lr"]), "--n-epochs", str(t["n-epochs"]), "--batch-size", str(t["batch-size"]),
            "--save_model", b(t["save_model"]),
            "--freqm", str(t["freqm"]), "--timem", str(t["timem"]), "--mixup", str(t["mixup"]), "--bal", t["bal"],
            "--tstride", str(t["tstride"]), "--fstride", str(t["fstride"]),
            "--imagenet_pretrain", b(t["imagenet_pretrain"]), "--audioset_pretrain", b(t["audioset_pretrain"]),
            "--metrics", t["metrics"], "--loss", t["loss"], "--warmup", b(t["warmup"]),
            "--lrscheduler_start", str(t["lrscheduler_start"]), "--lrscheduler_step", str(t["lrscheduler_step"]),
            "--lrscheduler_decay", str(t["lrscheduler_decay"]),
            "--dataset_mean", str(t["dataset_mean"]), "--dataset_std", str(t["dataset_std"]),
            "--audio_length", str(t["audio_length"]), "--noise", b(t["noise"]),
            "-w", str(workers)]


RESULT_SUTUN = ["acc", "mAUC", "avg_precision", "avg_recall", "d_prime", "train_loss", "valid_loss",
                "cum_acc", "cum_mAUC", "lr"]


def result_oku(p: Path):
    import numpy as np
    r = np.loadtxt(str(p), delimiter=",", ndmin=2)
    return r


def ayar_coz(liste):
    out = {}
    for s in liste or []:
        k, _, v = s.partition("=")
        if k not in AYAR_IZINLI:
            raise SystemExit(f"HATA: --ayar {k} izinli degil ({sorted(AYAR_IZINLI)})")
        if v in ("True", "False"):
            out[k] = v == "True"
        else:
            out[k] = float(v) if any(c in v for c in ".e") else int(v)
    return out


# ───────────────────────── ana akis ─────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--folds", default="1-5")
    ap.add_argument("--fold", type=int, default=None, help="--folds F kisayolu")
    ap.add_argument("--protokol", choices=["cv5", "dev"], default="cv5")
    ap.add_argument("--split-kok", default="data/splits")
    ap.add_argument("--egitim-csv", default=None, help="(dev/K4) egitim satirlari bu CSV'den (lowres_k*_dev.csv)")
    ap.add_argument("--veri-kok", default=None, help="ESC-50-master/ iceren dizin (vars. $ESC50_VERI_KOK veya WS/data)")
    ap.add_argument("--cikti", default=None, help="{RUN_DIR}/metrics.json")
    ap.add_argument("--duman", action="store_true", help="fold1, --duman-epoch epoch (kod yolu)")
    ap.add_argument("--duman-epoch", type=int, default=1,
                    help="--duman epoch sayisi (vars. 1 = k3-baseline v1; k3-baseline-v2 2 kullanir: epoch gecisi)")
    ap.add_argument("--deg-batch", type=int, default=None,
                    help="Y5d YEDEK, vars. KAPALI ($K3_DEG_BATCH): degerlendirme batch'i (resmi: batch-size*2)")
    ap.add_argument("--onucus", action="store_true", help="fold1, tam epoch (on-ucus)")
    ap.add_argument("--yerel-akis", action="store_true",
                    help="CPU akis testi: kucuk alt kume, batch 2, 1 epoch; OLCUM DEGIL, kapida kullanilmaz")
    ap.add_argument("--yerel-n", type=int, default=8, help="--yerel-akis: egitim/degerlendirme klip sayisi")
    ap.add_argument("--yerel-onbellek", action="store_true", help="--yerel-akis'ta onbellek yolunu da sina (test)")
    ap.add_argument("--ayar", action="append", help="K4 varyantlari icin tarif sapmasi k=v (kaydedilir)")
    ap.add_argument("--varyant", choices=sorted(VARYANT_DIZIN), default=None,
                    help="K4 kod varyanti (h01_softce: H01; h02_eat: H02; h04_eat_ssl: H04). Vars. yok = resmi tarif")
    ap.add_argument("--eat-norm", choices=["as2m", "esc50"], default=None,
                    help="kart H05: yalniz --varyant h02_eat ile. as2m (vars.) -4.268/4.569; esc50 -6.627/5.359")
    ap.add_argument("--sadece-imza", action="store_true", help="egitim yok: onbellek imzasini yazdir (yerel test)")
    ap.add_argument("-w", "--num-workers", type=int, default=None)
    ap.add_argument("--resample", choices=["oto", "sox", "torchaudio"], default="oto")
    ap.add_argument("--onbellek-kok", default="onbellek/fold")
    ap.add_argument("--onbellek-kapali", action="store_true")
    ap.add_argument("--son-tarih", type=float, default=None, help="unix sn; vars. $K3_SON_TARIH")
    ap.add_argument("--tahmini-fold-dk", type=float, default=40.0)
    ap.add_argument("--son-tarih-pay", type=float, default=1.15,
                    help="--son-tarih denetimi: kalan < tahmin x PAY ise rc=75 (vars. 1.15; H06 kuyrugu 1.2)")
    ap.add_argument("--sadece-hazirla", action="store_true")
    ap.add_argument("--ses-shim", choices=["oto", "zorla", "kapali"], default="oto")
    ap.add_argument("--lowres-k", type=int, default=None,
                    help="K5 (cv5 + --test-kilidi): egitim = data/splits/lowres_k{K}_s{seed}_fold{F}.csv")
    ap.add_argument("--test-kilidi", action="store_true",
                    help="K5 test kilidi: ONKAYIT-K5 dogrulanir; metrics anahtarlari test_acc_*")
    ap.add_argument("--ses16-donuk", default=None, help="dondurulmus 16 kHz paketi dizini (vars. $ESC50_SES16_DONUK)")
    ap.add_argument("--ses16-pin", default=None, help="parmak izi pin JSON'u (vars. $ESC50_SES16_PIN)")
    ap.add_argument("--ses16-donuk-zorunlu", action="store_true", help="dondurulmus paket yoksa rc=2")
    ap.add_argument("--adim-fold-basi", action="store_true", help="progress adim her fold'da 0'dan (kural min_adim)")
    a = ap.parse_args()
    t_bas = time.time()

    # K5 on kosullari (egitimden ve veri hazirligindan ONCE)
    if a.lowres_k is not None and (a.protokol != "cv5" or not a.test_kilidi):
        log("HATA: --lowres-k yalniz --protokol cv5 ve --test-kilidi ile (K5 finali; degerlendirme resmi test fold'u)")
        return 2
    if a.lowres_k is not None and a.lowres_k not in (4, 8, 16, 32):
        log(f"HATA: --lowres-k {a.lowres_k} desteklenmiyor (4/8/16/32)")
        return 2
    if a.test_kilidi and a.protokol != "cv5":
        log("HATA: --test-kilidi yalniz cv5 protokoluyle")
        return 2
    onkayit_tutan = {}
    if a.test_kilidi:
        ok, hatalar, onkayit_tutan = onkayit_k5_dogrula()
        if not ok:
            log(f"HATA (TEST KILIDI KAPALI): K5 on-kaydi dogrulanamadi -> {hatalar}")
            return 2
        log(f"TEST KILIDI: on-kayit tutuyor ({len(onkayit_tutan)} dosya: {', '.join(sorted(onkayit_tutan))})")

    pin = rakip_dogrula()
    veri_kok = veri_kok_bul(a.veri_kok)
    donuk = a.ses16_donuk or os.environ.get("ESC50_SES16_DONUK")
    if donuk:
        try:
            b16, audio16 = ses16_donuk_hazirla(Path(donuk), a.ses16_pin or os.environ.get("ESC50_SES16_PIN"))
        except SystemExit:
            return 2
    elif a.ses16_donuk_zorunlu:
        log("HATA: --ses16-donuk-zorunlu ama dondurulmus paket verilmedi ($ESC50_SES16_DONUK / --ses16-donuk)")
        return 2
    else:
        b16 = hazirla_16k(veri_kok, a.resample)
        audio16 = veri_kok / "ESC-50-master" / "audio_16k"
    if not CKPT.exists() or CKPT.stat().st_size < 300_000_000:
        log("AudioSet checkpoint yok -> scripts/ast_ckpt_hazirla.py")
        r = subprocess.run([sys.executable, str(WS / "scripts" / "ast_ckpt_hazirla.py")])
        if r.returncode != 0:
            return 2
    ck_bilgi_yol = WS / "env" / "ast_ckpt_kaynak.json"
    ck_bilgi = json.loads(ck_bilgi_yol.read_text(encoding="utf-8")) if ck_bilgi_yol.exists() else {}
    if a.sadece_hazirla:
        log(f"hazir: rakip {pin}, 16k {b16['arac']}, ckpt {ck_bilgi.get('kaynak')}")
        return 0
    if a.seed is None or a.cikti is None:
        raise SystemExit("HATA: --seed ve --cikti zorunlu")

    import numpy as np
    import torch
    cuda = torch.cuda.is_available()
    if not cuda and not a.yerel_akis and not a.sadece_imza:
        log("HATA: CUDA yok. GPU konusu CPU'ya dusurulmez (hesaplama-kaynagi.md). Yerel akis testi icin --yerel-akis.")
        return 2
    if a.eat_norm is not None and a.varyant != "h02_eat":
        log(f"HATA: --eat-norm yalniz --varyant h02_eat ile (kart H05); verilen varyant {a.varyant}")
        return 2

    tarif = dict(TARIF)
    sapma = ayar_coz(a.ayar)
    tarif.update(sapma)
    # Koruma (kart H01): AST'de CE + mixup>0 karisik ornekleri 'dog' (indeks 0) olarak etiketler
    if float(tarif["mixup"]) > 0 and tarif["loss"] == "CE" and a.varyant != "h01_softce":
        log(f"HATA: mixup={tarif['mixup']} > 0 ve loss=CE ama --varyant h01_softce yok. AST traintest.py:129 "
            f"`argmax(labels.long())` karisik etiketi 0='dog' yapar (hipotezler/H01.md). Reddedildi.")
        return 2
    varyant_tarif = {}
    eat_ckpt = None
    eat_sha = None
    if a.varyant in EAT_VARYANTLAR:
        eat_ckpt = eat_ckpt_yol(a.varyant)
        if not eat_ckpt.exists() or not EAT_KAYIT[a.varyant].exists():
            log(f"EAT checkpoint yok -> {EAT_HAZIRLA[a.varyant].relative_to(WS).as_posix()}")
            r = subprocess.run([sys.executable, str(EAT_HAZIRLA[a.varyant])])
            if r.returncode != 0:
                return 2
        if a.varyant == "h04_eat_ssl":  # kart H04 mekanik DUR: sha256 != pin / parmak izi = H02 ckpt'i
            eat_sha, hatalar = eat_ckpt_denetle(a.varyant, eat_ckpt)
            if hatalar:
                log(f"HATA (H04 MEKANIK DUR): {hatalar}")
                return 2
        norm = EAT_NORM_ESC50 if a.eat_norm == "esc50" else EAT_NORM
        varyant_tarif = {"dataset_mean": norm[0], "dataset_std": norm[1]}
        tarif.update(varyant_tarif)
    if a.fold is not None:
        a.folds = str(a.fold)
    mod = "tam"
    if a.duman:
        if a.duman_epoch < 1:
            raise SystemExit("HATA: --duman-epoch >= 1 olmali")
        a.folds, tarif["n-epochs"], mod = "1", a.duman_epoch, "duman"
    if a.onucus:
        a.folds, mod = "1", "onucus"
    if a.yerel_akis:
        tarif["batch-size"], mod = 2, "yerel_akis"
        tarif["n-epochs"] = sapma.get("n-epochs", a.duman_epoch if a.duman else 1)
        if a.fold is None and a.folds == "1-5" and "--folds" not in sys.argv:
            a.folds = "1"
    if a.protokol == "dev":
        folds = [0]  # tek bolum: dev_split
    else:
        folds = fold_listesi(a.folds)
    deg_batch = a.deg_batch if a.deg_batch is not None else int(os.environ.get("K3_DEG_BATCH") or 0)
    if deg_batch < 0:
        raise SystemExit("HATA: --deg-batch >= 0")
    if deg_batch:
        log(f"UYARI: Y5d YEDEK ACIK — degerlendirme batch'i {deg_batch} (resmi {tarif['batch-size'] * 2}); "
            f"acc etkilenmez, valid_loss sutunu agirligi degisir -> protokol farki P11 olarak raporlanir")
    # Y5a: allocator parcalanmasina karsi (sayisal etki yok). Kullanici ayari varsa korunur, eksikse eklenir.
    y5_kapali = os.environ.get("K3_Y5_KAPALI") == "1"
    alloc_env = {}
    if not y5_kapali:
        for anahtar in ("PYTORCH_CUDA_ALLOC_CONF",) + (("PYTORCH_ALLOC_CONF",) if os.environ.get("PYTORCH_ALLOC_CONF") else ()):
            eski = os.environ.get(anahtar, "")
            alloc_env[anahtar] = eski if "expandable_segments" in eski else ",".join(
                x for x in (eski, "expandable_segments:True") if x)
    workers = a.num_workers if a.num_workers is not None else (0 if a.yerel_akis else min(8, os.cpu_count() or 2))

    cikti = Path(a.cikti).resolve()
    run_dir = cikti.parent
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_kok = run_dir / "ckpt"
    harita, adlar = etiket_haritasi()
    hedef_esit = all(harita.get(adlar[i]) == i for i in adlar)

    split_kok = Path(a.split_kok) if Path(a.split_kok).is_absolute() else WS / a.split_kok
    son_tarih = a.son_tarih if a.son_tarih is not None else (float(os.environ["K3_SON_TARIH"])
                                                              if os.environ.get("K3_SON_TARIH") else None)

    # ── fold tanimlari + AST datafile'lari
    tanimlar = []
    lowres_sha = {}
    for f in folds:
        if a.protokol == "cv5":
            satir = split_oku(split_kok / f"cv5_fold{f}.csv")
            tr = [r for r in satir if r["rol"] == "egitim"]
            te = [r for r in satir if r["rol"] == "test"]
            assert len(tr) == 1600 and len(te) == 400 and all(int(r["fold"]) == f for r in te), f"cv5_fold{f} tutarsiz"
            if a.lowres_k is not None:  # K5: egitim = lowres alt kumesi (fold F disindaki 4 fold'dan K/sinif)
                K = a.lowres_k
                ec = split_kok / f"lowres_k{K}_s{a.seed}_fold{f}.csv"
                if not ec.exists():
                    log(f"HATA: {ec} yok")
                    return 2
                lowres_sha[f"fold{f}"] = hashlib.sha256(ec.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                tr_tum = {r["filename"]: r for r in tr}
                lr = split_oku(ec)
                sinif = {}
                for r in lr:
                    sinif[r["category"]] = sinif.get(r["category"], 0) + 1
                kontrol = [
                    (len(lr) == 50 * K, f"satir {len(lr)} != {50 * K}"),
                    (all(r["filename"] in tr_tum for r in lr), "cv5 egitim kumesi disina tasiyor"),
                    (all(int(r["fold"]) != f for r in lr), f"fold {f} (test) satiri var"),
                    (len(sinif) == 50 and set(sinif.values()) == {K}, f"sinif basina K degil: {sorted(set(sinif.values()))}"),
                    (all(r.get("rol") == "egitim" and int(r.get("k", -1)) == K and int(r.get("seed", -1)) == a.seed
                         for r in lr), "csv k/seed/rol sutunlari tutarsiz"),
                    (len({r["filename"] for r in lr}) == len(lr), "yinelenen klip"),
                ]
                bozuk = [m for ok, m in kontrol if not ok]
                if bozuk:
                    log(f"HATA: {ec.name} dogrulanamadi: {bozuk}")
                    return 2
                tr = [tr_tum[r["filename"]] for r in lr]  # etiket/kategori cv5 dosyasindan (ayni kaynak)
            assert not ({r["filename"] for r in tr} & {r["filename"] for r in te}), "egitim/test kesisiyor"
            etiket = f"fold{f}"
        else:
            satir = split_oku(split_kok / "dev_split.csv")
            tr = [r for r in satir if r["rol"] == "egitim"]
            te = [r for r in satir if r["rol"] == "ic_val"]  # kilitli_test HIC kullanilmaz
            if a.egitim_csv:
                ec = Path(a.egitim_csv) if Path(a.egitim_csv).is_absolute() else WS / a.egitim_csv
                tr_ad = {r["filename"] for r in tr}
                tr = split_oku(ec)
                assert all(r["filename"] in tr_ad for r in tr), "egitim-csv dev egitim havuzunun disina tasiyor"
            assert not ({r["filename"] for r in tr} & {r["filename"] for r in te}), "egitim/val kesisiyor"
            etiket = "dev"
        if a.yerel_akis:
            tr = sorted(tr, key=lambda r: r["filename"])[:a.yerel_n]
            te = sorted(te, key=lambda r: r["filename"])[:a.yerel_n]
        dd = run_dir / "datafiles"
        tr = ast_json_yaz(tr, audio16, harita, dd / f"esc_train_data_{etiket}.json")
        te = ast_json_yaz(te, audio16, harita, dd / f"esc_eval_data_{etiket}.json")
        tanimlar.append({"f": f, "etiket": etiket, "tr": tr, "te": te,
                         "tr_json": dd / f"esc_train_data_{etiket}.json", "te_json": dd / f"esc_eval_data_{etiket}.json"})

    # ── onbellek imzasi (tarif + veri + ckpt + commit)
    # 'mod' imzaya girmez: on-ucus (fold1, tam tarif) ile tam kosumun seed0/fold1'i ayni isi yapar -> yeniden kullanilir
    imza_kaynak = {"commit": pin.get("commit") or PIN_COMMIT, "tarif": tarif, "protokol": a.protokol,
                   "yerel_akis": bool(a.yerel_akis), "yerel_n": a.yerel_n if a.yerel_akis else None, "resample": b16["arac"], "audio16": b16["parmakizi"],
                   "ckpt": ck_bilgi.get("hf_tensor_parmakizi") or ck_bilgi.get("dropbox_tensor_parmakizi_kullanilan")
                   or ck_bilgi.get("dosya_sha256"),
                   "egitim_csv": a.egitim_csv, "tohum_kurali": "seed*1000+fold"}
    if a.lowres_k is not None:  # yalniz K5 lowres kosumlarinda imzaya girer (diger imzalar degismez)
        imza_kaynak["egitim_csv"] = f"data/splits/lowres_k{a.lowres_k}_s{a.seed}_fold{{F}}.csv"
        imza_kaynak["lowres_k"] = a.lowres_k
        # imza istenen fold'lardan BAGIMSIZ olmali: on-ucus (fold1) ile tam kosum (fold 1-5) ayni onbellek hucresini paylasir
        imza_kaynak["lowres_csv_sha256"] = {
            f"fold{F}": hashlib.sha256((split_kok / f"lowres_k{a.lowres_k}_s{a.seed}_fold{F}.csv").read_bytes()
                                       .replace(b"\r\n", b"\n")).hexdigest() for F in range(1, 6)}
    if deg_batch:  # yalniz acikken imzaya girer (valid_loss sutunu degisir); Y5a/b/c sayisal olarak notr -> imzada yok
        imza_kaynak["deg_batch"] = deg_batch
    if a.varyant:  # yalniz verilirse imzaya girer -> varyantsiz kosumlarin imzasi K3/H00 ile ayni kalir
        imza_kaynak["varyant"] = a.varyant
        imza_kaynak["varyant_girdi"] = varyant_imza(a.varyant, a.eat_norm)
    imza = hashlib.sha256(json.dumps(imza_kaynak, sort_keys=True).encode()).hexdigest()[:16]
    if a.sadece_imza:
        print(json.dumps({"imza": imza, "imza_kaynak": imza_kaynak}, ensure_ascii=False, sort_keys=True))
        shutil.rmtree(run_dir / "datafiles", ignore_errors=True)
        return 0
    onb = (Path(a.onbellek_kok) if Path(a.onbellek_kok).is_absolute() else WS / a.onbellek_kok) / imza / f"s{a.seed}"
    onbellek_acik = not a.onbellek_kapali and (not a.yerel_akis or a.yerel_onbellek)
    if onbellek_acik:
        atomik_json(onb.parent / "imza.json", imza_kaynak)
    else:  # paylasilan onbellege yazma; sonuclar kosum icinde gecici tutulur (sonda silinir)
        onb = ckpt_kok / "_onbelleksiz" / f"s{a.seed}"

    progress = run_dir / "progress.json"
    fold_sonuc = {}
    fold_sure = []
    onbellekten = 0
    adim_ofset = 0
    for t in tanimlar:
        f, et = t["f"], t["etiket"]
        hucre = onb / et
        tamam = hucre / "TAMAM.json"
        if tamam.exists() and onbellek_acik:
            log(f"{et}: onbellekte tamam ({hucre}) -> yeniden egitilmiyor")
            onbellekten += 1
        else:
            if son_tarih is not None:
                tahmin = max(fold_sure) if fold_sure else a.tahmini_fold_dk * 60
                kalan = son_tarih - time.time()
                if kalan < tahmin * a.son_tarih_pay:
                    atomik_json(run_dir / "ertelendi.json", {"fold": et, "kalan_sn": round(kalan),
                                                             "tahmini_fold_sn": round(tahmin), "pay": a.son_tarih_pay,
                                                             "onbellek": str(onb)})
                    log(f"ERTELENDI: {et} icin kalan {kalan/60:.0f} dk < tahmini {tahmin*a.son_tarih_pay/60:.0f} dk "
                        f"(x{a.son_tarih_pay}). "
                        f"Tamamlanan foldlar onbellekte; devam oturumunda kaldigi yerden surer. rc=75")
                    return 75
            exp_dir = ckpt_kok / et
            tahmin_dir = ckpt_kok / f"tahmin_{et}"
            if exp_dir.exists():
                shutil.rmtree(exp_dir)
            if tahmin_dir.exists():
                shutil.rmtree(tahmin_dir)
            exp_dir.parent.mkdir(parents=True, exist_ok=True)
            bilgi_yol = ckpt_kok / f"bilgi_{et}.json"
            cmd = [sys.executable, "-u", str(WS / "scripts" / "ast_baslat.py"), "--rakip-kok", str(RAKIP),
                   "--seed", str(a.seed * 1000 + f), "--fold", str(f), "--progress", str(progress),
                   "--adim-ofset", str(0 if a.adim_fold_basi else adim_ofset), "--bilgi", str(bilgi_yol), "--tahmin-dizini", str(tahmin_dir),
                   "--ses-shim", a.ses_shim, "--yoklama-wav", str(audio16 / t["te"][0]["filename"]),
                   "--deg-batch", str(deg_batch)] \
                + (["--varyant", a.varyant] if a.varyant else []) \
                + (["--eat-ckpt", str(eat_ckpt)] if eat_ckpt else []) + ["--"] \
                + run_args(tarif, t["tr_json"], t["te_json"], exp_dir, workers)
            log(f"{et}: egitim basliyor (tohum {a.seed * 1000 + f}, {len(t['tr'])} egitim / {len(t['te'])} "
                f"degerlendirme, {tarif['n-epochs']} epoch, batch {tarif['batch-size']}, -w {workers})")
            t0 = time.time()
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "CUDA_CACHE_DISABLE": "1", **alloc_env}  # run_esc.sh + Y5a
            r = subprocess.run(cmd, env=env, preexec_fn=_ebeveyn_olunce_ol if sys.platform.startswith("linux") else None)
            sure = time.time() - t0
            if r.returncode != 0:
                log(f"HATA: {et} alt sureci rc={r.returncode}")
                if bilgi_yol.exists():  # ckpt/ paketlenmez -> teshis icin (bellek_son_kesit, bellek_epoch) disari kopya
                    shutil.copy2(bilgi_yol, run_dir / f"hata_bilgi_{et}.json")
                    try:
                        hb = json.loads(bilgi_yol.read_text(encoding="utf-8"))
                        log(f"hata bilgisi: {hb.get('hata')} | bellek_son_kesit={hb.get('bellek_son_kesit')} "
                            f"| epoch tepe={hb.get('bellek_epoch')}")
                    except Exception:  # noqa: BLE001
                        pass
                return 3
            res = result_oku(exp_dir / "result.csv")
            E = tarif["n-epochs"]
            # AST iraksamada erken doner -> kalan satirlar sifir kalir; train_loss (sutun 5) hic tam 0 olmaz
            if (res.shape[0] != E or not np.all(res[:, 5] > 0) or not np.all(np.isfinite(res[:, [0, 5, 6]]))
                    or (not a.yerel_akis and not np.all(res[:, 0] > 0))):
                log(f"HATA: {et} result.csv eksik/bozuk (sekil {res.shape}; egitim iraksamis olabilir)")
                return 3
            target = np.loadtxt(str(tahmin_dir / "target.csv"), delimiter=",", ndmin=2)
            olas = np.stack([np.loadtxt(str(tahmin_dir / f"predictions_{e}.csv"), delimiter=",", ndmin=2)
                             for e in range(1, E + 1)]).astype(np.float32)
            hedef = target.argmax(1)
            beklenen_hedef = np.array([harita[r["category"]] for r in t["te"]])
            if not np.array_equal(hedef, beklenen_hedef):
                log("HATA: AST target sirasi ile koprunun dosya sirasi uyusmuyor")
                return 3
            acc_yeniden = (olas.argmax(2) == hedef[None, :]).mean(1)
            if not np.allclose(acc_yeniden, res[:, 0], atol=1e-9):
                log(f"HATA: tahminlerden hesaplanan acc result.csv ile uyusmuyor: {acc_yeniden[:3]} vs {res[:3, 0]}")
                return 3
            hucre.mkdir(parents=True, exist_ok=True)
            shutil.copy2(exp_dir / "result.csv", hucre / "result.csv")
            for ek in ("args.pkl", "progress.pkl"):
                if (exp_dir / ek).exists():
                    shutil.copy2(exp_dir / ek, hucre / ek)
            np.savez_compressed(hucre / "preds.npz", olasilik=olas, hedef=hedef.astype(np.int16),
                                dosya=np.array([r["filename"] for r in t["te"]]))
            bilgi = json.loads(bilgi_yol.read_text(encoding="utf-8")) if bilgi_yol.exists() else {}
            bilgi["duvar_sure_sn"] = round(sure, 1)
            atomik_json(hucre / "bilgi.json", bilgi)
            atomik_json(tamam, {"zaman": datetime.now().isoformat(timespec="seconds"), "sure_sn": round(sure, 1),
                                "imza": imza, "seed": a.seed, "fold": et})
            shutil.rmtree(exp_dir, ignore_errors=True)  # model .pth dosyalari (~1-1.5 GB) silinir
            shutil.rmtree(tahmin_dir, ignore_errors=True)
            fold_sure.append(sure)
            log(f"{et}: bitti {sure/60:.1f} dk, son epoch acc {res[-1, 0]:.4f}")
        res = result_oku(hucre / "result.csv")
        npz = np.load(hucre / "preds.npz")
        bilgi = json.loads((hucre / "bilgi.json").read_text(encoding="utf-8"))
        fold_sonuc[et] = {"res": res, "olas": npz["olasilik"], "hedef": npz["hedef"].astype(int),
                          "dosya": [str(x) for x in npz["dosya"]], "bilgi": bilgi, "f": f}
        adim_ofset += res.shape[0] * int(bilgi.get("adim_per_epoch", 0))
        # run klasorune kopya (K3.5 hata analizi ve get_esc_result.py icin)
        (run_dir / "ast_cikti" / et).mkdir(parents=True, exist_ok=True)
        shutil.copy2(hucre / "result.csv", run_dir / "ast_cikti" / et / "result.csv")
        shutil.copy2(hucre / "preds.npz", run_dir / f"preds_{et}.npz")
    shutil.rmtree(ckpt_kok, ignore_errors=True)

    # ── metrikler
    M = {}
    E = tarif["n-epochs"]
    ets = [t["etiket"] for t in tanimlar]
    son = {et: float(fold_sonuc[et]["res"][-1, 0]) for et in ets}
    ilk_bilgi = fold_sonuc[ets[0]]["bilgi"]
    if a.protokol == "cv5":
        M["acc_son_epoch"] = float(np.mean([son[et] for et in ets]))
        for et in ets:
            M[f"acc_son_epoch_{et}"] = son[et]
        if len(ets) == 5:
            egri = np.mean([fold_sonuc[et]["res"][:, 0] for et in ets], axis=0)
            en_iyi = int(np.argmax(egri))  # get_esc_result.py: np.argmax (ilk maksimum)
            M["acc_ast_protokol"] = float(np.mean([fold_sonuc[et]["res"][en_iyi, 0] for et in ets]))
            M["acc_ast_protokol_epoch"] = en_iyi + 1
            for et in ets:
                M[f"acc_ast_protokol_{et}"] = float(fold_sonuc[et]["res"][en_iyi, 0])
            # resmi ozetleyiciyi de kostur ve karsilastir
            g = subprocess.run([sys.executable, str(RAKIP / "egs" / "esc50" / "get_esc_result.py"),
                                "--exp_path", str(run_dir / "ast_cikti")], capture_output=True, text=True)
            print(g.stdout)
            accf = np.loadtxt(str(run_dir / "ast_cikti" / "acc_fold.csv"), delimiter=",")
            if abs(float(accf[-1]) - M["acc_ast_protokol"]) > 1e-9:
                log(f"HATA: get_esc_result.py {accf[-1]} != kopru {M['acc_ast_protokol']}")
                return 3
            M["acc_ast_protokol_get_esc_result_esit"] = 1
        elif len(ets) == 1:
            # tek fold: en iyi epoch TEST fold'unda secilmis olur -> yalniz bilgi, kapida kullanilmaz
            M["acc_en_iyi_epoch_tek_fold"] = float(fold_sonuc[ets[0]]["res"][:, 0].max())
        if len(ets) > 1:
            M["acc_son_epoch_fold_std"] = float(np.std([son[et] for et in ets], ddof=1))
    else:
        r = fold_sonuc["dev"]["res"]
        M["val_acc"] = float(r[-1, 0])
        M["val_acc_son_epoch"] = float(r[-1, 0])
        M["val_acc_en_iyi"] = float(r[:, 0].max())
        M["val_acc_en_iyi_epoch"] = int(r[:, 0].argmax()) + 1
        M["val_kayip_son_epoch"] = float(r[-1, 6])
    M["egitim_kaybi_son_epoch"] = float(np.mean([fold_sonuc[et]["res"][-1, 5] for et in ets]))
    if mod in ("duman", "yerel_akis"):
        k1, k2 = ilk_bilgi.get("kayip_ilk5") or [], ilk_bilgi.get("kayip_son5") or []
        if k1 and k2:
            M["kayip_ilk5_ort"] = float(np.mean(k1))
            M["kayip_son5_ort"] = float(np.mean(k2))
            M["kayip_orani_son_ilk"] = float(np.mean(k2) / max(1e-12, np.mean(k1)))
    # Y5c bellek: GPU basina, kosumdaki tum fold/epoch'larin tepesi (onbellekten gelen foldlar dahil)
    for i in range(max([len(fold_sonuc[et]["bilgi"].get("gpu_adlari") or []) for et in ets] + [0])):
        for k in (f"mem_tepe_gib_gpu{i}", f"mem_rezerve_tepe_gib_gpu{i}", f"mem_toplam_gib_gpu{i}"):
            v = [fold_sonuc[et]["bilgi"][k] for et in ets if k in fold_sonuc[et]["bilgi"]]
            if v:
                M[k] = float(max(v)) if "toplam" not in k else float(min(v))
    if "mem_rezerve_tepe_gib_gpu0" in M and "mem_toplam_gib_gpu0" in M:
        M["mem_marj_gib_gpu0"] = round(M["mem_toplam_gib_gpu0"] - M["mem_rezerve_tepe_gib_gpu0"], 3)
    M["y5_bellek"] = 0 if y5_kapali else 1
    M["deg_batch"] = deg_batch if deg_batch else tarif["batch-size"] * 2
    M["deg_batch_sapmasi"] = 1 if deg_batch and deg_batch != tarif["batch-size"] * 2 else 0
    M["egitim_sure_sn"] = round(float(sum(fold_sonuc[et]["bilgi"].get("duvar_sure_sn", 0) for et in ets)), 1)
    M["bu_kosum_duvar_sn"] = round(time.time() - t_bas, 1)
    M["param_sayisi"] = int(ilk_bilgi.get("param_sayisi", 0))
    if "param_egitilebilir" in ilk_bilgi:
        M["param_egitilebilir"] = int(ilk_bilgi["param_egitilebilir"])
    M["varyant"] = a.varyant or "yok"
    if a.varyant in EAT_VARYANTLAR:
        ey = ilk_bilgi.get("eat_yukleme") or {}
        M["eat_bas_disi_eksik"] = int(ey.get("bas_disi_eksik_sayisi", -1))
        M["eat_bas_disi_artan"] = int(ey.get("bas_disi_artan_sayisi", -1))
        M["eat_belirtec_sayisi"] = int(ey.get("belirtec_sayisi", 0))
        M["eat_ckpt_anahtar_sayisi"] = int(ey.get("ckpt_anahtar_sayisi", -1))
        M["eat_yuklenen_tensor"] = int(ey.get("yuklenen_tensor", -1))
        M["eat_artan_sayisi"] = len(ey.get("artan") or []) if "artan" in ey else -1
        vg = varyant_imza(a.varyant, a.eat_norm)
        M["eat_ckpt_sha256"] = vg.get("eat_ckpt_sha256")
        M["eat_ckpt_parmakizi"] = str(vg.get("eat_ckpt_tensor_parmakizi"))[:16]
        M["eat_ckpt_h02_parmakizi_ayni"] = int(vg.get("eat_ckpt_tensor_parmakizi") ==
                                                "428c07c1b354e03bbfcac27fff69bc525b81d301f50dd4cffdc82788919befe8")
        M["eat_dataset_mean"] = float(tarif["dataset_mean"])
        M["eat_dataset_std"] = float(tarif["dataset_std"])
        M["eat_norm"] = a.eat_norm or "as2m"
    if a.varyant == "h01_softce":
        M["softce_yamasi"] = 1 if ilk_bilgi.get("varyant_yama") else 0
    gpu_ad = ilk_bilgi.get("gpu_adlari") or []
    M["cihaz"] = (f"cuda x{len(gpu_ad)} / {gpu_ad[0]}" if gpu_ad else "cpu (yerel akis testi)")
    M["gpu_sayisi"] = len(gpu_ad)
    M["fold_sayisi"] = len(ets)
    M["onbellekten_fold"] = onbellekten
    M["epoch_sayisi"] = E
    M["batch_size"] = tarif["batch-size"]
    M["lr"] = tarif["lr"]
    M["resample_sox"] = 1 if b16["arac"] == "sox" else 0
    M["ses_shim"] = 1 if any(fold_sonuc[et]["bilgi"].get("ses_shim") for et in ets) else 0
    M["ckpt_hf_ters_donusum"] = 1 if str(ck_bilgi.get("kaynak", "")).startswith("hf") else 0
    M["tarif_sapmasi"] = 1 if sapma else 0
    M["tarif_sapmasi_n"] = len(sapma)
    # H06 mekanik kanit (yalniz ek anahtar; sayisal etki yok): lr cizelgesi result.csv 'lr' sutunundan (traintest.py
    # satiri scheduler.step()'ten ONCE yazar -> epoch e'nin egitiminde kullanilan lr), adim sayisi, run.py argumanlari
    lr_egri = np.asarray(fold_sonuc[ets[0]]["res"][:, RESULT_SUTUN.index("lr")], dtype=float)
    M["lr_ilk_epoch"] = float(lr_egri[0])
    M["lr_son_epoch"] = float(lr_egri[-1])
    M["lr_bozunma_sayisi"] = int(np.sum(lr_egri[1:] < lr_egri[:-1] * (1 - 1e-9)))
    _dus = np.nonzero(lr_egri < lr_egri[0] * (1 - 1e-9))[0]
    M["lr_ilk_bozunma_epoch"] = int(_dus[0]) + 1 if len(_dus) else 0
    if len(lr_egri) >= 35:
        M["lr_ep35"] = float(lr_egri[34])
    M["adim_per_epoch"] = int(ilk_bilgi.get("adim_per_epoch", 0))
    M["adim_toplam"] = int(sum(fold_sonuc[et]["res"].shape[0] * int(fold_sonuc[et]["bilgi"].get("adim_per_epoch", 0))
                               for et in ets))
    if len(ets) == 1 and ilk_bilgi.get("son_adim") is not None:  # ilk bolumun ofseti her zaman 0
        M["adim_sayilan"] = int(ilk_bilgi["son_adim"])
    _ra = [str(x) for x in (ilk_bilgi.get("run_args") or [])]
    for _bayrak, _ad in (("--n-epochs", "run_n_epochs"), ("--lrscheduler_start", "run_lrscheduler_start"),
                         ("--lrscheduler_step", "run_lrscheduler_step"), ("--lrscheduler_decay", "run_lrscheduler_decay")):
        if _bayrak in _ra and _ra.index(_bayrak) + 1 < len(_ra):
            _v = _ra[_ra.index(_bayrak) + 1]
            try:
                M[_ad] = int(_v)
            except ValueError:
                M[_ad] = float(_v)
    M["yerel_akis_testi"] = 1 if a.yerel_akis else 0
    M["protokol"] = a.protokol
    M["mod"] = mod
    # alt_grup: son epoch sinif basina dogruluk (degerlendirilen foldlar birlesik)
    hedef_hep = np.concatenate([fold_sonuc[et]["hedef"] for et in ets])
    tah_hep = np.concatenate([fold_sonuc[et]["olas"][-1].argmax(1) for et in ets])
    M["alt_grup"] = {f"sinif_{c:02d}_{adlar[c]}": float((tah_hep[hedef_hep == c] == c).mean())
                     for c in sorted(set(hedef_hep.tolist()))}
    # K5 ek alanlar (lowres / dondurulmus ses / test kilidi)
    if a.lowres_k is not None:
        M["lowres_k"] = a.lowres_k
        n_tr = sorted({len(t["tr"]) for t in tanimlar})
        M["egitim_klip_sayisi"] = n_tr[0] if len(n_tr) == 1 else -1
    M["ses16_donuk"] = 1 if b16.get("donuk") else 0
    M["ses16_parmakizi"] = str(b16.get("parmakizi"))[:16]
    M_ic = M  # preds.csv / egriler icin acc_* adlariyla
    if a.test_kilidi:  # deney-sozlesmesi: K5 test kosumlarinda anahtar test_<metrik>
        M = {(f"test_{k}" if k.startswith("acc_") else k): v for k, v in M.items()}
        M["test_kilidi"] = 1
    # M4 makine denetimi: dongu boyunca test anahtari yok (beklenti: ikincil_aralik [1,1]); K5 test kilidinde 0
    M["m4_testsiz"] = 0 if any(k.startswith("test_") for k in M) else 1
    atomik_json(cikti, M)

    # ── preds.csv (K3.5) + egriler + kosum bilgisi
    with open(run_dir / "preds.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        ast_ep = M_ic.get("acc_ast_protokol_epoch")
        w.writerow(["dosya", "bolum", "hedef", "hedef_ad", "tahmin_son", "tahmin_son_ad", "dogru_son",
                    "olasilik_tahmin_son", "olasilik_hedef_son"] + (["tahmin_ast_epoch", "dogru_ast_epoch"] if ast_ep else []))
        for et in ets:
            fs = fold_sonuc[et]
            o = fs["olas"][-1]
            for i, d in enumerate(fs["dosya"]):
                h, p = int(fs["hedef"][i]), int(o[i].argmax())
                satir = [d, et, h, adlar[h], p, adlar[p], int(h == p), f"{o[i, p]:.6f}", f"{o[i, h]:.6f}"]
                if ast_ep:
                    pa = int(fs["olas"][ast_ep - 1][i].argmax())
                    satir += [pa, int(pa == h)]
                w.writerow(satir)
    egriler = {et: {s: [float(x) for x in fold_sonuc[et]["res"][:, j]] for j, s in enumerate(RESULT_SUTUN)}
               for et in ets}
    atomik_json(run_dir / "egriler.json", {"aciklama": "AST result.csv sutunlari, epoch basina (1..E); "
                                                       "cv5'te degerlendirme = resmi test fold'u", "bolumler": egriler})
    atomik_json(run_dir / "kosum_bilgi.json", {
        "rakip": {"repo": "https://github.com/YuanGongND/ast", "commit": pin.get("commit"), "izlenen_temiz": pin.get("temiz")},
        "tarif": tarif, "tarif_sapmasi": sapma, "protokol": a.protokol, "mod": mod, "folds": ets,
        "k5": {"test_kilidi": bool(a.test_kilidi), "onkayit_k5_tutan": onkayit_tutan, "lowres_k": a.lowres_k,
               "lowres_csv_sha256": lowres_sha or None, "egitim_kumeleri": {t["etiket"]: sorted(r["filename"] for r in t["tr"])
                                                                           for t in tanimlar} if a.lowres_k else None,
               "adim_fold_basi": bool(a.adim_fold_basi)},
        "varyant": a.varyant, "varyant_tarif": varyant_tarif,
        "varyant_girdi": varyant_imza(a.varyant, a.eat_norm) if a.varyant else None, "eat_norm": a.eat_norm,
        "eat_ckpt_dosya_sha256_kosum_basi": eat_sha,
        "tohum": {"kosum": a.seed, "fold_alt_surec": {et: a.seed * 1000 + fold_sonuc[et]["f"] for et in ets}},
        "num_workers": workers, "y5": {"alloc_env": alloc_env, "kapali": y5_kapali, "deg_batch": deg_batch or None},
        "audio_16k": b16, "ckpt": ck_bilgi, "etiket_index_esc50_target_ile_ayni": hedef_esit,
        "onbellek": {"imza": imza, "dizin": str(onb), "onbellekten_fold": onbellekten},
        "fold_bilgi": {et: fold_sonuc[et]["bilgi"] for et in ets}})
    log("metrics.json: " + ", ".join(f"{k}={v}" for k, v in M.items() if k != "alt_grup" and not k.startswith("acc_son_epoch_fold")))
    return 0


if __name__ == "__main__":
    sys.exit(main())

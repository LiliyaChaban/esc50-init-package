#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ast_baslat.py — Resmi AST egitimini (rakip/ast/src/run.py @31088be) KAYNAK DOSYAYA DOKUNMADAN,
ayni surecte (runpy) calistirir. rakip_kos.py her fold icin bunu ayri bir alt surec olarak cagirir
(resmi run_esc.sh de her fold'u ayri `python run.py` sureci olarak kosar).

Calisma zamani mudahaleleri (hepsi rakip/YAMALAR.md'de diff-esdegeri ve gerekcesiyle):
  Y1  torchaudio.load -> soundfile (YALNIZ torchaudio.load bu ortamda calismiyorsa; torchaudio>=2.9
      yuklemeyi torchcodec'e devretti). PCM16 icin deger esdeger (int16/32768, float32, [C,T]).
  Y2  os.uname yoksa (Windows, yalniz yerel akis testi) platform.uname ile doldurulur
      (run.py yalniz makine adini yazdirmak icin cagirir).
  Y3  Enstrumantasyon (sayisal etki yok): (a) traintest.nn.CrossEntropyLoss -> kayit yapan alt sinif
      (egitim adiminda kaybi progress.json'a yazar); (b) traintest.validate sarmalayicisi: her epoch'un
      tahmin CSV'sini AST onu silmeden once kopyalar ve bir onceki epoch'un model dosyasini
      (models/audio_model.<e-1>.pth; wa=False iken hic okunmaz) siler (25 epoch x 5 fold x ~350 MB disk);
      (c) traintest.train sarmalayicisi: parametre sayisi, cihaz, sure kaydi.
  Y4  Tohum: AST hic tohum ayarlamaz; burada random/numpy/torch(+cuda) tohumu --seed ile baglanir.
  Y5  Bellek (sayisal etki yok; K3 on-ucus OOM teshisi 2026-10-05): (a) PYTORCH_CUDA_ALLOC_CONF=
      expandable_segments:True alt surec ortamina rakip_kos.py tarafindan konur (burada yalniz dogrulanir);
      (b) Y3b validate sarmalayicisi donuste gc.collect() + torch.cuda.empty_cache() (degerlendirmenin
      onbellekte biraktigi farkli boyutlu bloklar egitime parcalanmis olarak tasinmaz); (c) her epoch GPU
      basina torch.cuda.max_memory_allocated/reserved olculur (progress.json + bilgi -> metrics.json
      mem_tepe_gib_gpuN), sonra reset_peak_stats; (d) YEDEK, varsayilan KAPALI: --deg-batch N>0 ise
      degerlendirme ayni dataset uzerinde batch N ile kosulur (run.py'deki batch_size*2 yerine; eval modunda
      ornek basina cikti batch'ten bagimsiz -> acc ayni; valid_loss = batch ortalamalarinin ortalamasi
      oldugu icin son-batch agirligi degisir). Acilirsa protokol farki olarak belgelenir (KURULUM.md P11).
K4 varyant mudahaleleri (YALNIZ --varyant verilirse; varsayilan yok -> davranis K3 ile ayni):
  V1  --varyant h01_softce (kart H01): resmi src/traintest.py'nin LF-normalize sha256'si pinle dogrulanir,
      varyantlar/h01_mixup05_softce/softce.diff'teki TEK satir degisikligi (traintest.py:129
      `torch.argmax(labels.long(), axis=1)` -> `labels`, olasilik hedefli CE) BELLEKTE uygulanir ve modul
      `traintest` adiyla sys.modules'a yuklenir; Y3 sarmalayicilari bunun ustune kurulur. Dosya degismez.
  V2  --varyant h02_eat (kart H02): `models.ASTModel` adi varyantlar/h02_eat_init/eat_adaptor.py fabrikasiyla
      degistirilir (run.py cagri imzasi korunur); EAT agirligi --eat-ckpt'ten; yukleme raporu bilgi['eat_yukleme'].
  V2' --varyant h04_eat_ssl (kart H04, tur 2): V2 ile AYNI adaptor/fabrika; --eat-ckpt SSL-only ckpt'i. Ek SIKI kabul
      (kart H04 'Mekanik DUR'): model kurulurken ckpt_anahtar_sayisi == 150, yuklenen_tensor == 150, eksik == [],
      artan == [] (AS basi/EMA/ogretmen/dekoder anahtari yok); degilse RuntimeError -> rc=3.
Kullanim (rakip_kos.py uretir):
  python scripts/ast_baslat.py --rakip-kok rakip/ast --seed 1001 --fold 1 --progress RUN/progress.json \
      --bilgi RUN/ckpt/bilgi_fold1.json --tahmin-dizini RUN/ckpt/tahmin_fold1 -- <run.py argumanlari>
"""
import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import runpy
import shutil
import sys
import time
import types
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
# V1: resmi src/traintest.py @31088be, CRLF->LF normalize edilmis icerigin sha256'si (= git blob icerigi)
TRAINTEST_SHA256_LF = "77e60bf54700486857dc5a601bc0a6a8ea6d62f6417b7cf86c86e10c4c2d82c4"
SOFTCE_DIFF = WS / "varyantlar" / "h01_mixup05_softce" / "softce.diff"
EAT_DIZIN = WS / "varyantlar" / "h02_eat_init"
VARYANTLAR = ("h01_softce", "h02_eat", "h04_eat_ssl")


def atomik_json(yol: Path, veri: dict):
    tmp = yol.with_name(yol.name + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, yol)


def tek_satir_diff_oku(diff_yol: Path):
    """Birlesik diff'ten tek '-' / '+' satir ciftini ve eski dosyadaki satir numarasini cikarir."""
    satirlar = diff_yol.read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")
    eksi, arti, no, bas = [], [], None, None
    for s in satirlar:
        if s.startswith("@@"):
            if bas is not None:
                raise SystemExit(f"HATA (V1): {diff_yol.name} birden cok hunk iceriyor")
            bas = int(s.split()[1].split(",")[0].lstrip("-"))
            sayac = bas
            continue
        if bas is None or s.startswith(("---", "+++")):
            continue
        if s.startswith("-"):
            eksi.append(s[1:]); no = sayac; sayac += 1
        elif s.startswith("+"):
            arti.append(s[1:])
        elif s.startswith(" "):
            sayac += 1
    if len(eksi) != 1 or len(arti) != 1 or no is None:
        raise SystemExit(f"HATA (V1): {diff_yol.name} tam olarak 1 '-' ve 1 '+' satiri icermeli ({len(eksi)}/{len(arti)})")
    return eksi[0], arti[0], no


def traintest_softce_yukle(src: Path, bilgi: dict):
    """V1: resmi traintest.py'yi okur, pinle dogrular, softce.diff'i BELLEKTE uygular, 'traintest' olarak yukler."""
    yol = src / "traintest.py"
    metin = yol.read_bytes().replace(b"\r\n", b"\n")
    sha = hashlib.sha256(metin).hexdigest()
    if sha != TRAINTEST_SHA256_LF:
        raise SystemExit(f"HATA (V1): traintest.py sha256 {sha} != pin {TRAINTEST_SHA256_LF}")
    eski, yeni, no = tek_satir_diff_oku(SOFTCE_DIFF)
    satirlar = metin.decode("utf-8").split("\n")
    if satirlar[no - 1] != eski or sum(1 for s in satirlar if s == eski) != 1:
        raise SystemExit(f"HATA (V1): traintest.py:{no} beklenen satir degil: {satirlar[no - 1]!r}")
    satirlar[no - 1] = yeni
    kaynak = "\n".join(satirlar)
    mod = types.ModuleType("traintest")
    mod.__file__ = str(yol)
    sys.modules["traintest"] = mod
    exec(compile(kaynak, str(yol), "exec"), mod.__dict__)  # noqa: S102 (pinli kaynak + pinli tek satir)
    diff_sha = hashlib.sha256(SOFTCE_DIFF.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    bilgi["mudahaleler"].append(f"V1 h01_softce traintest.py:{no} (bellekte; diff sha256 {diff_sha[:16]})")
    bilgi["varyant_yama"] = {"dosya": "src/traintest.py", "satir": no, "eski": eski.strip(), "yeni": yeni.strip(),
                             "traintest_sha256_lf": sha}
    return mod


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("'--' sonrasina run.py argumanlari gerekli")
    i = argv.index("--")
    kendi, run_args = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--rakip-kok", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--progress", required=True)
    ap.add_argument("--adim-ofset", type=int, default=0)
    ap.add_argument("--bilgi", required=True)
    ap.add_argument("--tahmin-dizini", required=True)
    ap.add_argument("--ses-shim", choices=["oto", "zorla", "kapali"], default="oto")
    ap.add_argument("--yoklama-wav", default=None, help="Y1 icin torchaudio.load yoklama dosyasi")
    ap.add_argument("--deg-batch", type=int, default=0,
                    help="Y5d YEDEK (vars. 0=KAPALI): degerlendirme batch'i (run.py: batch_size*2)")
    ap.add_argument("--varyant", choices=VARYANTLAR, default=None, help="K4 varyant mudahalesi (V1/V2); vars. yok")
    ap.add_argument("--eat-ckpt", default=None, help="V2: EAT model.safetensors yolu")
    a = ap.parse_args(kendi)

    rakip = Path(a.rakip_kok).resolve()
    src = rakip / "src"
    progress = Path(a.progress).resolve()
    bilgi_yol = Path(a.bilgi).resolve()
    tahmin_dir = Path(a.tahmin_dizini).resolve()
    tahmin_dir.mkdir(parents=True, exist_ok=True)

    # run_esc.sh: cwd = egs/esc50; run.py ../../src/run.py olarak cagrilir -> sys.path[0] = src
    os.chdir(rakip / "egs" / "esc50")
    sys.path.insert(0, str(src))

    bilgi = {"fold": a.fold, "seed": a.seed, "baslangic": time.time(), "mudahaleler": []}

    import numpy as np
    import torch
    import torchaudio

    # Y1
    def _sf_load(filepath, frame_offset=0, num_frames=-1, normalize=True, channels_first=True,
                 format=None, buffer_size=4096, backend=None):
        import soundfile as sf
        veri, sr = sf.read(str(filepath), dtype="float32", always_2d=True)  # [T, C], int16/32768
        if frame_offset or (num_frames is not None and num_frames > 0):
            son = None if num_frames is None or num_frames < 0 else frame_offset + num_frames
            veri = veri[frame_offset:son]
        t = torch.from_numpy(np.ascontiguousarray(veri.T if channels_first else veri))
        return t, sr

    shim = False
    if a.ses_shim == "zorla":
        shim = True
    elif a.ses_shim == "oto":
        try:
            x, sr = torchaudio.load(a.yoklama_wav)
            y, sr2 = _sf_load(a.yoklama_wav)
            bilgi["torchaudio_load_vs_soundfile_maks_fark"] = float((x - y).abs().max()) if x.shape == y.shape else None
        except Exception as e:  # torchcodec yok vb.
            shim = True
            bilgi["torchaudio_load_hatasi"] = f"{type(e).__name__}: {str(e)[:200]}"
    if shim:
        torchaudio.load = _sf_load
        bilgi["mudahaleler"].append("Y1 torchaudio.load->soundfile")
    bilgi["ses_shim"] = shim

    # Y4
    random.seed(a.seed)
    np.random.seed(a.seed % (2 ** 32))
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    bilgi["mudahaleler"].append(f"Y4 tohum={a.seed}")
    bilgi["varyant"] = a.varyant

    if a.varyant == "h01_softce":
        traintest_softce_yukle(src, bilgi)  # V1: sys.modules['traintest'] = yamali (bellekte) kopya
    import traintest  # resmi modul (src/traintest.py), degistirilmeden (V1'de: tek satiri bellekte yamali kopya)

    if a.varyant in ("h02_eat", "h04_eat_ssl"):  # V2/V2': run.py'nin models.ASTModel(...) cagrisi EAT adaptorune gider
        if not a.eat_ckpt or not Path(a.eat_ckpt).exists():
            raise SystemExit(f"HATA (V2): --eat-ckpt yok: {a.eat_ckpt}")
        import models  # src/models (run.py ayni modul nesnesini import eder)
        sys.path.insert(1, str(EAT_DIZIN))  # sys.path[0] = src kalir (run.py basepath hesabi)
        import eat_adaptor
        bilgi["eat_yukleme"] = {}
        bilgi["eat_kod_sha256"] = eat_adaptor.kod_dogrula()
        fabrika = eat_adaptor.ast_yerine_fabrika(a.eat_ckpt, bilgi["eat_yukleme"])
        if a.varyant == "h04_eat_ssl":
            def _h04_fabrika(*args, **kw):
                m = fabrika(*args, **kw)
                r = bilgi["eat_yukleme"]
                kotu = {k: r.get(k) for k, v in (("ckpt_anahtar_sayisi", 150), ("yuklenen_tensor", 150),
                                                 ("eksik", []), ("artan", [])) if r.get(k) != v}
                if kotu:
                    raise RuntimeError(f"H04 MEKANIK DUR: SSL ckpt anahtar eslemesi beklenen degil: {kotu}")
                print(f"[H04] SSL-only init ({Path(a.eat_ckpt).parent.name[:8]}…): 150/150 tensor, eksik/artan yok", flush=True)
                return m
            models.ASTModel = _h04_fabrika
            bilgi["mudahaleler"].append("V2' h04_eat_ssl models.ASTModel -> eat_adaptor.EATSiniflandirici (SSL-only ckpt, siki kabul)")
        else:
            models.ASTModel = fabrika
            bilgi["mudahaleler"].append("V2 h02_eat models.ASTModel -> eat_adaptor.EATSiniflandirici")

    durum = {"adim": a.adim_ofset, "epoch": 0, "epoch_kayip": [], "ilk_kayiplar": [], "son_kayiplar": [],
             "acc_epoch": None, "son_epoch_kayip": None, "mem": {}}

    # Y5 — bellek olcumu (yalniz CUDA; CPU'da hicbir sey yapmaz)
    GIB = float(1 << 30)
    cuda_var = torch.cuda.is_available()
    n_gpu = torch.cuda.device_count() if cuda_var else 0
    alloc_conf = {k: os.environ.get(k) for k in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")}
    bilgi["y5"] = {"alloc_conf": alloc_conf, "empty_cache_validate": True, "deg_batch": a.deg_batch or None,
                   "cuda": cuda_var}
    bilgi["mudahaleler"].append("Y5 bellek (expandable_segments env + validate sonrasi empty_cache + olcum)"
                                + (f" + deg_batch={a.deg_batch}" if a.deg_batch else ""))
    bilgi["bellek_epoch"] = []
    if cuda_var:
        for i in range(n_gpu):
            bilgi[f"mem_toplam_gib_gpu{i}"] = round(torch.cuda.get_device_properties(i).total_memory / GIB, 3)

    def bellek_olc(epoch):
        """Bu epoch'un (egitim + degerlendirme) GPU basina tepe bellegi; sonra tepe sayaci sifirlanir."""
        if not cuda_var:
            return None
        e = {"epoch": epoch}
        for i in range(n_gpu):
            al = torch.cuda.max_memory_allocated(i) / GIB
            rz = torch.cuda.max_memory_reserved(i) / GIB
            e[f"gpu{i}_tepe_gib"] = round(al, 3)
            e[f"gpu{i}_rezerve_tepe_gib"] = round(rz, 3)
            k, kr = f"mem_tepe_gib_gpu{i}", f"mem_rezerve_tepe_gib_gpu{i}"
            durum["mem"][k] = round(max(durum["mem"].get(k, 0.0), al), 3)
            durum["mem"][kr] = round(max(durum["mem"].get(kr, 0.0), rz), 3)
            torch.cuda.reset_peak_memory_stats(i)
        if "y5_expandable_dogrulandi" not in bilgi:
            try:  # allocator gercekten expandable segment kullaniyor mu (snapshot alani; surume bagli)
                seg = torch.cuda.memory_snapshot()
                bilgi["y5_expandable_dogrulandi"] = (any(bool(s.get("is_expandable")) for s in seg)
                                                     if seg and "is_expandable" in seg[0] else None)
            except Exception as ex:  # noqa: BLE001
                bilgi["y5_expandable_dogrulandi"] = None
                bilgi["y5_snapshot_hatasi"] = f"{type(ex).__name__}: {str(ex)[:120]}"
        bilgi["bellek_epoch"].append(e)
        bilgi.update(durum["mem"])
        print("[Y5] epoch %s bellek tepe (GiB) " % epoch
              + " | ".join(f"gpu{i}: ayrilan {e[f'gpu{i}_tepe_gib']:.2f} / rezerve {e[f'gpu{i}_rezerve_tepe_gib']:.2f}"
                           f" / toplam {bilgi.get(f'mem_toplam_gib_gpu{i}', 0):.2f}" for i in range(n_gpu)), flush=True)
        return e

    def progress_yaz():
        ek = durum["epoch_kayip"]
        kayip = (sum(ek) / len(ek)) if ek else durum["son_epoch_kayip"]
        pr = {"adim": durum["adim"], "fold": a.fold, "epoch": durum["epoch"],
              "loss": kayip if kayip is not None else None, "zaman": time.time()}
        if durum["acc_epoch"] is not None:
            pr["acc_epoch"] = durum["acc_epoch"]
        pr.update(durum["mem"])
        try:
            atomik_json(progress, pr)
        except OSError:
            pass

    # Y3a
    class _KayitCE(torch.nn.CrossEntropyLoss):
        def forward(self, input, target):  # noqa: A002
            kayip = super().forward(input, target)
            if torch.is_grad_enabled():  # yalniz egitim adimi (validate no_grad altinda)
                v = float(kayip.detach().float().item())
                durum["adim"] += 1
                durum["epoch_kayip"].append(v)
                if len(durum["ilk_kayiplar"]) < 5:
                    durum["ilk_kayiplar"].append(v)
                durum["son_kayiplar"] = (durum["son_kayiplar"] + [v])[-5:]
                if durum["adim"] % 5 == 0 or not math.isfinite(v):
                    progress_yaz()
            return kayip

    class _NnVekil:
        CrossEntropyLoss = _KayitCE

        def __getattr__(self, ad):
            return getattr(torch.nn, ad)

    traintest.nn = _NnVekil()

    # Y3b
    _orj_validate = traintest.validate
    _deg_loader = {}

    def _validate(audio_model, val_loader, args, epoch):
        if a.deg_batch and a.deg_batch > 0 and val_loader.batch_size != a.deg_batch:
            # Y5d YEDEK (vars. kapali): ayni dataset/sira/isci/pin_memory, yalniz batch boyu farkli.
            # Iterator olusturma torch RNG'sinden yine tek ornek ceker -> egitim RNG akisi degismez.
            k = id(val_loader)
            if k not in _deg_loader:
                _deg_loader[k] = torch.utils.data.DataLoader(
                    val_loader.dataset, batch_size=a.deg_batch, shuffle=False,
                    num_workers=val_loader.num_workers, pin_memory=True)
            val_loader = _deg_loader[k]
        stats, loss = _orj_validate(audio_model, val_loader, args, epoch)
        if isinstance(epoch, int):
            bellek_olc(epoch)  # Y5c: egitim+degerlendirme tepe bellegi (empty_cache'ten ONCE)
        # Y5b: degerlendirmenin onbellekte biraktigi bloklari birak (sayisal etki yok)
        gc.collect()
        if cuda_var:
            torch.cuda.empty_cache()
        if isinstance(epoch, int):
            exp = Path(args.exp_dir)
            p = exp / "predictions" / f"predictions_{epoch}.csv"
            if p.exists():
                shutil.copy2(p, tahmin_dir / p.name)
            t = exp / "predictions" / "target.csv"
            if t.exists() and not (tahmin_dir / "target.csv").exists():
                shutil.copy2(t, tahmin_dir / "target.csv")
            for e in range(1, epoch):
                m = exp / "models" / f"audio_model.{e}.pth"
                if m.exists() and not getattr(args, "wa", False):
                    m.unlink()
            ek = durum["epoch_kayip"]
            durum["son_epoch_kayip"] = (sum(ek) / len(ek)) if ek else None
            durum["epoch_kayip"] = []
            durum["epoch"] = epoch
            durum["acc_epoch"] = float(stats[0]["acc"])
            progress_yaz()
        return stats, loss

    traintest.validate = _validate

    # Y3c
    _orj_train = traintest.train

    def _train(audio_model, train_loader, test_loader, args):
        bilgi["param_sayisi"] = int(sum(p.numel() for p in audio_model.parameters()))
        bilgi["param_egitilebilir"] = int(sum(p.numel() for p in audio_model.parameters() if p.requires_grad))
        bilgi["egitim_ornek"] = len(train_loader.dataset)
        bilgi["degerlendirme_ornek"] = len(test_loader.dataset)
        bilgi["adim_per_epoch"] = len(train_loader)
        bilgi["cuda"] = torch.cuda.is_available()
        bilgi["gpu_sayisi"] = torch.cuda.device_count()
        bilgi["gpu_adlari"] = [torch.cuda.get_device_name(k) for k in range(torch.cuda.device_count())]
        t0 = time.time()
        r = _orj_train(audio_model, train_loader, test_loader, args)
        bilgi["egitim_sure_sn"] = round(time.time() - t0, 1)
        return r

    traintest.train = _train

    bilgi["surumler"] = {"python": platform.python_version(), "torch": torch.__version__,
                         "torchaudio": torchaudio.__version__, "numpy": np.__version__,
                         "cuda_derleme": torch.version.cuda, "cudnn": torch.backends.cudnn.version()
                         if torch.cuda.is_available() else None}
    try:
        import timm
        bilgi["surumler"]["timm"] = timm.__version__
    except Exception:
        pass
    bilgi["run_args"] = run_args

    # Y2 (yalniz Windows yerel akis testi; tum importlardan SONRA, run.py'den hemen once)
    if not hasattr(os, "uname"):
        _u = platform.uname()
        _un = (_u.system, _u.node, _u.release, _u.version, _u.machine)  # posix os.uname 5'lisi
        os.uname = lambda: _un  # type: ignore[attr-defined]
        bilgi["mudahaleler"].append("Y2 os.uname (Windows)")

    sys.argv = [str(src / "run.py")] + run_args
    hata = None
    try:
        runpy.run_path(str(src / "run.py"), run_name="__main__")
    except SystemExit as e:
        if e.code not in (None, 0):
            hata = f"SystemExit({e.code})"
    except BaseException as e:  # bilgi yine yazilsin
        hata = f"{type(e).__name__}: {e}"
        raise
    finally:
        bilgi["bitis"] = time.time()
        bilgi["hata"] = hata
        if cuda_var:  # hata aninda (or. OOM) son kesitin tepe bellegi — teshis icin
            try:
                bilgi["bellek_son_kesit"] = {
                    f"gpu{i}": {"tepe_gib": round(torch.cuda.max_memory_allocated(i) / GIB, 3),
                                "rezerve_tepe_gib": round(torch.cuda.max_memory_reserved(i) / GIB, 3),
                                "simdi_ayrilan_gib": round(torch.cuda.memory_allocated(i) / GIB, 3),
                                "simdi_rezerve_gib": round(torch.cuda.memory_reserved(i) / GIB, 3)}
                    for i in range(n_gpu)}
            except Exception:  # noqa: BLE001
                pass
        bilgi["kayip_ilk5"] = durum["ilk_kayiplar"]
        bilgi["kayip_son5"] = durum["son_kayiplar"]
        bilgi["son_adim"] = durum["adim"]
        atomik_json(bilgi_yol, bilgi)
    return 0 if hata is None else 3


if __name__ == "__main__":
    sys.exit(main())

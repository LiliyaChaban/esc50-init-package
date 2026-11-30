#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ckpt_hazirla.py — H02: EAT-base (AS-2M SSL + AS-2M denetimli) agirligini PINLI revizyondan indirir,
sha256'yi HF LFS oid'ine karsi dogrular, pinli kodla yukleme raporu cikarir ve (istege bagli) 527 sinifli
AS-2M basiyla birkac ESC-50 klibinde saglik kontrolu yapar.

  python varyantlar/h02_eat_init/ckpt_hazirla.py                # indir + dogrula + yukleme raporu
  python varyantlar/h02_eat_init/ckpt_hazirla.py --saglik       # + AS-2M basiyla 4 ESC-50 klibi (CPU yeter)

Hedef dosya: $EAT_CKPT veya WS/data/hf_cache/eat/<rev>/model.safetensors (data/hf_cache/ .gitignore'da;
Kaggle paketlemesi bu klasoru silmez ama zip'e de koymaz). Kayit: WS/env/eat_ckpt_kaynak.json
Cikis: 0 hazir · 2 basarisiz (indirme/sha256/yukleme raporu).
"""
import argparse
import csv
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
sys.path.insert(0, str(BURASI))
import eat_adaptor as A  # noqa: E402

AG = A.KAYNAK["agirlik"]
REV = A.KAYNAK["hf_rev"]
KAYIT = WS / "env" / "eat_ckpt_kaynak.json"
AS_ETIKET = WS / "rakip" / "ast" / "egs" / "audioset" / "data" / "class_labels_indices.csv"
SAGLIK_KLIPLER = {  # ESC-50 klibi -> AS-2M ilk 3'te beklenen etiketlerden biri (AST KURULUM §6 kontrolunun esi)
    "1-100032-A-0.wav": ("dog", {"Dog", "Bark", "Animal", "Domestic animals, pets", "Bow-wow", "Yip", "Growling"}),
    "1-100038-A-14.wav": ("chirping_birds", {"Bird", "Bird vocalization, bird call, bird song", "Chirp, tweet",
                                             "Animal", "Wild animals", "Bird flight, flapping wings"}),
    "1-115545-A-48.wav": ("fireworks", {"Fireworks", "Explosion", "Firecracker", "Gunshot, gunfire", "Bang",
                                        "Burst, pop", "Boom"}),
    "1-17367-A-10.wav": ("rain", {"Rain", "Raindrop", "Rain on surface", "Water", "Drip"}),
}


def hedef_yol():
    e = os.environ.get("EAT_CKPT")
    return Path(e) if e else WS / "data" / "hf_cache" / "eat" / REV / AG["dosya"]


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
    print(f"[eat_ckpt] indirildi {hedef.stat().st_size/1e6:.1f} MB, {time.time()-t0:.0f}s")


def hazirla():
    y = hedef_yol()
    if not (y.exists() and y.stat().st_size == AG["boyut_bayt"]):
        print(f"[eat_ckpt] indiriliyor: {AG['url']}")
        indir(AG["url"], y)
    sha = A.sha256_dosya(y)
    if sha != AG["sha256_hf_lfs_oid"]:
        y.unlink(missing_ok=True)
        raise SystemExit(f"HATA: EAT ckpt sha256 {sha} != pin {AG['sha256_hf_lfs_oid']} (silindi)")
    return y, sha


def fbank(wav: Path, hedef_uzunluk, mean, std):
    """AST dataloader._wav2fbank + normalizasyon ile birebir (EAT README/veri kodu ile ayni parametreler)."""
    import soundfile as sf
    import torch
    import torchaudio
    x, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    w = torch.from_numpy(x.T.copy())
    w = w - w.mean()
    fb = torchaudio.compliance.kaldi.fbank(w, htk_compat=True, sample_frequency=sr, use_energy=False,
                                           window_type="hanning", num_mel_bins=128, dither=0.0, frame_shift=10)
    p = hedef_uzunluk - fb.shape[0]
    fb = torch.nn.functional.pad(fb, (0, 0, 0, p)) if p > 0 else fb[:hedef_uzunluk]
    return (fb - mean) / (std * 2)


def saglik(ckpt):
    import torch
    veri = Path(os.environ.get("ESC50_VERI_KOK") or (WS / "data")) / "ESC-50-master" / "audio_16k"
    if not veri.exists():
        print(f"[eat_ckpt] saglik kontrolu atlandi: {veri} yok")
        return None
    adlar = {}
    with open(AS_ETIKET, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            adlar[int(r["index"])] = r["display_name"]
    rap = {}
    m, _ = A.eat_yukle("finetune", ckpt, rap)
    m.eval()
    sonuc = {"yukleme": {k: rap[k] for k in ("eksik", "artan", "bas_disi_eksik_sayisi", "bas_disi_artan_sayisi")},
             "klipler": {}, "normalizasyon": list(A.EAT_NORM)}
    tutan = 0
    for klip, (esc, beklenen) in SAGLIK_KLIPLER.items():
        k = {"esc50_sinif": esc}
        for T in (1024, 512):
            x = fbank(veri / klip, T, *A.EAT_NORM).unsqueeze(0).unsqueeze(0)  # [1,1,T,F]
            with torch.no_grad():
                p = torch.sigmoid(m(x))[0]
            top = torch.topk(p, 3)
            k[f"ilk3_T{T}"] = [[adlar[int(i)], round(float(v), 3)] for v, i in zip(top.values, top.indices)]
        k["mantikli_T1024"] = any(a in beklenen for a, _ in k["ilk3_T1024"])
        k["mantikli_T512"] = any(a in beklenen for a, _ in k["ilk3_T512"])
        tutan += int(k["mantikli_T512"])
        sonuc["klipler"][klip] = k
        print(f"[eat_ckpt] saglik {klip} ({esc}): T1024 {k['ilk3_T1024']} | T512 {k['ilk3_T512']}")
    sonuc["mantikli_T512"] = f"{tutan}/{len(SAGLIK_KLIPLER)}"
    return sonuc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--saglik", action="store_true")
    a = ap.parse_args()
    try:
        y, sha = hazirla()
        kod = A.kod_dogrula()
        rap = {}
        sd = A.ckpt_oku(y)
        parmak = A.tensor_parmakizi(sd)
        m = A.EATSiniflandirici(50, y, input_fdim=128, input_tdim=512, rapor=rap)
        del m
    except (RuntimeError, SystemExit, OSError) as e:
        print(f"HATA: {e}")
        return 2
    kayit = {"hf_repo": A.KAYNAK["hf_repo"], "hf_rev": REV, "url": AG["url"], "dosya": str(y),
             "dosya_sha256": sha, "sha256_pin_esit": True, "boyut_bayt": y.stat().st_size,
             "tensor_parmakizi": parmak, "tensor_sayisi": len(sd),
             "param_ckpt_toplam": int(sum(v.numel() for v in sd.values())),
             "kod_sha256": kod, "yukleme_raporu_adaptor": rap,
             "normalizasyon": {"mean": A.EAT_NORM[0], "std": A.EAT_NORM[1], "formul": "(x-mean)/(2*std)"},
             "zaman": datetime.now().isoformat(timespec="seconds")}
    if a.saglik:
        kayit["saglik_as2m_basi"] = saglik(y)
    eski = json.loads(KAYIT.read_text(encoding="utf-8")) if KAYIT.exists() else {}
    if "saglik_as2m_basi" in eski and "saglik_as2m_basi" not in kayit:
        kayit["saglik_as2m_basi"] = eski["saglik_as2m_basi"]  # yerelde yapilan saglik kontrolu korunur
    KAYIT.parent.mkdir(parents=True, exist_ok=True)
    KAYIT.write_text(json.dumps(kayit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eat_ckpt] hazir: {y} sha256 {sha[:16]}… parmak izi {parmak[:16]}… eksik {rap['eksik']} artan "
          f"{rap['artan']} (bas disi {rap['bas_disi_eksik_sayisi']}/{rap['bas_disi_artan_sayisi']}) -> {KAYIT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

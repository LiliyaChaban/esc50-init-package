#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ast_ckpt_hazirla.py — AST-P'nin AudioSet checkpoint'ini (audioset_10_10_0.4593.pth) resmi kodun
bekledigi yere koyar: rakip/ast/pretrained_models/audioset_10_10_0.4593.pth
(ast_models.py bu yolu cwd=egs/esc50'ye gore '../../pretrained_models/...' olarak okur).

Kaynak sirasi:
  1. Resmi Dropbox baglantisi (ast_models.py icindeki URL, sonra README'deki URL).
     2026-10-05'te ikisi de "Link Temporarily Disabled" HTML sayfasi dondurdu; indirilen dosya
     torch zip arsivi degilse (ilk baytlar 'PK') REDDEDILIR.
  2. Yedek: HF aynasi MIT/ast-finetuned-audioset-10-10-0.4593 @ f826b80d (BSD-3-Clause).
     HF dosyasi, transformers'in resmi donusum betigiyle (convert_audio_spectrogram_transformer_
     original_to_pytorch.py) AYNI .pth'den uretilmistir: yalniz anahtar yeniden adlandirma + qkv'nin
     q/k/v'ye bolunmesi + kullanilmayan 'module.v.head*' / 'module.v.head_dist*' anahtarlarinin
     silinmesi. Bu betik o donusumu TERSINE cevirir (q,k,v -> qkv birlestirme; ad geri cevirme).
     Kayipsizdir: tensorler bit-bit aynidir. Eksik kalan 4 anahtar (v.head, v.head_dist) AST'nin
     forward'unda kullanilmaz (mlp_head kullanilir); AST checkpoint'i zaten strict=False yukler.

Dogrulama: yeniden kurulan sozluk, AST'nin kendi ic modelinin (ASTModel(label_dim=527,
input_tdim=1024, imagenet_pretrain=False, audioset_pretrain=False) + DataParallel) state_dict'iyle
anahtar/sekil olarak karsilastirilir; eksik anahtar yalniz head/head_dist olmali, fazla anahtar 0.

Cikti: <pth> ve env/ast_ckpt_kaynak.json (kaynak, sha256, tensor parmak izi).
Kullanim (WS kokunden):
  python scripts/ast_ckpt_hazirla.py                 # Dropbox -> HF yedek
  python scripts/ast_ckpt_hazirla.py --yalniz-hf     # dogrudan HF yedek
  python scripts/ast_ckpt_hazirla.py --karsilastir   # hem Dropbox hem HF varsa tensorleri karsilastir
Cikis kodu: 0 hazir, 2 basarisiz.
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.request
from collections import OrderedDict
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
RAKIP = WS / "rakip" / "ast"
HEDEF = RAKIP / "pretrained_models" / "audioset_10_10_0.4593.pth"

DROPBOX_URLLER = [
    "https://www.dropbox.com/s/cv4knew8mvbrnvq/audioset_0.4593.pth?dl=1",          # ast_models.py@31088be
    "https://www.dropbox.com/s/ca0b1v2nlxzyeb4/audioset_10_10_0.4593.pth?dl=1",    # README@31088be
]
HF_REPO = "MIT/ast-finetuned-audioset-10-10-0.4593"
HF_REV = "f826b80d28226b62986cc218e5cec390b1096902"
HF_DOSYA = "model.safetensors"
HF_SHA256 = "ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d"  # HF API lfs.oid
HF_URL = f"https://huggingface.co/{HF_REPO}/resolve/{HF_REV}/{HF_DOSYA}"
KULLANILMAYAN = {"module.v.head.weight", "module.v.head.bias", "module.v.head_dist.weight", "module.v.head_dist.bias"}


def sha256_dosya(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def tensor_parmakizi(sd: dict, anahtarlar=None) -> str:
    """Anahtar adi + dtype + sekil + ham bayt; siralı. Dosya bicimine bagimsiz kayipsizlik kaniti."""
    import torch
    h = hashlib.sha256()
    for k in sorted(anahtarlar if anahtarlar is not None else sd.keys()):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.dtype != torch.bool else t.numpy().tobytes())
    return h.hexdigest()


def indir(url: str, hedef: Path, zaman=1800):
    hedef.parent.mkdir(parents=True, exist_ok=True)
    tmp = hedef.with_name(hedef.name + ".indiriliyor.pth")  # *.pth -> rakip .gitignore kapsaminda
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (k3-rakip-kurucu)"})
    with urllib.request.urlopen(req, timeout=zaman) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    os.replace(tmp, hedef)


def torch_arsivi_mi(p: Path) -> bool:
    try:
        with open(p, "rb") as f:
            bas = f.read(4)
        return bas[:2] == b"PK" and p.stat().st_size > 300_000_000
    except OSError:
        return False


def ast_ic_model_anahtarlari():
    """AST'nin kendi kodundan ic modelin (527 sinif, 1024 kare) state_dict anahtar/sekilleri."""
    import torch
    src = str(RAKIP / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    eski = os.getcwd()
    os.chdir(RAKIP / "egs" / "esc50")  # ast_models.py TORCH_HOME'u goreli ayarlar
    try:
        from models.ast_models import ASTModel  # resmi kod, degistirilmeden
        m = ASTModel(label_dim=527, fstride=10, tstride=10, input_fdim=128, input_tdim=1024,
                     imagenet_pretrain=False, audioset_pretrain=False, model_size="base384", verbose=False)
        sd = torch.nn.DataParallel(m).state_dict()
    finally:
        os.chdir(eski)
    return OrderedDict((k, tuple(v.shape)) for k, v in sd.items())


def hf_anahtari(orijinal: str) -> str:
    """transformers donusum betigindeki rename_key ile birebir (qkv haric)."""
    name = orijinal
    if "module.v" in name:
        name = name.replace("module.v", "audio_spectrogram_transformer")
    if "cls_token" in name:
        name = name.replace("cls_token", "embeddings.cls_token")
    if "dist_token" in name:
        name = name.replace("dist_token", "embeddings.distillation_token")
    if "pos_embed" in name:
        name = name.replace("pos_embed", "embeddings.position_embeddings")
    if "patch_embed.proj" in name:
        name = name.replace("patch_embed.proj", "embeddings.patch_embeddings.projection")
    if "blocks" in name:
        name = name.replace("blocks", "encoder.layer")
    if "attn.proj" in name:
        name = name.replace("attn.proj", "attention.output.dense")
    if "attn" in name:
        name = name.replace("attn", "attention.self")
    if "norm1" in name:
        name = name.replace("norm1", "layernorm_before")
    if "norm2" in name:
        name = name.replace("norm2", "layernorm_after")
    if "mlp.fc1" in name:
        name = name.replace("mlp.fc1", "intermediate.dense")
    if "mlp.fc2" in name:
        name = name.replace("mlp.fc2", "output.dense")
    if "audio_spectrogram_transformer.norm" in name:
        name = name.replace("audio_spectrogram_transformer.norm", "audio_spectrogram_transformer.layernorm")
    if "module.mlp_head.0" in name:
        name = name.replace("module.mlp_head.0", "classifier.layernorm")
    if "module.mlp_head.1" in name:
        name = name.replace("module.mlp_head.1", "classifier.dense")
    return name


def hf_yukle(p: Path) -> dict:
    try:
        from safetensors.torch import load_file
        return dict(load_file(str(p)))
    except ImportError:
        raise SystemExit("safetensors gerekli: pip install safetensors")


def hf_den_kur(hf_yol: Path):
    import torch
    beklenen = ast_ic_model_anahtarlari()
    hf = hf_yukle(hf_yol)
    kullanilan = set()
    sd = OrderedDict()
    for k, sekil in beklenen.items():
        if k in KULLANILMAYAN:
            continue
        if ".attn.qkv." in k:
            i = int(k.split(".")[3])
            tur = k.rsplit(".", 1)[1]  # weight | bias
            parcalar = []
            for q in ("query", "key", "value"):
                hk = f"audio_spectrogram_transformer.encoder.layer.{i}.attention.attention.{q}.{tur}"
                parcalar.append(hf[hk]); kullanilan.add(hk)
            t = torch.cat(parcalar, dim=0)
        else:
            hk = hf_anahtari(k)
            t = hf[hk]; kullanilan.add(hk)
        if tuple(t.shape) != sekil:
            raise SystemExit(f"SEKIL UYUMSUZ {k}: hf {tuple(t.shape)} != ast {sekil}")
        sd[k] = t.clone().contiguous()
    artan = sorted(set(hf) - kullanilan)
    eksik = sorted(set(beklenen) - set(sd))
    if artan:
        raise SystemExit(f"HF'de kullanilmayan anahtar kaldi (donusum eksik): {artan[:5]}")
    if set(eksik) != KULLANILMAYAN:
        raise SystemExit(f"Beklenmeyen eksik anahtar: {eksik}")
    return sd, eksik


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yalniz-hf", action="store_true")
    ap.add_argument("--karsilastir", action="store_true", help="Dropbox dosyasi da varsa HF kurulumuyla tensor karsilastir")
    ap.add_argument("--hf-onbellek", default=str(WS / "data" / "hf_cache" / "ast_hf" / HF_DOSYA))
    ap.add_argument("--zorla", action="store_true")
    a = ap.parse_args()
    import torch

    kaynak_json = WS / "env" / "ast_ckpt_kaynak.json"  # rakip/ icine dosya yazilmaz (git status temiz kalir)
    if HEDEF.exists() and kaynak_json.exists() and not a.zorla and not a.karsilastir:
        print(f"[ckpt] hazir: {HEDEF}\n{kaynak_json.read_text(encoding='utf-8')}")
        return 0

    bilgi = {"hedef": str(HEDEF.relative_to(WS)).replace("\\", "/")}
    dropbox_dosya = HEDEF.with_name("audioset_10_10_0.4593.dropbox.pth")
    if not a.yalniz_hf:
        for url in DROPBOX_URLLER:
            try:
                print(f"[ckpt] Dropbox deneniyor: {url}")
                indir(url, dropbox_dosya)
                if torch_arsivi_mi(dropbox_dosya):
                    print("[ckpt] Dropbox dosyasi gecerli torch arsivi")
                    break
                print(f"[ckpt] Dropbox yaniti checkpoint degil ({dropbox_dosya.stat().st_size} B; buyuk olasilikla "
                      f"'Link Temporarily Disabled' sayfasi) -> reddedildi")
                dropbox_dosya.unlink()
            except Exception as e:
                print(f"[ckpt] Dropbox hatasi: {type(e).__name__}: {e}")
                if dropbox_dosya.exists():
                    dropbox_dosya.unlink()

    hf_sd = None
    if a.yalniz_hf or not dropbox_dosya.exists() or a.karsilastir:
        hf_yol = Path(a.hf_onbellek)
        if not (hf_yol.exists() and sha256_dosya(hf_yol) == HF_SHA256):
            print(f"[ckpt] HF indiriliyor: {HF_URL}")
            indir(HF_URL, hf_yol)
        s = sha256_dosya(hf_yol)
        if s != HF_SHA256:
            print(f"[ckpt] HATA: HF sha256 {s} != beklenen {HF_SHA256}")
            return 2
        hf_sd, eksik = hf_den_kur(hf_yol)
        bilgi.update({"hf_repo": HF_REPO, "hf_rev": HF_REV, "hf_dosya_sha256": s,
                      "hf_eksik_anahtarlar_kullanilmayan": eksik,
                      "hf_tensor_parmakizi": tensor_parmakizi(hf_sd)})

    if dropbox_dosya.exists():
        sd = torch.load(str(dropbox_dosya), map_location="cpu")
        ortak = sorted(set(sd) - KULLANILMAYAN)
        bilgi.update({"kaynak": "dropbox (resmi)", "dropbox_sha256": sha256_dosya(dropbox_dosya),
                      "dropbox_tensor_parmakizi_kullanilan": tensor_parmakizi(sd, ortak)})
        if hf_sd is not None:
            ayni = set(ortak) == set(hf_sd) and all(torch.equal(sd[k], hf_sd[k]) for k in ortak)
            bilgi["dropbox_hf_bitbit_ayni"] = bool(ayni)
            print(f"[ckpt] Dropbox vs HF-ters-donusum (kullanilan {len(ortak)} tensor) bit-bit ayni: {ayni}")
        os.replace(dropbox_dosya, HEDEF)
    elif hf_sd is not None:
        torch.save(hf_sd, str(HEDEF))
        bilgi.update({"kaynak": "hf-ters-donusum (yedek; Dropbox erisilemedi)"})
    else:
        print("[ckpt] HATA: hicbir kaynak kullanilamadi")
        return 2
    bilgi["dosya_sha256"] = sha256_dosya(HEDEF)
    bilgi["boyut_bayt"] = HEDEF.stat().st_size
    kaynak_json.write_text(json.dumps(bilgi, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ckpt] yazildi: {HEDEF}\n{json.dumps(bilgi, ensure_ascii=False, indent=2)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""
eat_adaptor.py — H02 (init: AST-P -> EAT-base AS-2M SSL + AS-2M denetimli). AST'nin egitim dongusunun
(rakip/ast/src/traintest.py train/validate, DEGISMEZ) bekledigi model arayuzu.

  girdi  : [B, T=512, F=128] fbank (AST dataloader'i; normalizasyon (x - mean)/(2*std), mean/std koprude
           -4.268 / 4.569 = EAT HF model karti ve EAT veri kodu AS degerleri)
  EAT    : x.unsqueeze(1) -> [B, 1, T, F]   (EAT girdisi zaman x frekans; AST'nin transpose(2,3)'u YOK)
           Conv2d 16x16 / adim 16 -> 32 x 8 = 256 yama + 1 CLS = 257 belirtec; sabit 2B sin-cos konum
           gommesi (max_length 768 x 8) ilk 256 konuma kirpilir (EAT base.py:236 ile ayni)
  havuz  : CLS (x[:, 0]) — EAT'in kendi siniflandirma yolu (PredictionMode.CLS_TOKEN)
  bas    : mlp_head = Sequential(LayerNorm(768), Linear(768, 50)) — AST ast_models.py:132 ile AYNI yapi ve
           AYNI varsayilan PyTorch ilklendirmesi; AS-2M'nin 527 sinifli basi (fc_norm, head) ATILIR
  cikti  : logit [B, 50] (AST validate sigmoid uygular; metrik hesabi AST ile ayni)
  AMP    : forward @autocast() ile sarili (AST ASTModel.forward ile ayni; DataParallel yan is parcaciklari)

Agirlik yukleme: safetensors -> 'model.' oneki atilir -> EAT(model_variant='pretrain': bas Identity) +
load_state_dict(strict=False). KABUL: eksik = [] ve artan ⊆ {fc_norm.weight, fc_norm.bias, head.weight,
head.bias}; aksi halde RuntimeError (kart H02 'Mekanik DUR: bas disi eksik/artan anahtar > 0').
Kod butunlugu: eat_kod/ dosyalarinin sha256'si KAYNAK.json'a karsi dogrulanir (trust_remote_code YOK).
"""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
from torch.cuda.amp import autocast

BURASI = Path(__file__).resolve().parent
KOD = BURASI / "eat_kod"
KAYNAK = json.loads((KOD / "KAYNAK.json").read_text(encoding="utf-8"))
AS_BAS_ANAHTARLARI = {"fc_norm.weight", "fc_norm.bias", "head.weight", "head.bias"}
EAT_NORM = (-4.268, 4.569)  # HF model karti + EAT data/raw_audio_dataset.py:415-416 (AS global normalizasyonu)


def _sha_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sha256_dosya(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def kod_dogrula():
    """eat_kod/ dosyalari pinli revizyondaki baytlarla ayni mi (CRLF->LF normalize)."""
    kotu = {ad: _sha_lf(KOD / ad) for ad, beklenen in KAYNAK["sha256"].items()
            if not (KOD / ad).exists() or _sha_lf(KOD / ad) != beklenen}
    if kotu:
        raise RuntimeError(f"H02: eat_kod/ butunluk hatasi (KAYNAK.json sha256 tutmuyor): {sorted(kotu)}")
    return {ad: KAYNAK["sha256"][ad] for ad in KAYNAK["calisma_zamaninda_import_edilen"]}


def eat_config():
    c = json.loads((KOD / "config.json").read_text(encoding="utf-8"))
    c["img_size"] = tuple(c["img_size"])
    return SimpleNamespace(**c)


def eat_sinifi():
    kod_dogrula()
    if str(BURASI) not in sys.path:
        sys.path.append(str(BURASI))
    from eat_kod.eat_model import EAT  # noqa: E402  (pinli kopya; transformers gerekmez)
    return EAT


def tensor_parmakizi(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def ckpt_oku(yol):
    from safetensors.torch import load_file
    ham = load_file(str(yol))
    sd = {}
    for k, v in ham.items():
        if not k.startswith("model."):
            raise RuntimeError(f"H02: beklenmeyen ckpt anahtari (model. oneki yok): {k}")
        sd[k[len("model."):]] = v
    return sd


def eat_yukle(model_variant, ckpt_yol, rapor=None):
    """EAT'i pinli koddan kurar ve ckpt'yi yukler. model_variant='pretrain' -> kodlayici (bas yok);
    'finetune' -> AS-2M 527 basli tam model (yalniz saglik kontrolu icin)."""
    EAT = eat_sinifi()
    cfg = eat_config()
    cfg.model_variant = model_variant
    m = EAT(cfg)
    sincos = (m.fixed_positional_encoder.positions.detach().clone()
              if m.fixed_positional_encoder is not None else None)  # kurucunun urettigi sabit sin-cos
    sd = ckpt_oku(ckpt_yol)
    eksik, artan = m.load_state_dict(sd, strict=False)
    eksik, artan = sorted(eksik), sorted(artan)
    izinli_artan = AS_BAS_ANAHTARLARI if model_variant == "pretrain" else set()
    bas_disi_eksik = [k for k in eksik]
    bas_disi_artan = [k for k in artan if k not in izinli_artan]
    r = {"ckpt": str(ckpt_yol), "ckpt_anahtar_sayisi": len(sd), "model_variant": model_variant,
         "eksik": eksik, "artan": artan, "atilan_as2m_bas": sorted(set(artan) & izinli_artan),
         "bas_disi_eksik_sayisi": len(bas_disi_eksik), "bas_disi_artan_sayisi": len(bas_disi_artan),
         "yuklenen_tensor": len(sd) - len(artan),
         "konum_gommesi_ckpt_ile_sincos_esit": None}
    if sincos is not None and "fixed_positional_encoder.positions" in sd:
        r["konum_gommesi_ckpt_ile_sincos_maks_fark"] = float((sincos - sd["fixed_positional_encoder.positions"]).abs().max())
        r["konum_gommesi_ckpt_ile_sincos_esit"] = r["konum_gommesi_ckpt_ile_sincos_maks_fark"] < 1e-4  # float32 sin/cos yuvarlamasi (olculen 6.1e-5)
    if rapor is not None:
        rapor.update(r)
    if bas_disi_eksik or bas_disi_artan:
        raise RuntimeError(f"H02 MEKANIK DUR: bas disi eksik {bas_disi_eksik} / artan {bas_disi_artan}")
    return m, sd


class EATSiniflandirici(nn.Module):
    """AST ASTModel yerine: ayni cagri arayuzu (x: [B, T, F]) -> logit [B, label_dim]."""

    def __init__(self, label_dim, ckpt_yol, input_fdim=128, input_tdim=512, rapor=None):
        super().__init__()
        cfg = eat_config()
        if input_fdim != cfg.mel_bins:
            raise RuntimeError(f"H02: input_fdim {input_fdim} != EAT mel_bins {cfg.mel_bins}")
        if input_tdim % cfg.patch_size or input_tdim // cfg.patch_size > cfg.max_length:
            raise RuntimeError(f"H02: input_tdim {input_tdim} EAT yama/konum sinirina uymuyor")
        self.eat, _ = eat_yukle("pretrain", ckpt_yol, rapor)
        d = cfg.embed_dim
        # AST ast_models.py:132 ile ayni yapi ve ayni (varsayilan) ilklendirme
        self.mlp_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, label_dim))
        self.belirtec_sayisi = (input_tdim // cfg.patch_size) * (input_fdim // cfg.patch_size) + 1
        if rapor is not None:
            rapor["yeni_bas"] = ["mlp_head.0.weight", "mlp_head.0.bias", "mlp_head.1.weight", "mlp_head.1.bias"]
            rapor["belirtec_sayisi"] = self.belirtec_sayisi
            rapor["param_toplam"] = int(sum(p.numel() for p in self.parameters()))
            rapor["param_egitilebilir"] = int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    @autocast()
    def forward(self, x):
        # x: [B, T, F] (AST dataloader) -> EAT: [B, 1, T, F]
        x = x.unsqueeze(1)
        x = self.eat.encode(x)
        x = x[:, 0]                      # CLS
        return self.mlp_head(x)


def ast_yerine_fabrika(ckpt_yol, rapor: dict):
    """run.py'nin `models.ASTModel(label_dim=..., fstride=..., tstride=..., input_fdim=128, input_tdim=...,
    imagenet_pretrain=..., audioset_pretrain=..., model_size='base384')` cagrisini karsilar."""
    def ASTModel(label_dim=527, fstride=10, tstride=10, input_fdim=128, input_tdim=1024,
                 imagenet_pretrain=True, audioset_pretrain=False, model_size="base384", verbose=True):
        rapor["yok_sayilan_ast_argumanlari"] = {"fstride": fstride, "tstride": tstride,
                                                "imagenet_pretrain": imagenet_pretrain,
                                                "audioset_pretrain": audioset_pretrain, "model_size": model_size}
        m = EATSiniflandirici(label_dim, ckpt_yol, input_fdim=input_fdim, input_tdim=input_tdim, rapor=rapor)
        print(f"[H02] EAT-base AS-2M init: {rapor.get('yuklenen_tensor')} tensor yuklendi, atilan AS-2M basi "
              f"{rapor.get('atilan_as2m_bas')}, yeni bas {rapor.get('yeni_bas')}, belirtec {m.belirtec_sayisi}, "
              f"param {rapor.get('param_toplam')/1e6:.3f} M (egitilebilir {rapor.get('param_egitilebilir')/1e6:.3f} M)",
              flush=True)
        return m
    return ASTModel

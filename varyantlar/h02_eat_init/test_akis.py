#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
test_akis.py — H02 adaptoru icin yerel (CPU) birim testi; OLCUM DEGIL.
  1) cikti sekli: [B, 512, 128] -> [B, 50]; belirtec 257
  2) ileri-geri: kayip sonlu; bas + kodlayici parametrelerine gradyan gelir; sabit konum gommesine gelmez
  3) agirliklar gercekten yuklendi: EAT kodlayici tensorleri ckpt ile bit-bit ayni; rastgele ilklendirilmis
     ayni mimariden farkli
  4) DataParallel sarmalamasiyla (AST train() ile ayni) ayni cikti
  5) CPU autocast (bfloat16) altinda ileri-geri calisiyor (GPU fp16 AMP'nin yerel vekili)
  python varyantlar/h02_eat_init/test_akis.py
"""
import sys
from pathlib import Path

import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI))
import ckpt_hazirla as C  # noqa: E402
import eat_adaptor as A  # noqa: E402


def main():
    torch.manual_seed(0)
    ck = C.hedef_yol()
    rap = {}
    m = A.EATSiniflandirici(50, ck, input_fdim=128, input_tdim=512, rapor=rap)
    sonuc = {}
    x = torch.randn(2, 512, 128) * 0.5
    y = m(x)
    sonuc["cikti_sekli"] = tuple(y.shape)
    assert y.shape == (2, 50), y.shape
    print("[test_akis] 1 sekil tamam", flush=True)
    assert m.belirtec_sayisi == 257
    # 2) ileri-geri (yumusak hedefli CE, H01 ile ayni kayip turu de denenir)
    hedef = torch.zeros(2, 50); hedef[0, 0] = hedef[1, 49] = 1.0
    kayip = torch.nn.CrossEntropyLoss()(y, hedef.argmax(1))
    kayip.backward()
    g = {n: (p.grad is not None and bool(torch.isfinite(p.grad).all()) and float(p.grad.abs().sum()) > 0)
         for n, p in m.named_parameters() if p.requires_grad}
    sonuc["kayip"] = float(kayip)
    sonuc["gradyanli_parametre"] = f"{sum(g.values())}/{len(g)}"
    assert all(g.values()), [n for n, v in g.items() if not v][:5]
    pos = m.eat.fixed_positional_encoder.positions
    assert not pos.requires_grad and pos.grad is None
    sonuc["konum_gommesi_donuk"] = True
    print("[test_akis] 2 ileri-geri tamam", flush=True)
    # 3) agirliklar yuklendi mi
    sd = A.ckpt_oku(ck)
    esit = all(torch.equal(m.eat.state_dict()[k], sd[k]) for k in m.eat.state_dict())
    rastgele = A.eat_sinifi()(A.eat_config())
    farkli = not torch.equal(rastgele.state_dict()["blocks.0.attn.qkv.weight"], sd["blocks.0.attn.qkv.weight"])
    sonuc["kodlayici_ckpt_ile_bitbit_ayni"] = esit
    sonuc["rastgele_init_ckpt_den_farkli"] = farkli
    assert esit and farkli
    del rastgele
    print("[test_akis] 3 yukleme kaniti tamam", flush=True)
    # 4) DataParallel (CPU'da tek cihaz; AST train() modeli her zaman sarar)
    m.eval()
    with torch.no_grad():
        a1 = m(x)
        a2 = torch.nn.DataParallel(m)(x)
    sonuc["dataparallel_maks_fark"] = float((a1 - a2).abs().max())
    assert sonuc["dataparallel_maks_fark"] == 0.0
    print("[test_akis] 4 DataParallel tamam", flush=True)
    # 5) CPU autocast bf16 + yumusak hedefli CE (fp32 hedef) — bu CPU'da yavas olabilir; --bf16 ile
    if "--bf16" not in sys.argv:
        sonuc["autocast_bf16"] = "atlandi (--bf16 ile kos)"
        for k, v in sonuc.items():
            print(f"[test_akis] {k}: {v}")
        print("[test_akis] GECTI")
        return 0
    x = x[:1]; hedef = hedef[:1]
    m.train(); m.zero_grad()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        yb = m(x)
        kb = torch.nn.CrossEntropyLoss()(yb, hedef)
    kb.backward()
    sonuc["autocast_bf16_kayip_sonlu"] = bool(torch.isfinite(kb))
    assert sonuc["autocast_bf16_kayip_sonlu"]
    for k, v in sonuc.items():
        print(f"[test_akis] {k}: {v}")
    print("[test_akis] GECTI")
    return 0


if __name__ == "__main__":
    sys.exit(main())

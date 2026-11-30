#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
test_akis.py — H04 (SSL-only EAT init) yerel CPU birim testi; OLCUM DEGIL. H02 test_akis.py'nin esi.
  1) cikti [2,512,128] -> [2,50]; belirtec 257
  2) ileri-geri: kayip sonlu; butun egitilebilir parametrelerde (153) sonlu, sifirdan farkli gradyan; sabit konum gommesi donuk
  3) agirliklar gercekten yuklendi: kodlayicinin 150 tensoru SSL ckpt ile BIT-BIT ayni; ayni mimarinin rastgele
     ilklemesinden farkli; H02 (AS-2M ince ayarli) ckpt'inden farkli (ayni sinifin 'yanlis dosya' olasiligi)
  4) yeni bas (mlp_head) AST/H02 ile ayni varsayilan ilkleme: LayerNorm agirlik=1, bias=0; Linear Kaiming-uniform
  5) DataParallel sarmalamasi ayni cikti
  python varyantlar/h04_eat_ssl_init/test_akis.py
"""
import json
import sys
from pathlib import Path

import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI))
import ckpt_hazirla as C  # noqa: E402  (H04; H02 adaptorunu import eder)
A = C.A


def main():
    torch.manual_seed(0)
    ck = C.hedef_yol()
    rap = {}
    m = A.EATSiniflandirici(50, ck, input_fdim=128, input_tdim=512, rapor=rap)
    s = {"ckpt": str(ck), "yukleme": {k: rap[k] for k in ("ckpt_anahtar_sayisi", "yuklenen_tensor", "eksik", "artan")}}
    assert rap["eksik"] == [] and rap["artan"] == [] and rap["yuklenen_tensor"] == 150, s
    x = torch.randn(2, 512, 128) * 0.5
    y = m(x)
    s["cikti_sekli"] = list(y.shape)
    assert y.shape == (2, 50) and m.belirtec_sayisi == 257
    kayip = torch.nn.CrossEntropyLoss()(y, torch.tensor([0, 49]))
    kayip.backward()
    g = {n: (p.grad is not None and bool(torch.isfinite(p.grad).all()) and float(p.grad.abs().sum()) > 0)
         for n, p in m.named_parameters() if p.requires_grad}
    s["kayip"] = round(float(kayip), 4)
    s["gradyanli_parametre"] = f"{sum(g.values())}/{len(g)}"
    assert all(g.values()) and len(g) == 153, [n for n, v in g.items() if not v][:5]
    pos = m.eat.fixed_positional_encoder.positions
    assert not pos.requires_grad and pos.grad is None
    print("[h04 test_akis] 1-2 sekil + ileri-geri tamam", flush=True)
    sd = A.ckpt_oku(ck)
    msd = m.eat.state_dict()
    esit = sorted(k for k in msd if k in sd and torch.equal(msd[k], sd[k]))
    s["kodlayici_ckpt_ile_bitbit_ayni"] = f"{len(esit)}/{len(sd)}"
    assert len(esit) == len(sd) == 150 and set(msd) == set(sd)
    rastgele = A.eat_sinifi()(A.eat_config()).state_dict()
    s["rastgele_initten_farkli_tensor"] = sum(1 for k in sd if not torch.equal(rastgele[k], sd[k]))
    s["rastgele_initle_ayni"] = [k for k in sd if torch.equal(rastgele[k], sd[k])]
    h02 = C.h02_ckpt_yol()
    if h02.exists():
        sd2 = A.ckpt_oku(h02)
        ayni = [k for k in sd if k in sd2 and torch.equal(sd[k], sd2[k])]
        s["h02_ckpt_ile_bitbit_ayni_tensor"] = ayni
        assert set(ayni) <= {"fixed_positional_encoder.positions"}, ayni
        s["h02_parmakizi"] = A.tensor_parmakizi(sd2)[:16]
    s["ssl_parmakizi"] = A.tensor_parmakizi(sd)[:16]
    ln, lin = m.mlp_head[0], m.mlp_head[1]
    s["bas_ilkleme"] = {"ln_w_1": bool(torch.all(ln.weight == 1)), "ln_b_0": bool(torch.all(ln.bias == 0)),
                        "lin_w_abs_maks": round(float(lin.weight.abs().max()), 5), "kaiming_sinir": round(768 ** -0.5, 5)}
    assert s["bas_ilkleme"]["ln_w_1"] and s["bas_ilkleme"]["ln_b_0"] and s["bas_ilkleme"]["lin_w_abs_maks"] <= 768 ** -0.5 + 1e-6
    print("[h04 test_akis] 3-4 yukleme kaniti + bas ilklemesi tamam", flush=True)
    m.eval()
    with torch.no_grad():
        s["dataparallel_maks_fark"] = float((m(x) - torch.nn.DataParallel(m)(x)).abs().max())
    assert s["dataparallel_maks_fark"] == 0.0
    for k, v in s.items():
        print(f"[h04 test_akis] {k}: {v}")
    (BURASI / "test_akis_sonuc.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[h04 test_akis] GECTI")
    return 0


if __name__ == "__main__":
    sys.exit(main())

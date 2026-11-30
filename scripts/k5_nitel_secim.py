#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_nitel_secim.py — Madde 1a: nitel panel icin olcutle klip secimi (K5 test, son epoch).
(makale icin sonradan eklendi — deney-gelistirici, 2026-10-08; teklif §2 "1a")

ON-KAYITSIZ, KESIF (ONKAYIT_DISI_KESIF). Secim kurali teklifte (notes/eksik-kod-teklifi.md, sha256
2321e682...) KOSUMDAN ONCE yazildi ve asagida (KURAL_METNI) aynen kopyalandi. Kullanici karari (2026-10-08):
siralama = "hash" (TEMSILI sira; §A2'nin "avantajin en yuksek oldugu kareler" maddesinden bilincli sapma,
sekil basliginda beyan edilir). Paneldeki sayilarin HEPSI preds.csv'den gelir; spektrogramdan sayi turetilmez.

Skorlar AST'nin yaydigi SIGMOID degerleridir (softmax degil; traintest.py:291).

Calistirma (WS kokunden):  PYTHONIOENCODING=utf-8 python scripts/k5_nitel_secim.py
Cikti: sonuclar/k5-nitel-secim.csv, sonuclar/k5-nitel-secim.json  (rc: 0 tamam, 3 uzlasma/sayim dustu)
"""
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

import k5_ortak as O

BETIK = Path(__file__).resolve()
ONKAYIT = "ONKAYIT_DISI_KESIF"
TUZ = "nitel-v1"
SIRALAMA = "hash"
SATIR_BASINA = 3
ANA_PANEL_K = 4
# manifest B5 yerel sayimi (A, B, C) — betik bunlari yeniden uretmezse P kapisi duser
BEKLENEN = {4: (18, 28, 3), 8: (17, 25, 4), 16: (17, 20, 5)}
HUCRE_ACIKLAMA = {"A": "AST-P yanlis (3/3) ve H02 dogru (3/3)", "B": "ikisi de yanlis (3/3 ve 3/3)",
                  "C": "AST-P dogru (3/3) ve H02 yanlis (3/3) - ters yon", "D": "ikisi de dogru (panelde yok)"}
SATIR_BASLIK_EN = {"A": "AST-P wrong / H02 correct", "B": "Both wrong", "C": "AST-P correct / H02 wrong"}

KURAL_METNI = """\
1. Tutarlilik. Her k in {4, 8, 16} icin 2000 test klibi dort hucreye ayrilir, yalniz 3/3 seed tutarli klipler
   sayilir. Bir klip ancak kolun uc seed'inin ucunde de ayni dogru/yanlis durumundaysa bir hucreye girer.
   A - AST-P yanlis (3/3) ve H02 dogru (3/3); B - ikisi de yanlis (3/3 ve 3/3); C - AST-P dogru (3/3) ve H02
   yanlis (3/3): ters yon, saman adam onlemi; (D - ikisi de dogru; panelde yok, yalniz sayilir).
   Beklenen havuz buyuklukleri, manifest B5 yerel sayimina gore: k4 18/28/3, k8 17/25/4, k16 17/20/5. Betik bu
   sayilari yeniden uretmezse P kapisi duser ve betik durur.
2. Yanilan kolun normal davranis korumasi. Klibin sinifinda yanilan kolun sinif dogrulugu (sinif_ort, ayni k),
   o kolun 50 sinif dogrulugunun [Q1, Q3] araligında olmalidir. A satirinda kosul AST-P'ye, C satirinda H02'ye,
   B satirinda iki kola birden uygulanir. Geri dusus kademeleri: satirda aday sayisi 3'un altina duserse, kosul
   sirasiyla (ii) ">= Q1" (en kotu ceyrekte degil) ve (iii) kosulsuz duzeylerine gevsetilir. Kullanilan kademe
   CSV'ye ve basliga yazilir.
3. C satiri istisnasi. C havuzu <= 3 ise koruma uygulanmaz ve havuzun tamami gosterilir.
4. Siralama - deterministik, sonuca bakmadan. Adaylar sha256("nitel-v1|" + dosya) degerine gore artan siralanir.
   Sira boyunca acgozlu secim: panel genelinde her siniftan en cok 1 klip; ayni satirda mumkunse farkli ust
   kategoriler (once kategori-tekil gecis, yetmezse ikinci geciste kategori tekrarina izin); satir basina 3 klip.
5. Ana panel k=4'tur. k=8 ve k=16 icin ayni kural secim CSV'sine islenir (yalniz ek materyal)."""

UYGULAMA_NETLESTIRME = [
    "Satir isleme sirasi (teklifte belirtilmemisti, uygulamada sabitlendi, sonuca bakmadan): once koruma "
    "uygulanmayan sabit satir (C_tumu), sonra A, B ve (C_tumu degilse) C. Sinif-tekillik kumesi bu sirayla dolar.",
    "Kural 2'deki 'aday sayisi 3'un altina duserse' kosulu, sinif-tekillik kisiti da hesaba katilarak "
    "uygulandi: kademe, acgozlu secimin 3 klip verebildigi ilk kademedir (iqr -> q1 -> yok).",
    "Kural 3 (C_tumu) ile kural 4'un sinif-tekilligi catisirsa kural 3 onceliklidir (karsi-ornekler uzerinde "
    "secim yapilmaz); catisma sayisi JSON'da 'C_tumu_sinif_catismasi' alaninda raporlanir.",
    "Kategori = ESC-50 ust kategorisi (target // 10).",
    "Etiket icin tahmin: kolun 3 seed tahmininin modu (n/3) ve o seed'lerdeki olasilik_tahmin_son ortalamasi.",
]


def sira_hash(dosya):
    return hashlib.sha256(f"{TUZ}|{dosya}".encode("utf-8")).hexdigest()


def main():
    G = O.Girdiler()
    K = O.kosumlar(G)
    P = {key: O.oku_preds(G, run) for key, run in K.items()}
    rapor, M = O.uzlasma(G, K, P)
    ik = G.json(O.WS / "sonuclar/k5-ikincil.json")
    env_p = G.ekle(O.WS / "data/esc50_envanter.csv")
    import csv
    with open(env_p, encoding="utf-8", newline="") as f:
        ENV = {r["filename"]: r for r in csv.DictReader(f)}
    if len(ENV) != 2000:
        rapor["ihlaller"].append(f"envanter {len(ENV)} != 2000")

    sayim, iqr, secilen, kademe_bilgi, catisma, tum_satir = {}, {}, {}, {}, {}, []
    klip_ozet = {}
    for k in O.KLAR:
        # klip -> kol -> seed bilgisi
        kl = {}
        for kol in O.KOLLAR:
            for s in O.SEEDLER:
                for r in P[(kol, k, s)]:
                    d = kl.setdefault(r["dosya"], {"hedef": int(r["hedef"]), "hedef_ad": r["hedef_ad"],
                                                   "fold": int(r["bolum"].replace("fold", "")), "AST-P": {}, "H02": {}})
                    if d["hedef"] != int(r["hedef"]):
                        rapor["ihlaller"].append(f"k{k} {r['dosya']}: hedef kosumlar arasi farkli")
                    d[kol][s] = {"dogru": int(r["dogru_son"]), "tahmin_ad": r["tahmin_son_ad"],
                                 "skor_tahmin": float(r["olasilik_tahmin_son"]),
                                 "skor_hedef": float(r["olasilik_hedef_son"])}
        if len(kl) != 2000:
            rapor["ihlaller"].append(f"k{k}: klip sayisi {len(kl)} != 2000")
        hucre = {}
        for dosya, d in kl.items():
            a = sum(d["AST-P"][s]["dogru"] for s in O.SEEDLER)
            h = sum(d["H02"][s]["dogru"] for s in O.SEEDLER)
            d["astp_n"], d["h02_n"] = a, h
            c = {(0, 3): "A", (0, 0): "B", (3, 0): "C", (3, 3): "D"}.get((a, h))
            if c:
                hucre.setdefault(c, []).append(dosya)
        sb = {}
        for s in O.SEEDLER:
            cnt = Counter()
            for d in kl.values():
                ad, hd = d["AST-P"][s]["dogru"], d["H02"][s]["dogru"]
                cnt[{(0, 1): "A", (0, 0): "B", (1, 0): "C", (1, 1): "D"}[(ad, hd)]] += 1
            sb[str(s)] = {x: int(cnt[x]) for x in "ABCD"}
        sayim[str(k)] = {x: len(hucre.get(x, [])) for x in "ABCD"}
        sayim[str(k)]["tutarsiz"] = 2000 - sum(sayim[str(k)].values())
        sayim[str(k)]["seed_bazinda"] = sb
        rapor["kontrol_sayisi"] += 1
        if tuple(sayim[str(k)][x] for x in "ABC") != BEKLENEN[k]:
            rapor["ihlaller"].append(f"k{k}: hucre sayimi {[sayim[str(k)][x] for x in 'ABC']} != manifest {BEKLENEN[k]}")

        # sinif dogrulugu IQR (k5-ikincil sinif_ort, 3 seed ortalamasi)
        sacc = {kol: {int(t): float(v) for t, v in ik["ikincil"][str(k)][kol]["sinif_ort"].items()} for kol in O.KOLLAR}
        iqr[str(k)] = {}
        for kol in O.KOLLAR:
            v = np.array([sacc[kol][t] for t in range(50)])
            q1, q3 = np.quantile(v, [0.25, 0.75])
            iqr[str(k)][kol] = [float(q1), float(q3)]

        def uygun(dosya, satir, kademe):
            if kademe == "yok":
                return True
            t = kl[dosya]["hedef"]
            kollar = {"A": ["AST-P"], "C": ["H02"], "B": ["AST-P", "H02"]}[satir]
            for kol in kollar:
                q1, q3 = iqr[str(k)][kol]
                x = sacc[kol][t]
                if kademe == "iqr" and not (q1 <= x <= q3):
                    return False
                if kademe == "q1" and not (x >= q1):
                    return False
            return True

        def acgozlu(adaylar, kullanilan):
            sec, kat_kul = [], set()
            for gecis in (1, 2):
                for dosya in adaylar:
                    if len(sec) >= SATIR_BASINA:
                        break
                    t = kl[dosya]["hedef"]
                    if dosya in sec or t in kullanilan or t in {kl[x]["hedef"] for x in sec}:
                        continue
                    kat = t // 10
                    if gecis == 1 and kat in kat_kul:
                        continue
                    sec.append(dosya)
                    kat_kul.add(kat)
            return sec

        sirali = {c: sorted(hucre.get(c, []), key=sira_hash) for c in "ABC"}
        c_tumu = len(sirali["C"]) <= SATIR_BASINA
        sira = (["C"] if c_tumu else []) + ["A", "B"] + ([] if c_tumu else ["C"])
        kullanilan, sec_k, kad_k = set(), {}, {}
        for c in sira:
            if c == "C" and c_tumu:
                sec_k[c] = list(sirali["C"])
                kad_k[c] = "C_tumu"
                cnt = Counter(kl[x]["hedef"] for x in sec_k[c])
                catisma[str(k)] = int(sum(v - 1 for v in cnt.values()))
            else:
                for kad in ("iqr", "q1", "yok"):
                    ad = [x for x in sirali[c] if uygun(x, c, kad)]
                    s_ = acgozlu(ad, kullanilan)
                    if len(s_) >= SATIR_BASINA or kad == "yok":
                        break
                sec_k[c], kad_k[c] = s_, kad
            kullanilan |= {kl[x]["hedef"] for x in sec_k[c]}
        secilen[str(k)] = {c: sec_k[c] for c in "ABC"}
        kademe_bilgi[str(k)] = {c: kad_k[c] for c in "ABC"}
        catisma.setdefault(str(k), 0)
        # panel tekilligi kontrolu
        hepsi = [kl[x]["hedef"] for c in "ABC" for x in sec_k[c]]
        rapor["kontrol_sayisi"] += 1
        if len(hepsi) - len(set(hepsi)) != catisma[str(k)]:
            rapor["ihlaller"].append(f"k{k}: panelde sinif tekrari {len(hepsi) - len(set(hepsi))}")

        for c in "ABC":
            for i, dosya in enumerate(sirali[c]):
                d = kl[dosya]
                e = ENV[dosya]
                if int(e["target"]) != d["hedef"]:
                    rapor["ihlaller"].append(f"{dosya}: envanter target farkli")
                sec_mi = dosya in sec_k[c]
                mod = {}
                for kol in O.KOLLAR:
                    adlar = [d[kol][s]["tahmin_ad"] for s in O.SEEDLER]
                    m_ad, m_n = Counter(adlar).most_common(1)[0]
                    m_sk = float(np.mean([d[kol][s]["skor_tahmin"] for s in O.SEEDLER if d[kol][s]["tahmin_ad"] == m_ad]))
                    mod[kol] = (m_ad, m_n, m_sk)
                satir = [k, c, int(sec_mi), sira_hash(dosya), dosya, d["fold"], d["hedef"], d["hedef_ad"],
                         O.KATEGORI[d["hedef"] // 10], d["astp_n"], d["h02_n"],
                         *[d["AST-P"][s]["tahmin_ad"] for s in O.SEEDLER], *[d["H02"][s]["tahmin_ad"] for s in O.SEEDLER],
                         O.yuv(np.mean([d["AST-P"][s]["skor_tahmin"] for s in O.SEEDLER])),
                         O.yuv(np.mean([d["H02"][s]["skor_tahmin"] for s in O.SEEDLER])),
                         O.yuv(np.mean([d["AST-P"][s]["skor_hedef"] for s in O.SEEDLER])),
                         O.yuv(np.mean([d["H02"][s]["skor_hedef"] for s in O.SEEDLER])),
                         kad_k[c], O.yuv(sacc["AST-P"][d["hedef"]]), O.yuv(sacc["H02"][d["hedef"]]),
                         e["sessiz_cerceve_orani"], e["kirpik_sure_s"],
                         int(uygun(dosya, c, "iqr")), int(uygun(dosya, c, "q1")),
                         mod["AST-P"][0], mod["AST-P"][1], O.yuv(mod["AST-P"][2]),
                         mod["H02"][0], mod["H02"][1], O.yuv(mod["H02"][2]),
                         ("ABC".index(c) + 1) if sec_mi else None,
                         (sec_k[c].index(dosya) + 1) if sec_mi else None,
                         e["file_sha256"], ONKAYIT, f"{BETIK.name}@{O.sha(BETIK)[:8]}"]
                tum_satir.append(satir)
        klip_ozet[str(k)] = {"hucre_dosyalari": {c: sirali[c] for c in "ABC"}}
    rapor["gecti"] = not rapor["ihlaller"]
    O.kapi_veya_dur(rapor)

    bas = ["k", "hucre", "secildi", "sira_hash", "dosya", "fold", "hedef", "hedef_ad", "kategori",
           "astp_dogru_seed", "h02_dogru_seed", "astp_tahmin_ad_s0", "astp_tahmin_ad_s1", "astp_tahmin_ad_s2",
           "h02_tahmin_ad_s0", "h02_tahmin_ad_s1", "h02_tahmin_ad_s2", "astp_skor_tahmin_ort", "h02_skor_tahmin_ort",
           "astp_skor_hedef_ort", "h02_skor_hedef_ort", "koruma_kademesi", "astp_sinif_acc", "h02_sinif_acc",
           "sessiz_cerceve_orani", "kirpik_sure_s",
           "koruma_uygun_iqr", "koruma_uygun_q1", "astp_tahmin_mod_ad", "astp_tahmin_mod_n", "astp_skor_mod_ort",
           "h02_tahmin_mod_ad", "h02_tahmin_mod_n", "h02_skor_mod_ort", "panel_satir", "panel_sutun",
           "file_sha256", "onkayit_durumu", "kaynak"]
    tum_satir.sort(key=lambda r: (r[0], r[1], r[3]))
    h_csv = O.yaz_csv("sonuclar/k5-nitel-secim.csv", bas, tum_satir)

    kad4 = kademe_bilgi[str(ANA_PANEL_K)]
    satir_tr = {"A": "üst", "B": "orta", "C": "alt"}
    kad_metin = {"iqr": "kendi çeyrekler arası aralığındayken", "q1": "en kötü çeyreğinde değilken",
                 "yok": "koşulsuz"}
    if kad4["A"] == kad4["B"]:
        koruma_tr = f"yanılan kolun sınıf doğruluğu {kad_metin[kad4['A']]}"
    else:
        ana, yan = ("A", "B") if kad4["A"] == "iqr" else ("B", "A")
        gerekce = ("bu koşulu sağlayan aday yetmediğinden koşulsuz olarak" if kad4[yan] == "yok"
                   else kad_metin[kad4[yan]])
        koruma_tr = (f"yanılan kolun sınıf doğruluğu {satir_tr[ana]} satırda {kad_metin[kad4[ana]]}, "
                     f"{satir_tr[yan]} satırda ise {gerekce}")
    c_tr = ("ters yön satırında hücrenin tamamı gösterildi" if kad4["C"] == "C_tumu"
            else f"ters yön satırına da aynı kural uygulandı ({kad_metin[kad4['C']]})")
    olcut = (f"Klipler, k={ANA_PANEL_K}'te üç seed'in üçünde de tutarlı hücrelerden, {koruma_tr}, "
             "en büyük skor farkına göre değil temsilî örneklem için sabit tuzlu sha256 sırasıyla ve "
             f"sınıf başına en çok bir klip olacak biçimde seçildi; {c_tr}.")
    out = O.damga(BETIK, G, ONKAYIT, kural_metni=KURAL_METNI, kural_kaynagi="notes/eksik-kod-teklifi.md §2 (sha256 2321e682...)",
                  uygulama_netlestirme=UYGULAMA_NETLESTIRME, siralama=SIRALAMA, tuz=TUZ,
                  siralama_karari="kullanici 2026-10-08: TEMSILI (hash) sira; §A2 'en yuksek avantaj' maddesinden bilincli sapma",
                  skor_notu="olasilik_* = AST'nin yaydigi sigmoid (softmax degil); son epoch (25.)",
                  hucre_aciklama=HUCRE_ACIKLAMA, satir_baslik_en=SATIR_BASLIK_EN,
                  beklenen_sayim_manifest_B5={str(k): dict(zip("ABC", v)) for k, v in BEKLENEN.items()},
                  sayim=sayim, iqr=iqr, secilen=secilen, koruma_kademesi=kademe_bilgi,
                  C_tumu_sinif_catismasi=catisma, ana_panel_k=ANA_PANEL_K,
                  baslik_olcut_cumlesi_tr=olcut,
                  csv="sonuclar/k5-nitel-secim.csv", csv_sha256=h_csv,
                  csv_kapsam="A/B/C havuzlarinin TUM adaylari (secildi 0/1); D hucresi yalniz sayilir",
                  uzlasma=rapor, havuzlar=klip_ozet)
    O.yaz_json("sonuclar/k5-nitel-secim.json", out)
    for k in O.KLAR:
        s = sayim[str(k)]
        print(f"k{k}: A {s['A']} B {s['B']} C {s['C']} D {s['D']} tutarsiz {s['tutarsiz']} | kademe {kademe_bilgi[str(k)]} "
              f"| IQR AST-P {np.round(iqr[str(k)]['AST-P'], 4).tolist()} H02 {np.round(iqr[str(k)]['H02'], 4).tolist()}")
        for c in "ABC":
            print(f"   {c}: {secilen[str(k)][c]}")
    print("olcut:", olcut)
    print("yazildi: sonuclar/k5-nitel-secim.csv, sonuclar/k5-nitel-secim.json")


if __name__ == "__main__":
    main()

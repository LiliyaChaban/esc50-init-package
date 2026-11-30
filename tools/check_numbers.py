"""Recompute the paper's main test results from the recorded per-seed accuracies.

Reads sonuclar/k5-analiz.json (per-seed test accuracy of each arm, official
5-fold CV, last epoch) and recomputes, for k = 4, 8, 16 labelled clips per class:
arm mean and SD, paired difference D (EAT-AS2M minus AST-P), its 95% CI,
paired t-test p and Holm-corrected p; then compares them with
expected_numbers.json. No GPU and no audio data are needed.

Usage:  python tools/check_numbers.py
Requires numpy and scipy (see env/requirements.lock).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def holm(pvals: dict[str, float]) -> dict[str, float]:
    order = sorted(pvals, key=pvals.get)
    m, out, running = len(order), {}, 0.0
    for i, key in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[key]))
        out[key] = running
    return out


def main() -> int:
    res = json.loads((ROOT / "sonuclar/k5-analiz.json").read_text(encoding="utf-8"))["k"]
    exp = json.loads((ROOT / "expected_numbers.json").read_text(encoding="utf-8"))["test_k5"]
    got, pvals = {}, {}
    for k in ("4", "8", "16"):
        seeds = sorted(res[k]["AST-P"]["seedler"])
        a = np.array([res[k]["AST-P"]["seedler"][s] for s in seeds]) * 100
        e = np.array([res[k]["H02"]["seedler"][s] for s in seeds]) * 100
        d = e - a
        n = len(d)
        t = stats.t.ppf(0.975, n - 1)
        half = t * d.std(ddof=1) / np.sqrt(n)
        p = stats.ttest_rel(e, a).pvalue
        pvals[k] = p
        got[k] = {"ast_p_mean": a.mean(), "ast_p_sd": a.std(ddof=1),
                  "eat_as2m_mean": e.mean(), "eat_as2m_sd": e.std(ddof=1),
                  "D_pp": d.mean(), "ci95_pp": [d.mean() - half, d.mean() + half], "p": p,
                  "fold_pairs_positive": res[k]["ikincil_fold"]["pozitif"]}
    for k, ph in holm(pvals).items():
        got[k]["p_holm"] = ph

    bad = 0
    print(f"{'k':>3}  {'quantity':<21}{'recomputed':>16}{'paper':>16}")
    for k in ("4", "8", "16"):
        for q, ref in exp[k].items():
            val = got[k][q]
            vals, refs = (val, ref) if isinstance(ref, list) else ([val], [ref])
            tol = 0.0006 if q.startswith("p") else 0.006
            ok = all(abs(v - r) <= tol for v, r in zip(vals, refs))
            bad += not ok
            if q.startswith("p"):
                fmt = lambda x: f"{x:.4f}"
            elif q == "fold_pairs_positive":
                fmt = lambda x: f"{int(x)}/15"
            else:
                fmt = lambda x: f"{x:.2f}"
            show = lambda xs: "[" + ", ".join(fmt(x) for x in xs) + "]" if isinstance(ref, list) else fmt(xs[0])
            print(f"{k:>3}  {q:<21}{show(vals):>16}{show(refs):>16}  {'ok' if ok else 'MISMATCH'}")
    print("\nAll numbers match the paper." if bad == 0 else f"\n{bad} mismatch(es).")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

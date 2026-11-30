# Pre-trained initialization matters most when labels are scarce: AST-P vs EAT-AS2M on ESC-50

Code, pre-registration records and results for the paper

> L. Chaban, U. Asil. *Veri-Verimli Çevresel Ses Sınıflandırma: ESC-50'de Sabit Tarif Altında Ön-Eğitimli Başlatma Paketlerinin Kontrollü Kıyası*
> (Data-efficient environmental sound classification: a controlled comparison of pre-trained initialization packages under a fixed recipe on ESC-50). Manuscript, 2026.

<p align="center"><img src="docs/figures/hero.png" width="760" alt="Test accuracy of AST-P and EAT-AS2M initializations at k = 4, 8, 16 labelled clips per class"></p>

**Figure 1.** (a) Test clips that AST-P misclassifies and EAT-AS2M classifies correctly in all three seeds (k = 4).
(b) ESC-50 test accuracy, official 5-fold CV, same fine-tuning recipe for both arms. Filled markers: mean of 3 seeds with 95% CI; open markers: single seeds; arrows: paired difference D.

## Summary

The official AST fine-tuning recipe for ESC-50 is kept fixed and only the initialization package (weights plus front end) is swapped: AST-P (ImageNet + AudioSet supervised) versus EAT-AS2M (AudioSet self-supervised, then AudioSet supervised). With k = 4, 8 and 16 labelled clips per class, EAT-AS2M raises test accuracy by 8.2, 4.4 and 2.8 percentage points. The decision rule and the analysis script were pre-registered, no epoch was selected on test folds, and the low-label test runs were opened once.

## Main result

ESC-50 test accuracy (%), official 5 folds, last epoch, mean ± SD over 3 paired seeds. D = EAT-AS2M − AST-P in percentage points.

| k (clips / class) | AST-P         | EAT-AS2M          | D (pp)    | 95% CI of D    | p (Holm) | positive fold pairs |
|:-----------------:|:-------------:|:-----------------:|:---------:|:--------------:|:--------:|:-------------------:|
| 4                 | 78.45 ± 0.56  | **86.68 ± 0.21**  | **+8.23** | [7.09, 9.38]   | 0.0031   | 15 / 15             |
| 8                 | 89.53 ± 0.84  | **93.93 ± 0.21**  | **+4.40** | [2.47, 6.33]   | 0.0175   | 15 / 15             |
| 16                | 93.27 ± 0.45  | **96.05 ± 0.10**  | **+2.78** | [1.66, 3.91]   | 0.0175   | 15 / 15             |

EAT-AS2M also needs 35–47% less training time over five folds and lowers peak GPU memory from 13.21 GiB to 4.75 GiB.
The AST-P full-data result was reproduced with the official code: 95.20% (reported: 95.6%).

## Where the two initializations differ

<p align="center"><img src="docs/figures/examples.png" width="860" alt="Log-mel spectrograms of test clips with predictions of both arms"></p>

Log-mel spectrograms of test clips at k = 4. Each tile gives the true class and each arm's seed-mode prediction (agreement, mean sigmoid score); blue bold = correct, red italic = wrong.
Rows were selected by a fixed rule (paper, Section 5.5); the bottom row shows all three clips that EAT-AS2M consistently misclassifies while AST-P is correct.

## Quick check (no GPU, no audio)

```bash
pip install numpy scipy
python tools/verify_preregistration.py   # hypothesis cards and queues unchanged since pre-registration
python tools/check_numbers.py            # recomputes the table above from sonuclar/k5-analiz.json
```

`check_numbers.py` compares every value with `expected_numbers.json`.
`verify_preregistration.py` checks the SHA-256 records in `hipotezler/`; cards whose results section was appended later are checked against the stored pre-registered prefix.

## Full reproduction

All measured runs used Kaggle with 2 × Tesla T4 (Python 3.13, torch 2.11 + CUDA 12.8; `env/kaggle/`).

1. **Environment.** `env/kaggle/requirements-kaggle.lock` (measurement) or `env/requirements.lock` (local CPU flow tests). The baseline code is the official [AST repository](https://github.com/YuanGongND/ast) at commit `31088be`, used unmodified; runtime interventions are documented in `rakip/YAMALAR.md`, setup in `rakip/KURULUM.md`.
2. **Data.** `python scripts/veri_hazirla.py --hedef data` downloads ESC-50 (commit `33c8ce9`), verifies hashes and writes all splits. Subsets are chosen without a random number generator (SHA-256 ordering), so they are identical on every machine; `data/splits/splits_index.json` holds their fingerprints.
3. **Weights.** `python scripts/ast_ckpt_hazirla.py` (AST-P), `python varyantlar/h02_eat_init/ckpt_hazirla.py` (EAT-AS2M), `python varyantlar/h04_eat_ssl_init/ckpt_hazirla.py` (EAT SSL-only control). Revisions and hashes are pinned in `env/*_ckpt_kaynak.json`.
4. **Final test runs** (one run per arm, k and seed; k ∈ {4, 8, 16}, seed ∈ {0, 1, 2}):

   ```bash
   python scripts/rakip_kos.py --protokol cv5 --lowres-k 4 --seed 0 --folds 1-5 --test-kilidi --cikti runs/AST-P-k4-s0/metrics.json
   python scripts/rakip_kos.py --protokol cv5 --lowres-k 4 --seed 0 --folds 1-5 --test-kilidi --varyant h02_eat --cikti runs/H02-k4-s0/metrics.json
   ```

   The exact pre-registered command lines are in `kuyruk/k5-A.jsonl` and `kuyruk/k5-B.jsonl`; the Kaggle notebooks are in `colab/`.
5. **Analysis.** `python scripts/k5_analiz.py` (pre-registered) writes `sonuclar/k5-analiz.json`; secondary analyses: `k5_ikincil.py`, `k5_fold_duyarlilik.py`, `k5_epoch_egri.py`, `k5_hata_analizi.py`.

Run outputs (per-epoch logs, predictions) are not stored in this repository because of their size.

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | data preparation, baseline runner, Kaggle steps, analyses |
| `varyantlar/` | the tested variants H01–H06 (H02 = EAT-AS2M initialization) |
| `hipotezler/` | pre-registered hypothesis cards and SHA-256 records |
| `kuyruk/` | pre-registered run queues of the final test (K5) and of H06 |
| `sonuclar/` | aggregated results: final test, development rounds, replication |
| `rakip/` | how the official AST code was installed and run |
| `colab/` | Kaggle notebooks and run instructions |
| `env/` | package locks, pinned checkpoint sources |
| `data/` | data manifest, split index and fold splits; the low-label subsets are regenerated by `veri_hazirla.py` (audio not included) |
| `tools/` | verification scripts for this repository |
| `docs/figures/` | figures shown in this README |

File names are in Turkish. The terms that recur:

| Turkish | Meaning | Turkish | Meaning |
|---|---|---|---|
| `hipotez`, `kart` | hypothesis, hypothesis card | `rakip` | baseline (competitor) |
| `ONKAYIT` | pre-registration | `varyant` | variant |
| `kuyruk` | run queue | `sonuc` | result |
| `beklenti` | expectation written before a run | `tahlil` | analysis |
| `tur` | development round | `hata analizi` | error analysis |
| `veri_hazirla` | data preparation | `kos` | run |
| `K3` / `K4` / `K5` | replication / development / final test phase | `donuk` | frozen (16 kHz audio) |

## License and data

Code in `scripts/`, `varyantlar/` and `tools/` is released under the MIT License (`LICENSE`), except `varyantlar/h02_eat_init/eat_kod/`, which is copied from [EAT](https://github.com/cwx-worst-one/EAT) and keeps its own license. Results and documentation are released under CC BY 4.0.
ESC-50 is not redistributed; it is available from its authors under CC BY-NC 3.0. Pre-trained weights are downloaded from their original sources.

## Citation

```bibtex
@article{chaban2026esc50init,
  title  = {Veri-Verimli {\c{C}}evresel Ses S{\i}n{\i}fland{\i}rma: {ESC-50}'de Sabit Tarif Alt{\i}nda {\"O}n-E{\u{g}}itimli Ba{\c{s}}latma Paketlerinin Kontroll{\"u} K{\i}yas{\i}},
  author = {Chaban, Liliia and Asil, Ufuk},
  year   = {2026},
  note   = {Manuscript}
}
```

Contact: Liliia Chaban (250801901@ostimteknik.edu.tr), Department of Software Engineering, Ostim Technical University.

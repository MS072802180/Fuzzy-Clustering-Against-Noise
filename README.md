[README.md](https://github.com/user-attachments/files/35436641/README.md)
# ST-RNC: Self-Tuning Robust Noise Clustering, with a Noise-Robustness Benchmark

This repository contains **ST-RNC**, a fuzzy clustering method for noisy data, and a benchmark that compares it with seven fuzzy, probabilistic and neural clustering methods under one noise protocol.

**ST-RNC** (`fznb/methods/strnc.py`) modifies Davé's noise clustering (NC) in two ways:

1. **χ²-scaled noise distance.** δ² = median nearest-centre squared distance × χ²₀.₉₉(d) / χ²₀.₅(d), re-estimated at every iteration. It replaces NC's δ² = λ·mean d², which needs a user-chosen λ and grows with the outliers it should reject.
2. **Fuzzifier selection without labels.** m is chosen from {1.2, 1.5, 2} by a Xie–Beni index computed only on the samples the noise cluster does not claim.

**Reference results** (7 real datasets, 4 noise types, 3 levels, 5 seeds, 3,640 fits, 0 failures; `results/full/REPORT.md`):

* Mean ARI over the 84 noisy conditions: ST-RNC 0.48, t-mixture 0.39, AE+FCM 0.36, NC 0.31, FCM 0.31.
* Average rank: ST-RNC 2.30, t-mixture 3.54 (Friedman χ² = 184.9; Nemenyi CD = 1.15). The 84 conditions are 12 per dataset on seven datasets, so they are not independent; with the dataset as the unit (N = 7: Friedman χ² = 24.3, p = 0.001; ST-RNC rank 2.14, t-mixture 2.86) the Nemenyi CD is 3.97 and only the gap to PFCM is significant.
* Most of the gain comes from fuzzifier selection on the three ten-class digit datasets. On Pendigits, Texture and Waveform the t-mixture is better.
* In the PFCM grid at 10% noise, the best setting chosen with labels reaches 0.48 mean ARI, the same as ST-RNC.

No API keys or accounts are needed. The seven evaluation datasets are bundled in `data/pmlb/` and verified by SHA-256 on every load.

---

## 1. Install

Requires **Python 3.10 or newer** (tested on 3.13). Check with `python3 --version` (macOS/Linux) or `py -3 --version` (Windows).

### macOS (Intel or Apple Silicon)

```bash
# If Python is missing or older than 3.10:  brew install python
git clone https://github.com/MS072802180/Fuzzy-Clustering-Against-Noise.git
cd Fuzzy-Clustering-Against-Noise
bash scripts/setup.sh              # creates .venv, installs packages, runs the tests
source .venv/bin/activate
```

### Linux (Debian/Ubuntu shown)

```bash
sudo apt install python3 python3-venv python3-pip git     # Fedora: sudo dnf install python3 git
git clone https://github.com/MS072802180/Fuzzy-Clustering-Against-Noise.git
cd Fuzzy-Clustering-Against-Noise
bash scripts/setup.sh              # installs the CPU-only PyTorch build first
source .venv/bin/activate
```

### Windows (PowerShell or Command Prompt)

```bat
git clone https://github.com/MS072802180/Fuzzy-Clustering-Against-Noise.git
cd Fuzzy-Clustering-Against-Noise
scripts\setup.bat
.venv\Scripts\activate
```
In PowerShell, if activation is blocked, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.

### By hand (any system)

```bash
python3 -m venv .venv                       # Windows: py -3 -m venv .venv
source .venv/bin/activate                   # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # Linux only; on macOS/Windows plain "pip install torch" is fine
python -m pip install -r requirements.txt
python -m pytest -q tests                   # about 40 s
```

PyTorch is only needed for AE+FCM. If it is missing, the run skips AE+FCM with a warning and the AE-specific figure is not drawn.

**Google Colab:** `!git clone https://github.com/MS072802180/Fuzzy-Clustering-Against-Noise.git && cd Fuzzy-Clustering-Against-Noise && pip install -r requirements.txt && python main.py`

**VS Code:** open the folder, choose the `.venv` interpreter (macOS: Cmd+Shift+P; Windows/Linux: Ctrl+Shift+P → *Python: Select Interpreter*), then use *Run and Debug* for the quick run, the full study, report rebuilds, tests, or a one-worker debug run.

### Troubleshooting

| Symptom | Fix |
|---|---|
| `python: command not found` (macOS/Linux) | Use `python3`, or activate the `.venv` first (it provides `python`). |
| `ensurepip is not available` (Debian/Ubuntu) | `sudo apt install python3-venv` |
| `pandas ... is too old` | `python -m pip install -U "pandas>=2.1"` |
| `bash: scripts/setup.sh: Permission denied` | Run it as `bash scripts/setup.sh`. |
| Very large PyTorch download on Linux | Use the CPU index shown above. |
| macOS: `zsh: command not found: pip` | Use `python -m pip ...` inside the activated `.venv`. |
| Windows: `py` not found | Install Python from python.org and tick "Add python.exe to PATH". |
| Apple Silicon: slow joblib workers | Pass `--jobs 4` (or your number of performance cores). |

## 2. Run

`main.py` runs every step in order: benchmark, ablations, statistics (`REPORT.md`), figures and tables. The commands are the same on every system once the environment is active (use `python` on Windows, `python`/`python3` elsewhere):

```bash
python main.py                                          # quick smoke test (2 datasets, 2 seeds, ~3 min)
python main.py --config configs/full.yaml               # the full study
python main.py --config configs/full.yaml --steps analyze report   # rebuild statistics, figures, tables only
python main.py --config configs/full.yaml --steps report           # rebuild figures and tables only
python main.py --config configs/full.yaml --fresh                  # discard earlier results and start over
bash scripts/run_all.sh configs/full.yaml               # tests + full study (macOS/Linux); Windows: scripts\run_all.bat
```

* `--jobs N` sets the number of parallel workers (default: all cores).
* The benchmark resumes: if interrupted, run the same command again and it skips fits already saved.
* **Configs:**
  * `configs/full.yaml` (reference results): 7 datasets × (clean + 4 noise types × 3 levels) × 5 seeds × 8 methods = **3,640 fits**, plus ablations. About 6 h on 2 CPU cores (about 4 h for the main grid); more cores scale it down almost linearly. The t-mixture on the 216-dimensional Multiple Features data is the slowest part.
  * `configs/small.yaml`: the **development suite** (Iris, Wine, WDBC, Digits, two small synthetic sets) used to fix ST-RNC's settings. **Note:** Digits is the test partition of the UCI Optdigits data, so it overlaps with `optdigits` in the evaluation suite (1,797 of 5,620 samples). The other development sets share nothing with the evaluation suite.
  * `configs/extended.yaml`: adds Letter (20,000 samples, 26 classes) and a 10,000-image MNIST subset (15 MB download, once).
  * `configs/quick.yaml`: smoke test.

The steps also run alone: `python -m fznb.run`, `python -m fznb.ablation`, `python -m fznb.analyze`, `python -m fznb.report`, each with `--config`.

**Extra checks** (separate scripts in `scripts/`, run from the project root; add `--quick` for a short smoke run):

```bash
python scripts/dataset_level_check.py   # dataset-level Friedman/Nemenyi/Wilcoxon (N = 7), per-dataset wins, results without Waveform or Optdigits (needs the full run)
python scripts/dev_suite_check.py       # development suite, 10 seeds: Xie-Beni rule vs. collapse-guard rule vs. NC, with and without Digits -> results/dev_suite_check.csv
python scripts/noise_flag_check.py      # seed 0: share of clean samples flagged by NC and ST-RNC, and the flag's pooled recall and precision -> results/full/noise_flag_check.csv
```

Paths in configs are relative to the project root, so commands work from any directory and on any OS.

## 3. Outputs (in `results/<config name>/`)

Start with `REPORT.md` (key numbers) and `all_figures_and_tables.pdf` (every figure and table with its caption).

**Figures** (`figures/`, each as vector `.pdf` and 300-dpi `.png`; widths 3.5 in or 7.16 in for two-column layouts): `fig_noise_protocol`, `fig_partitions_example`, `fig_ari_vs_noise`, `fig_ari_by_dataset`, `fig_robustness_drop`, `fig_ari_clean_bars`, `fig_clean_vs_noisy`, `fig_ranks`, `fig_mechanism_pairs`, `fig_outlier_auc`, `fig_runtime`, `fig_runtime_scaling`, `fig_ablation_surface`, `fig_ablation_m`, `fig_parameter_selection`, `fig_ablation_c`. Diagnostics (single runs, seed 0): `fig_membership_typicality`, `fig_outlier_scores`, `fig_pca_partitions_<dataset>`, `fig_convergence`, `fig_ae_latent` (needs PyTorch).

**Tables** (`tables/`, each as `.tex` (booktabs) and `.csv`): `tab_datasets`, `tab_methods`, `tab_ari_clean`, `tab_ari_r20`, `tab_robustness_drop`, `tab_mechanism_pairs`, `tab_pairwise_all`, `tab_outliers_runtime`, `tab_fpc_iterations`, `tab_parameter_selection`, `tab_fcm_m`, `tab_c_selection`.

**Raw and intermediate files:** `raw_results.csv` (one row per fit), `summary.csv`, `stats_friedman.txt`, `ranks.csv`, `stats_pairwise.csv`, `runtime_median_s.csv`, `ablation_*.csv`, `strnc_m_choices.csv`, `config_used.json`.

To change only the styling, edit `fznb/report.py` and run `python -m fznb.report --config configs/full.yaml`; no experiment is re-run.

**Reproducibility.** `results/full/` holds the reference output. A fresh run reproduces it: the NumPy methods match exactly, also across operating systems (42 fits recomputed on Linux matched the macOS results to 1e-16 in ARI, with identical iteration counts). AE+FCM may differ slightly between PyTorch versions.

## 4. Data

Every dataset is z-scored and constant columns are dropped, so the dimension *d* used in the experiments can be smaller than the raw feature count (Segmentation 19 → 18, Optdigits 64 → 62).

**Evaluation suite (`configs/full.yaml`).** Seven datasets from PMLB (Olson et al., *BioData Mining* 2017, doi:10.1186/s13040-017-0154-4), bundled in `data/pmlb/` and checked against the SHA-256 published in PMLB. If a file is missing it is downloaded from `media.githubusercontent.com/media/EpistasisLab/pmlb/...` and verified the same way; a mismatch raises an error.

| Name in config | n × d (after preprocessing), classes | Source |
|---|---|---|
| `waveform` | 5,000 × 21, 3 | UCI Waveform Database Generator (Version 1), doi:10.24432/C5CS3C. **A synthetic generator**, not a real measurement. |
| `segmentation` | 2,310 × 18, 7 | UCI Image Segmentation, doi:10.24432/C5GP4N |
| `satimage` | 6,435 × 36, 6 | UCI Statlog (Landsat Satellite), doi:10.24432/C55887 |
| `optdigits` | 5,620 × 62, 10 | UCI Optical Recognition of Handwritten Digits (train + test), doi:10.24432/C50P49 |
| `pendigits` | 10,992 × 16, 10 | UCI Pen-Based Recognition of Handwritten Digits, doi:10.24432/C5MG6K |
| `texture` | 5,500 × 40, 11 | Texture, ELENA project, via KEEL (https://sci2s.ugr.es/keel/dataset.php?cod=72) |
| `mfeat_factors` | 2,000 × 216, 10 | UCI Multiple Features, profile-correlation view, doi:10.24432/C5HC70; the view with the highest clean k-means ARI. |

Selection criteria, fixed in advance: continuous features, at least 2,000 samples and 3 classes, no class above 50% or below 1%. Excluded: Shuttle and Page Blocks (one class holds 79% and 90%), Wine Quality (smallest class 0.1%), MAGIC (two overlapping classes).

**Extended (`configs/extended.yaml`):** `letter` (20,000 × 16, 26 classes, bundled) and `mnist10k` (10,000 images → 50 PCA components, downloaded once). Every m = 2 fuzzy method collapses to 2–5 clusters on these, so they mainly test the fuzzifier.

**Development suite (`configs/small.yaml`):** scikit-learn's Iris, Wine, WDBC and Digits, plus `S1_2d_unequal` and `S2_10d_blobs`. See the overlap note in section 2.

**Your own data:** `csv:path/to/file.csv` (numeric features plus a label column, last by default; example: `data/example_iris.csv`).

## 5. Noise protocol

Level *r* ∈ {0, 0.05, 0.10, 0.20}; four noise types, added **after** standardization.

* **uniform** (Banfield & Raftery 1993): *r*/(1−*r*)·*n* points drawn uniformly from the clean data's bounding box enlarged by 50% on each side.
* **heavy**: multivariate Student-t (df = 1) around a randomly chosen class, kept only outside its 99.9% Mahalanobis ellipsoid, radius capped at 10×.
* **rowwise**: a fraction *r* of the samples gets Student-t (df = 3) noise scaled by 3 on every feature. No samples are added.
* **cellwise** (Zaccaria et al. 2026): a fraction *r* of the samples has ⌈10% of d⌉ cells replaced by ±U(5, 10).

**Scoring:** clustering metrics use the **original samples only**. Outlier metrics use the injected points (uniform, heavy) or corrupted samples (rowwise, cellwise) as positives. Level 0 is run once (`noise = none`).

## 6. Methods

| Name | Paradigm | Implementation | Defaults |
|---|---|---|---|
| `FCM` | Fuzzy | `methods/fcm.py` | m = 2, 5 k-means++ restarts |
| `PFCM` | Fuzzy | `methods/pfcm.py` (Pal et al. 2005; γᵢ from FCM, then fixed) | m = η = 2, a = b = 1 |
| `NC` | Fuzzy, noise cluster | `methods/noise_clustering.py` (Davé 1991) | m = 2, λ = 0.5 |
| `GMM` | Probabilistic | scikit-learn | full covariance, 5 inits |
| `GMM+noise` | Probabilistic | `methods/gmm.py` (Banfield & Raftery 1993) | uniform component, initial share 0.05 |
| `t-mixture` | Probabilistic | `methods/gmm.py` (Peel & McLachlan 2000) | ν estimated per component, 3 inits |
| `AE+FCM` | Neural/hybrid | `methods/ae_fcm.py` (PyTorch) | d→128→64→z, 2,000 updates, Adam 1e-3 |
| **`ST-RNC`** | Fuzzy, proposed | `methods/strnc.py` | q = 0.99, m ∈ {1.2, 1.5, 2}, inlier Xie–Beni |
| `RNC`, `ST-NC` | Ablations | `methods/strnc.py` | χ² distance only / fuzzifier selection only |

**Caveat on the noise flag.** For NC and ST-RNC the native outlier flag is "noise membership > every cluster membership". It does not behave like a calibrated 99% contour on real data: on the clean evaluation datasets ST-RNC flags about 23% of the samples (NC about 35%), and on the noisy conditions its flag has recall 0.98 but precision 0.41 (NC: 0.87 and 0.54; seed-0 check). The flag does not affect the cluster labels or the ARI; ROC-AUC, which uses the continuous score, is unaffected.

## 7. Statistics

For each noisy condition (dataset × noise type × level > 0), ARI is averaged over seeds and methods are ranked. The analysis runs a Friedman test with the Nemenyi critical difference (α = 0.05; Demšar 2006) and Holm-corrected pairwise Wilcoxon signed-rank tests. Because the conditions are nested in seven datasets, treat these p-values as descriptive; `scripts/dataset_level_check.py` repeats the tests with the dataset as the unit.

## 8. Ablations

* **PFCM / FCM parameters:** PFCM on m ∈ {1.1, 1.3, 1.5, 2, 3} × η ∈ {1.5, 2, 3, 4} × (a, b) ∈ {(1,1), (1,3), (3,1)}, FCM on the same m, at *r* = 0.10. Three label-free rules (Xie–Beni, silhouette, trimmed silhouette) are compared with the oracle (needs labels) and the default (`ablation_summary.csv`).
* **Number of clusters:** c = true c − 2 … + 2, on clean data and with 10% uniform noise. No index recovered the true c in more than 29% of runs.
* **ST-RNC components:** NC, RNC, ST-NC, ST-RNC on identical data.

## 9. Extending

* **New method:** a class with `fit(X, c) -> FitResult` (`methods/base.py`), added to `REGISTRY` in `methods/__init__.py` and listed in a config.
* **New dataset:** a loader in `REGISTRY` in `fznb/data.py`, or `csv:your_file.csv`.
* **New noise type:** a function in `fznb/noise.py` returning `(X_noisy, is_injected, is_contaminated)`, registered in `inject()`.

## 10. Reproducibility notes

* The noise seed depends only on (seed, level, dataset, noise type), so every method sees identical data.
* NumPy methods are deterministic given the seed. PyTorch on CPU is deterministic with one thread; each worker uses one thread.
* `config_used.json` is saved next to the results.

## 11. Known limitations

* Clean-data quality differs by method, so the analysis also reports the robustness drop (clean ARI − noisy ARI).
* FCM-type methods with m = 2 merge clusters in high dimension or with many classes (Winkler et al. 2011). ST-RNC's fuzzifier selection addresses this at three times the cost of NC.
* ST-RNC assumes roughly compact clusters; on Texture and Waveform the mixture models are better already on clean data.
* The Xie–Beni index depends on m, so values at different m are not strictly comparable.
* The development suite overlaps the evaluation suite through Digits/Optdigits; without Digits, NC is slightly better than ST-RNC on the development data (0.75 vs 0.74 mean noisy ARI; with Digits 0.65 vs 0.69).
* Baselines run with default settings; tuning can change the ranking (see the PFCM grid).
* The number of clusters is given to every method.
* AE+FCM is a two-stage pipeline.

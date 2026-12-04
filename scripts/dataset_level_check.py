"""Dataset-level statistics and leave-one-dataset-out checks, from the main benchmark results.

The 84 noisy conditions are 12 per dataset, so they are not independent. This script repeats the
Friedman/Nemenyi and Holm-corrected Wilcoxon tests with the dataset as the unit (N = 7), counts
per-dataset wins, and recomputes the mean noisy ARI without Waveform and without Optdigits.

Usage (from the repository root, after the main run):
    python scripts/dataset_level_check.py [results/full/raw_results.csv]
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, studentized_range

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "full", "raw_results.csv")
    df = pd.read_csv(path)
    if "error" in df: df = df[df.error.fillna("") == ""]
    noisy = df[df.noise != "none"]
    M = noisy.groupby(["dataset", "method"]).ari.mean().unstack()       # datasets x methods
    k, N = M.shape[1], M.shape[0]
    ranks = M.rank(axis=1, ascending=False).mean().sort_values()
    chi2, p = friedmanchisquare(*[M[c] for c in M.columns])
    cd = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))
    print(f"Dataset-level Friedman (N={N}, k={k}): chi2 = {chi2:.1f}, p = {p:.3g}; Nemenyi CD = {cd:.2f}")
    print("Average ranks:", ranks.round(2).to_dict())
    pairs = [(a, b) for i, a in enumerate(M.columns) for b in M.columns[i + 1:]]
    pv = [wilcoxon(M[a], M[b]).pvalue for a, b in pairs]
    sig = [(a, b) for (a, b), q in zip(pairs, holm(pv)) if q < 0.05]
    print("Pairs significant after Holm correction:", sig if sig else "none")
    for other in ["t-mixture", "GMM+noise"]:
        if other in M:
            w = int((M["ST-RNC"] > M[other]).sum())
            print(f"ST-RNC vs {other}: higher on {w} of {N} datasets")
    for drop in ["waveform", "optdigits"]:
        sub = noisy[noisy.dataset != drop].groupby("method").ari.mean()
        print(f"Mean noisy ARI without {drop}: ST-RNC {sub['ST-RNC']:.2f}, t-mixture {sub['t-mixture']:.2f}")


if __name__ == "__main__":
    main()

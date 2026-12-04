"""Noise-flag check for ST-RNC and NC.

Reproduces the seed-0 reference numbers:
  * recall and precision of the built-in noise flag, pooled over all 84 noisy conditions
  * share of CLEAN samples that the flag marks as noise (pooled over samples)
It also verifies that the per-condition F1 matches results/full/raw_results.csv.

Run from the repository root:   python scripts/noise_flag_check.py [--quick] [--jobs N]
Output: results/full/noise_flag_check.csv and a summary on screen. About 10 min on 2 cores.
"""
import argparse, os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from fznb import data, noise
from fznb.methods import make

DS = ["waveform", "segmentation", "satimage", "optdigits", "pendigits", "texture", "mfeat_factors"]
SEED = 0

def noisy_job(ds, nt, lv):
    D = data.load(ds)
    ns = int(np.random.default_rng([SEED, int(round(lv * 1000)), sum(map(ord, ds)), sum(map(ord, nt))]).integers(2**31))
    X, inj, con = noise.inject(D.X, D.y, nt, lv, ns)
    rows = []
    for name in ["NC", "ST-RNC"]:
        fl = make(name, seed=SEED).fit(X, D.n_clusters).outlier_flag
        rows.append(dict(kind="noisy", ds=ds, nt=nt, lv=lv, method=name, tp=int((fl & con).sum()),
                         nflag=int(fl.sum()), ncon=int(con.sum()), n=len(fl)))
    return rows

def clean_job(ds):
    D = data.load(ds)
    rows = []
    for name in ["NC", "ST-RNC"]:
        fl = make(name, seed=SEED).fit(D.X, D.n_clusters).outlier_flag
        rows.append(dict(kind="clean", ds=ds, method=name, nflag=int(fl.sum()), n=len(fl)))
    return rows

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    ds = DS[:2] if a.quick else DS
    levels = (0.1,) if a.quick else (0.05, 0.1, 0.2)
    nts = noise.NOISE_TYPES[:2] if a.quick else noise.NOISE_TYPES
    res = Parallel(n_jobs=a.jobs)(
        [delayed(noisy_job)(d, t, l) for d in ds for t in nts for l in levels] + [delayed(clean_job)(d) for d in ds])
    df = pd.DataFrame([r for rs in res for r in rs])
    out = os.path.join(ROOT, "results", "full", "noise_flag_check.csv"); os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print("\nPooled over all noisy conditions (seed 0):")
    for m, g in df[df.kind == "noisy"].groupby("method"):
        print(f"  {m:7s} recall {g.tp.sum() / g.ncon.sum():.3f}   precision {g.tp.sum() / g.nflag.sum():.3f}")
    print("Share of clean samples flagged as noise (pooled over samples):")
    for m, g in df[df.kind == "clean"].groupby("method"):
        print(f"  {m:7s} {g.nflag.sum() / g.n.sum():.3f}")
    raw = os.path.join(ROOT, "results", "full", "raw_results.csv")
    if os.path.exists(raw) and not a.quick:
        r = pd.read_csv(raw); r = r[(r.noise != "none") & (r.seed == SEED) & r.method.isin(["NC", "ST-RNC"])]
        n = df[df.kind == "noisy"].copy(); n["prec"] = n.tp / n.nflag.clip(lower=1); n["rec"] = n.tp / n.ncon
        n["f1"] = 2 * n.prec * n.rec / (n.prec + n.rec).replace(0, np.nan)
        m = r.merge(n, left_on=["dataset", "noise", "level", "method"], right_on=["ds", "nt", "lv", "method"])
        print(f"Max |F1 here - F1 in raw_results.csv| over {len(m)} rows: {(m.outlier_f1 - m.f1).abs().max():.2e}")

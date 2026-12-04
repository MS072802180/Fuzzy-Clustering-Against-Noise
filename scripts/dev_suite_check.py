"""Development-suite check.

Mean ARI over noisy conditions on the development suite (Iris, Wine, WDBC, Digits, two small
synthetic sets), 4 noise types x 3 levels x 10 seeds, for: NC, ST-RNC with the Xie-Beni selection
rule ('xb') and a rule that lowers m only when clusters collapse ('guard').
Reference values: 0.69 / 0.68 / 0.65 with Digits and 0.74 / 0.73 / 0.75 (xb / guard / NC) without it.

Run from the repository root:   python scripts/dev_suite_check.py [--quick] [--jobs N]
Output: results/dev_suite_check.csv and a summary on screen. About 3-5 min on 2 cores.
"""
import argparse, os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from fznb import data, noise, metrics
from fznb.methods import make

DS = ["S1_2d_unequal", "S2_10d_blobs", "iris", "wine", "breast_cancer", "digits"]

def job(ds, nt, lv, seed):
    D = data.load(ds)
    ns = int(np.random.default_rng([seed, int(round(lv * 1000)), sum(map(ord, ds)), sum(map(ord, nt))]).integers(2**31))
    X, inj, con = noise.inject(D.X, D.y, nt, lv, ns); out = []
    for name, kw, lab in [("NC", {}, "NC"), ("ST-RNC", {"rule": "xb"}, "xb"), ("ST-RNC", {"rule": "guard"}, "guard")]:
        f = make(name, seed=seed, **kw).fit(X, D.n_clusters)
        out.append(dict(ds=ds, nt=nt, lv=lv, seed=seed, rule=lab,
                        ari=metrics.evaluate(D.y, f.labels, f.outlier_score, f.outlier_flag, inj, con)["ari"]))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    seeds = range(2) if a.quick else range(10)
    levels = (0.1,) if a.quick else (0.05, 0.1, 0.2)
    ds = DS[:3] if a.quick else DS
    res = Parallel(n_jobs=a.jobs)(delayed(job)(d, t, l, s) for d in ds for t in noise.NOISE_TYPES for l in levels for s in seeds)
    df = pd.DataFrame([r for rs in res for r in rs])
    out = os.path.join(ROOT, "results", "dev_suite_check.csv"); os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print("\nMean noisy ARI, all development sets:     ", df.groupby("rule").ari.mean().round(3).to_dict())
    print("Mean noisy ARI, without Digits:            ", df[df.ds != "digits"].groupby("rule").ari.mean().round(3).to_dict())
    print("Per dataset:\n", df.groupby(["ds", "rule"]).ari.mean().unstack().round(3))

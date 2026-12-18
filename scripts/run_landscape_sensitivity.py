"""Sensitivity of the landscape-complexity analysis (RSASE-D round 2, Reviewer #2 comment 3).

On the evaluation points of run_landscape_complexity.py (results/v2/landscape_complexity/points.csv):
  1. class composition: odds ratio of correct classification per unit of entropy from a logistic
     regression with the reference class as covariate (one indicator per class), compared with the
     entropy-only model;
  2. window size: local heterogeneity recomputed in windows of about 50, 100 and 200 m, with OA
     per heterogeneity class and both odds ratios.
95% CIs: 1,000 bootstrap resamples of the 2 km blocks (Bern, Madrid) or of points within strata
(Manaus, with stratum weights), as in run_landscape_complexity.py.

Output: results/v2/landscape_complexity/sensitivity.json, sensitivity_report.txt
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from geoembeddings.config import RESULTS_ROOT
from run_landscape_complexity import EMBS, load_lc, window_stats

OUT = RESULTS_ROOT / "v2" / "landscape_complexity"
WINDOWS = [50.0, 100.0, 200.0]
N_BOOT = 1000
SEED = 42
warnings.filterwarnings("ignore")


def window_half(T, lat, win_m):
    h = abs(T.e) * 110_574.0
    w = abs(T.a) * 111_320.0 * np.cos(np.radians(lat))
    return int(round(win_m / h)) // 2, int(round(win_m / w)) // 2


def odds_ratio(ent, correct, w, cls=None, classes=None):
    X = ent.reshape(-1, 1)
    if cls is not None:
        X = np.column_stack([X] + [(cls == c).astype(float) for c in classes[1:]])
    m = LogisticRegression(penalty=None, max_iter=2000)
    m.fit(X, correct, sample_weight=w)
    return float(np.exp(m.coef_[0, 0]))


def main():
    P = pd.read_csv(OUT / "points.csv")
    res, lines = {}, []
    for region, g0 in P.groupby("region", sort=False):
        lc, T = load_lc(region)
        inv = ~T
        cols, rows = inv * (g0.lon.to_numpy(), g0.lat.to_numpy())
        rows, cols = np.floor(rows).astype(int), np.floor(cols).astype(int)
        res[region] = {}
        for win in WINDOWS:
            rr, cc = window_half(T, float(g0.lat.mean()), win)
            n_cls, ent = window_stats(lc, rows, cols, rr, cc)
            g = g0.assign(n_cls=n_cls, entropy=ent)
            g = g[g.entropy.notna()].reset_index(drop=True)
            g["bin"] = np.minimum(g.n_cls, 3).astype(int)
            classes = sorted(g.y_true.unique())
            groups = [np.where(g.group.to_numpy() == k)[0] for k in g.group.unique()]
            keys = list(range(len(groups)))
            rng = np.random.default_rng(SEED)
            boot_idx = []
            for _ in range(N_BOOT):
                if region == "manaus":
                    boot_idx.append(np.concatenate([rng.choice(v, len(v)) for v in groups]))
                else:
                    boot_idx.append(np.concatenate([groups[k] for k in rng.choice(keys, len(keys))]))
            ent_a, cls_a, w_a, bin_a = g.entropy.to_numpy(), g.y_true.to_numpy(), g.w.to_numpy(), g.bin.to_numpy()
            r = {"window_px": f"{2 * rr + 1}x{2 * cc + 1}", "n": len(g),
                 "bin_shares": [float(np.average(bin_a == k, weights=w_a)) for k in (1, 2, 3)]}
            for e in EMBS:
                corr = (g[f"pred_{e}"].to_numpy() == cls_a).astype(int)
                oa_bin = [float(np.average(corr[bin_a == k], weights=w_a[bin_a == k])) if (bin_a == k).any() else None
                          for k in (1, 2, 3)]
                o1, o2 = odds_ratio(ent_a, corr, w_a), odds_ratio(ent_a, corr, w_a, cls_a, classes)
                b1, b2 = [], []
                for ii in boot_idx:
                    if len(np.unique(corr[ii])) < 2:
                        continue
                    b1.append(odds_ratio(ent_a[ii], corr[ii], w_a[ii]))
                    b2.append(odds_ratio(ent_a[ii], corr[ii], w_a[ii], cls_a[ii], classes))
                r[e] = {"OA_by_bin": oa_bin, "n_by_bin": [int((bin_a == k).sum()) for k in (1, 2, 3)],
                        "OR_entropy": o1, "OR_entropy_ci": np.percentile(b1, [2.5, 97.5]).tolist(),
                        "OR_entropy_class_adjusted": o2, "OR_entropy_class_adjusted_ci": np.percentile(b2, [2.5, 97.5]).tolist()}
                lines.append(f"{region:7s} {int(win):3d} m ({r['window_px']:>5s}) {e:10s} OA by bin "
                             f"{[None if x is None else round(x, 3) for x in oa_bin]} n {r[e]['n_by_bin']} | OR {o1:.3f} "
                             f"[{r[e]['OR_entropy_ci'][0]:.3f}-{r[e]['OR_entropy_ci'][1]:.3f}] | class-adjusted OR {o2:.3f} "
                             f"[{r[e]['OR_entropy_class_adjusted_ci'][0]:.3f}-{r[e]['OR_entropy_class_adjusted_ci'][1]:.3f}]")
                print(lines[-1], flush=True)
            res[region][str(int(win))] = r
        del lc
    with open(OUT / "sensitivity.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    (OUT / "sensitivity_report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

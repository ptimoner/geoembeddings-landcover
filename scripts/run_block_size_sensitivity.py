"""Spatial dependence of the test-set uncertainty (RSASE-D round 2, Reviewer #2 comment 4).

On the spatial-block test points of each region (results/v2/bootstrap_ci_block/<region>/
test_predictions.csv), compares:
  - 95% CIs of OA and macro-F1 from a per-point bootstrap and from block bootstraps that
    resample whole blocks of 2 km (the blocks of the train/test split), 10 km and 20 km
    (coarser blocks obtained by merging 5 x 5 / 10 x 10 of the 2 km grid cells);
  - the TESSERA vs AlphaEarth comparison by McNemar's exact test (independent points) and by
    the paired bootstrap with the same block sizes;
  - the ratio of the block-bootstrap to the per-point-bootstrap standard error of OA
    (square root of the design effect), as a measure of the dependence between test points.

Output: results/v2/block_size_sensitivity/{results.json, report.txt}
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from geoembeddings.config import RESULTS_ROOT
from geoembeddings.uncertainty import mcnemar_test

OUT = RESULTS_ROOT / "v2" / "block_size_sensitivity"
N_BOOT = 1000
SEED = 42
SCHEMES = [("point", None), ("block_2km", 1), ("block_10km", 5), ("block_20km", 10)]


def groups_for(block_id, factor):
    if factor is None:
        return np.arange(len(block_id))
    ij = block_id.str.split("_", expand=True).astype(int)
    return ((ij[0] // factor).astype(str) + "_" + (ij[1] // factor).astype(str)).to_numpy()


def boot(y, a, b, groups, rng):
    members = list(pd.Series(groups).groupby(groups).indices.values())
    out = []
    for _ in range(N_BOOT):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        yi = y[idx]
        r = []
        for p in (a, b):
            r += [accuracy_score(yi, p[idx]), f1_score(yi, p[idx], average="macro", zero_division=0)]
        out.append(r)
    return np.array(out), len(members)


def p2(v):
    return float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res, lines = {}, []
    for region in ["bern", "madrid", "manaus"]:
        d = pd.read_csv(RESULTS_ROOT / "v2" / "bootstrap_ci_block" / region / "test_predictions.csv")
        y, t, a = d.y_true.to_numpy(), d.pred_tessera.to_numpy(), d.pred_alphaearth.to_numpy()
        est = {"tessera": (accuracy_score(y, t), f1_score(y, t, average="macro")),
               "alphaearth": (accuracy_score(y, a), f1_score(y, a, average="macro"))}
        mc = mcnemar_test(y, t, a)
        r = {"n_test": len(d), "estimates": est, "mcnemar_exact_p": mc["exact_binomial_p"],
             "mcnemar_tessera_only": mc["only_a_correct"], "mcnemar_alphaearth_only": mc["only_b_correct"],
             "schemes": {}}
        lines += [f"== {region}: {len(d)} test points; McNemar TESSERA-only {mc['only_a_correct']}, "
                  f"AlphaEarth-only {mc['only_b_correct']}, exact p = {mc['exact_binomial_p']:.4f}"]
        se_point = None
        for name, f in SCHEMES:
            B, ng = boot(y, t, a, groups_for(d.block_id, f), np.random.default_rng(SEED))
            ci = lambda v: np.percentile(v, [2.5, 97.5]).tolist()
            dacc, df1 = B[:, 0] - B[:, 2], B[:, 1] - B[:, 3]
            se = {"tessera": float(B[:, 0].std()), "alphaearth": float(B[:, 2].std()), "diff": float(dacc.std())}
            if se_point is None:
                se_point = se
            s = {"n_groups": ng,
                 "tessera": {"OA_ci": ci(B[:, 0]), "F1_ci": ci(B[:, 1])},
                 "alphaearth": {"OA_ci": ci(B[:, 2]), "F1_ci": ci(B[:, 3])},
                 "diff_OA": est["tessera"][0] - est["alphaearth"][0], "diff_OA_ci": ci(dacc), "p_OA": p2(dacc),
                 "diff_F1": est["tessera"][1] - est["alphaearth"][1], "diff_F1_ci": ci(df1), "p_F1": p2(df1),
                 "se_ratio_OA": {k: se[k] / se_point[k] for k in se}}
            r["schemes"][name] = s
            lines.append(
                f"  {name:10s} groups {ng:5d} | TESSERA OA {est['tessera'][0]:.3f} [{s['tessera']['OA_ci'][0]:.3f}-{s['tessera']['OA_ci'][1]:.3f}]"
                f" F1 {est['tessera'][1]:.3f} [{s['tessera']['F1_ci'][0]:.3f}-{s['tessera']['F1_ci'][1]:.3f}]"
                f" | AlphaEarth OA {est['alphaearth'][0]:.3f} [{s['alphaearth']['OA_ci'][0]:.3f}-{s['alphaearth']['OA_ci'][1]:.3f}]"
                f" F1 {est['alphaearth'][1]:.3f} [{s['alphaearth']['F1_ci'][0]:.3f}-{s['alphaearth']['F1_ci'][1]:.3f}]"
                f" | dOA {s['diff_OA']:+.3f} [{s['diff_OA_ci'][0]:+.3f},{s['diff_OA_ci'][1]:+.3f}] p={s['p_OA']:.3f}"
                f" dF1 {s['diff_F1']:+.3f} p={s['p_F1']:.3f}"
                f" | SE ratio OA T {s['se_ratio_OA']['tessera']:.2f} A {s['se_ratio_OA']['alphaearth']:.2f} diff {s['se_ratio_OA']['diff']:.2f}")
        res[region] = r
    with open(OUT / "results.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    rep = "\n".join(lines)
    print(rep)
    (OUT / "report.txt").write_text(rep + "\n")


if __name__ == "__main__":
    main()

"""Environmental descriptors vs direct classification (RSASE-D round 2, Reviewer #2 comment 5).

The models of the article classify the aggregated FAO LCCS Level 3 labels directly (one
multi-class Random Forest). Here the three binary descriptors of the LCCS dichotomous phase
are modelled separately and then combined with the LCCS rules:

  ED1 vegetation : primarily vegetated (Cultivated, Natural)      vs non-vegetated
  ED2 water      : aquatic (Water, incl. snow and ice, LCCS B28)   vs terrestrial  (not in Madrid: no Water)
  ED3 human      : cultivated/managed or artificial (Cultivated, Artificial) vs natural

  combination: aquatic -> Water (or Natural Vegetation if vegetated: natural aquatic vegetation,
               merged with Natural Vegetation as wetlands are in the references);
               terrestrial: vegetated & human -> Cultivated, vegetated & natural -> Natural,
               non-vegetated & human -> Artificial, non-vegetated & natural -> Bare Areas

Same calibration tables, spatial-block train/test split and tuned hyperparameters as the
direct models (results/v2/spatial_block/<region>/<emb>); test points identical to
results/v2/bootstrap_ci_block/<region>/test_predictions.csv (direct predictions taken from it).

Also, for Bern, a 6-class direct model with GEOSTAT 17 (glaciers, permanent snow) as a separate
class, to test whether snow and ice can be separated from open water (water-state descriptor).

Output: results/v2/descriptors/{results.json, test_predictions_<region>.csv, report.txt}
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from geoembeddings.config import RESULTS_ROOT
from geoembeddings.regions import bern, madrid, manaus
from geoembeddings.uncertainty import block_bootstrap_ci, load_best_params, paired_block_bootstrap
from run_reference_swap import region_tables
from run_uncertainty import _split_with_pid

OUT = RESULTS_ROOT / "v2" / "descriptors"
REGIONS = {"bern": bern, "madrid": madrid, "manaus": manaus}
EMBS = ["tessera", "alphaearth"]
ED = {"vegetation": lambda y: np.isin(y, [2, 3]).astype(int),
      "water": lambda y: (y == 5).astype(int),
      "human": lambda y: np.isin(y, [1, 2]).astype(int)}


def combine(veg, wat, hum):
    out = np.where(veg == 1, np.where(hum == 1, 2, 3), np.where(hum == 1, 1, 4))
    return np.where(wat == 1, np.where(veg == 1, 3, 5), out)


def fit_predict(params, ncore, seed, X_tr, y_tr, X_te):
    rf = RandomForestClassifier(**params, n_jobs=ncore, random_state=seed)
    rf.fit(X_tr, y_tr)
    return rf.predict(X_te)


def main(ncore=8):
    OUT.mkdir(parents=True, exist_ok=True)
    res, lines = {}, []
    for region, rm in REGIONS.items():
        cfg = rm.CONFIG
        ref = pd.read_csv(RESULTS_ROOT / "v2" / "bootstrap_ci_block" / region / "test_predictions.csv")
        ref["point_id"] = ref.point_id.astype(str)
        tables = region_tables(rm)
        out = None
        res[region] = {}
        for emb in EMBS:
            table, cols = tables[emb]
            X, y, pid = table[cols], table["value"], table["point_id"].astype(str)
            Xtr, Xte, ytr, yte, ptr, pte, bte = _split_with_pid(X, y, pid, table["lon"], table["lat"], "spatial_block", cfg)
            d = pd.DataFrame({"point_id": pte.to_numpy(), "block_id": bte.to_numpy(), "y_true": yte.to_numpy()})
            d = d.merge(ref[["point_id", "block_id", "y_true", f"pred_{emb}"]], on="point_id", suffixes=("", "_ref"))
            assert len(d) == len(ref) == len(pte) and (d.block_id == d.block_id_ref).all() and (d.y_true == d.y_true_ref).all()
            order = pd.Series(np.arange(len(pte)), index=pte.to_numpy()).loc[d.point_id].to_numpy()
            Xte, ytr = Xte.to_numpy()[order], ytr.to_numpy()
            params = load_best_params(RESULTS_ROOT / "v2" / "spatial_block" / region / emb)
            classes = sorted(np.unique(ytr))
            eds = [k for k in ED if not (k == "water" and 5 not in classes)]
            for k in ED:
                d[f"ed_{k}"] = (fit_predict(params, ncore, cfg.random_state, Xtr, ED[k](ytr), Xte) if k in eds
                                else np.zeros(len(d), int))
            d["pred_desc"] = combine(d.ed_vegetation, d.ed_water, d.ed_human)
            yt, yd, yc = d.y_true.to_numpy(), d[f"pred_{emb}"].to_numpy(), d.pred_desc.to_numpy()
            r = {"classes": [int(c) for c in classes], "descriptors": eds,
                 "direct": block_bootstrap_ci(yt, yd, d.block_id), "descriptor_based": block_bootstrap_ci(yt, yc, d.block_id),
                 "desc_minus_direct": paired_block_bootstrap(yt, yc, yd, d.block_id),
                 "n_outside_legend": int((~np.isin(yc, classes)).sum()),
                 "f1_by_class": {int(c): {"direct": float(f1_score(yt, yd, labels=[c], average=None)[0]),
                                          "descriptor_based": float(f1_score(yt, yc, labels=[c], average=None)[0])} for c in classes},
                 "ed_accuracy": {}}
            for k in eds:
                t = ED[k](yt)
                r["ed_accuracy"][k] = {"prevalence": float(t.mean()),
                                       "ed_model": {"OA": accuracy_score(t, d[f"ed_{k}"]), "F1": f1_score(t, d[f"ed_{k}"])},
                                       "from_direct": {"OA": accuracy_score(t, ED[k](yd)), "F1": f1_score(t, ED[k](yd))}}
            # Bern: snow and ice as a separate class
            if region == "bern":
                if "raw_class" in table:
                    raw = table.assign(point_id=pid).set_index("point_id")["raw_class"].astype(int)
                else:
                    sh = rm.build_shared_calibration_table()
                    raw = sh.assign(point_id=sh.point_id.astype(str)).set_index("point_id")["raw_class"].astype(int)
                y6tr = np.where(raw.loc[ptr.to_numpy()].to_numpy() == 17, 6, ytr)
                y6te = np.where(raw.loc[d.point_id].to_numpy() == 17, 6, yt)
                p6 = fit_predict(params, ncore, cfg.random_state, Xtr, y6tr, Xte)
                gl = y6te == 6
                r["snow_ice"] = {"n_train": int((y6tr == 6).sum()), "n_test": int(gl.sum()),
                                 "n_test_open_water": int((y6te == 5).sum()),
                                 "f1_6class": {int(c): float(f1_score(y6te, p6, labels=[c], average=None)[0]) for c in [4, 5, 6]},
                                 "glacier_points_pred_5class": {int(k): int(v) for k, v in pd.Series(yd[gl]).value_counts().items()},
                                 "glacier_points_pred_6class": {int(k): int(v) for k, v in pd.Series(p6[gl]).value_counts().items()},
                                 "OA_6class": accuracy_score(y6te, p6),
                                 "OA_6class_collapsed_to_5": accuracy_score(yt, np.where(p6 == 6, 5, p6)),
                                 "OA_5class": accuracy_score(yt, yd)}
            res[region][emb] = r
            d = d.rename(columns={c: f"{c}_{emb}" for c in ["ed_vegetation", "ed_water", "ed_human", "pred_desc"]})
            keep = ["point_id", "block_id", "y_true", f"pred_{emb}"] + [c for c in d if c.endswith(f"_{emb}") and c.startswith(("ed_", "pred_desc"))]
            out = d[keep] if out is None else out.merge(d[keep].drop(columns=["block_id", "y_true"]), on="point_id")
            dd = r["desc_minus_direct"]
            lines.append(f"{region:7s} {emb:10s} direct OA {r['direct']['accuracy']:.3f} F1 {r['direct']['f1_macro']:.3f} | "
                         f"descriptors OA {r['descriptor_based']['accuracy']:.3f} F1 {r['descriptor_based']['f1_macro']:.3f} | "
                         f"dOA {dd['diff_accuracy']:+.3f} p={dd['p_accuracy']:.3f} dF1 {dd['diff_f1_macro']:+.3f} p={dd['p_f1_macro']:.3f} | "
                         f"outside legend {r['n_outside_legend']}")
            for k, v in r["ed_accuracy"].items():
                lines.append(f"        ED {k:10s} prev {v['prevalence']:.2f}  ED model OA {v['ed_model']['OA']:.3f} F1 {v['ed_model']['F1']:.3f}"
                             f" | from direct OA {v['from_direct']['OA']:.3f} F1 {v['from_direct']['F1']:.3f}")
            if "snow_ice" in r:
                lines.append(f"        snow/ice: {json.dumps(r['snow_ice'])}")
            print(lines[-1], flush=True)
        out.to_csv(OUT / f"test_predictions_{region}.csv", index=False)
    with open(OUT / "results.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    rep = "\n".join(lines)
    print(rep)
    (OUT / "report.txt").write_text(rep + "\n")


def rescore_legend_f1():
    """Macro-F1 over the classes of each region's legend only: a descriptor combination can yield a
    class absent from the legend (Bare Areas in Manaus); such points remain errors in OA but must
    not add an empty class to the macro average. Adds 'legend_f1' to results.json."""
    res = json.load(open(OUT / "results.json"))
    for region, v in res.items():
        d = pd.read_csv(OUT / f"test_predictions_{region}.csv")
        members = list(d.groupby("block_id").indices.values())
        for emb, r in v.items():
            L = r["classes"]
            y, a, b = d.y_true.to_numpy(), d[f"pred_desc_{emb}"].to_numpy(), d[f"pred_{emb}"].to_numpy()
            f = lambda i, p: f1_score(y[i], p[i], labels=L, average="macro", zero_division=0)
            rng = np.random.default_rng(42)
            B = []
            for _ in range(1000):
                i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
                B.append((f(i, a), f(i, b)))
            B = np.array(B)
            dd = B[:, 0] - B[:, 1]
            al = np.arange(len(y))
            r["legend_f1"] = {"descriptor_based": f(al, a), "descriptor_based_ci": np.percentile(B[:, 0], [2.5, 97.5]).tolist(),
                              "direct": f(al, b), "direct_ci": np.percentile(B[:, 1], [2.5, 97.5]).tolist(),
                              "diff": f(al, a) - f(al, b), "diff_ci": np.percentile(dd, [2.5, 97.5]).tolist(),
                              "p": float(min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean())))}
            print(region, emb, {k: (round(x, 3) if isinstance(x, float) else [round(z, 3) for z in x]) for k, x in r["legend_f1"].items()})
    with open(OUT / "results.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)


if __name__ == "__main__":
    import sys
    if "--rescore" in sys.argv:
        rescore_legend_f1()
    else:
        main()
        rescore_legend_f1()

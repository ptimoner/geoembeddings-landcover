"""Manaus grassland assignment checked against the independent validation points
(RSASE-D round 2, Reviewer #2 comment 5).

Compares, on the 361 photo-interpreted points (stratified estimators, as in
run_manaus_validation_accuracy.py):
  - ESA WorldCover with Grassland -> Cultivated Vegetation (article) or -> Natural Vegetation
  - TESSERA / AlphaEarth final models calibrated with each assignment
    (results/v2/spatial_block/manaus/<emb>/best_model.pkl and
     results/v2/grassland_sensitivity/manaus/<emb>/best_model.pkl)
95% CIs and paired differences: 1,000 bootstrap resamples of points within strata.

Output: results/v2/manaus_validation/grassland_assignment.json
"""
import json

import joblib
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

from geoembeddings.config import RESULTS_ROOT
from geoembeddings.regions import manaus
from run_manaus_validation_accuracy import metrics

VAL = RESULTS_ROOT / "v2" / "manaus_validation"
N_BOOT, SEED = 1000, 42


def main():
    df = pd.read_csv(VAL / "validation_scored_points.csv")
    lon, lat = df.lon.to_numpy(), df.lat.to_numpy()
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32721", always_xy=True).transform(lon, lat)
    preds = {"WorldCover_grass_cultivated": df.pred_WorldCover.to_numpy(),
             "WorldCover_grass_natural": np.where(df.esa_code == 30, 3, df.pred_WorldCover).astype(int)}
    for e, coords in [("tessera", (x, y)), ("alphaearth", (lon, lat))]:
        for tag, d in [("grass_cultivated", "spatial_block"), ("grass_natural", "grassland_sensitivity")]:
            m = joblib.load(RESULTS_ROOT / "v2" / d / "manaus" / e / "best_model.pkl")
            with rasterio.open(manaus.EMBEDDINGS[e].raster_path) as s:
                X = pd.DataFrame(np.array(list(s.sample(list(zip(*coords))))), columns=m.feature_names_in_)
            preds[f"{e}_{tag}"] = m.predict(X)
    assert (preds["tessera_grass_cultivated"] == df.pred_tessera).all()
    ref, w, strata = df.ref.to_numpy(), df.w.to_numpy(), df.stratum.to_numpy()
    est = {k: metrics(ref, p, w) for k, p in preds.items()}
    rng = np.random.default_rng(SEED)
    idx_h = [np.where(strata == h)[0] for h in np.unique(strata)]
    boot = {k: [] for k in preds}
    for _ in range(N_BOOT):
        ii = np.concatenate([rng.choice(v, len(v)) for v in idx_h])
        for k, p in preds.items():
            boot[k].append(metrics(ref[ii], p[ii], w[ii]))
    boot = {k: pd.DataFrame(v) for k, v in boot.items()}
    res = {"n": len(df), "maps": {}, "natural_minus_cultivated": {},
           "share_area_ref_cultivated": float(w[ref == 2].sum() / w.sum()),
           "pred_classes": {k: sorted(int(c) for c in np.unique(p)) for k, p in preds.items()}}
    for k in preds:
        res["maps"][k] = {m: [est[k][m], *np.nanpercentile(boot[k][m], [2.5, 97.5])]
                          for m in ["OA", "macroF1", "F1_2", "F1_3", "UA_2", "PA_2"]}
    for b in ["WorldCover", "tessera", "alphaearth"]:
        a, c = f"{b}_grass_natural", f"{b}_grass_cultivated"
        res["natural_minus_cultivated"][b] = {}
        for m in ["OA", "macroF1"]:
            dd = boot[a][m] - boot[c][m]
            res["natural_minus_cultivated"][b][m] = [est[a][m] - est[c][m], *np.percentile(dd, [2.5, 97.5]),
                                                     float(min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean())))]
    with open(VAL / "grassland_assignment.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    for k, v in res["maps"].items():
        print(f"{k:32s} " + "  ".join(f"{m} {x[0]:.3f} [{x[1]:.3f}-{x[2]:.3f}]" for m, x in v.items()))
    print(json.dumps(res["natural_minus_cultivated"], indent=1), res["share_area_ref_cultivated"], res["pred_classes"])


if __name__ == "__main__":
    main()

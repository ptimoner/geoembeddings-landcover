"""Accuracy of the final Manaus maps against the photo-interpreted validation points
(RSASE-D round 2, R2.2).

Reference = labels exported from label_manaus_interpreter1.html. Maps scored:
  - TESSERA and AlphaEarth: final RF models (results/v2/spatial_block/manaus/<emb>/best_model.pkl,
    tuned with spatial-block CV and refit on all 10,000 WorldCover calibration points; these
    produce the published maps)
  - S2/S1 baseline: RF with its tuned hyperparameters refit on all calibration points with
    valid baseline features (cached in results/v2/s2s1_baseline/manaus/final_model_all_points.pkl)
  - ESA WorldCover 2021 itself (= the stratum of each point)
Points labelled Bare (not modelled in Manaus) or Unclear are excluded and counted.

Estimators: stratified random sampling with strata = WorldCover classes, which differ from the
classes of the other maps, so each point carries the weight (stratum area / scored points in the
stratum) and the error matrix is estimated in area proportions (Stehman, 2014). OA, user's and
producer's accuracy, class F1 and macro F1 are derived from it; 95% CIs and paired differences
between maps come from 1,000 bootstrap resamples of points within strata.

  python run_manaus_validation_accuracy.py <labels.csv>
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from sklearn.ensemble import RandomForestClassifier

from geoembeddings.config import DATA_ROOT, RESULTS_ROOT
from geoembeddings.regions import manaus
from run_s2s1_baseline import sample_at, tessera_table

VAL = RESULTS_ROOT / "v2" / "manaus_validation"
CODE = {"Artificial Surface": 1, "Cultivated Vegetation": 2, "Natural Vegetation": 3, "Bare": 4, "Water": 5}
NAME = {v: k for k, v in CODE.items()}
CLASSES = [1, 2, 3, 5]
MAPS = ["WorldCover", "tessera", "alphaearth", "s2s1_baseline"]
BASELINE_PKL = RESULTS_ROOT / "v2" / "s2s1_baseline" / "manaus" / "final_model_all_points.pkl"
N_BOOT, SEED = 1000, 42


def baseline_model():
    """Baseline RF refit on all calibration points (as the embedding models), cached."""
    if BASELINE_PKL.exists():
        return joblib.load(BASELINE_PKL)
    table, _ = tessera_table(manaus)
    X = sample_at(DATA_ROOT / "Manaus" / "s2s1_baseline" / "s2s1_2021.tif", table["lon"], table["lat"])
    ok = ~(X == 0).all(axis=1).to_numpy()
    print(f"baseline refit on {int(ok.sum())} / {len(X)} calibration points")
    rf = RandomForestClassifier(n_estimators=400, max_depth=None, max_features="sqrt", min_samples_leaf=5,
                                min_samples_split=2, class_weight=None, n_jobs=8,
                                random_state=manaus.CONFIG.random_state)
    rf.fit(X[ok], table["value"].to_numpy()[ok])
    joblib.dump(rf, BASELINE_PKL)
    return rf


def metrics(ref, pred, w):
    """Area-weighted error matrix -> OA, UA, PA, F1 per class, macro F1."""
    tot = w.sum()
    out = {"OA": float(w[ref == pred].sum() / tot)}
    f1s = []
    for c in CLASSES:
        pii = w[(ref == c) & (pred == c)].sum()
        ua = pii / w[pred == c].sum() if w[pred == c].sum() > 0 else np.nan
        pa = pii / w[ref == c].sum() if w[ref == c].sum() > 0 else np.nan
        f1 = 2 * ua * pa / (ua + pa) if (ua + pa) > 0 else 0.0
        out[f"UA_{c}"], out[f"PA_{c}"], out[f"F1_{c}"] = ua, pa, f1
        f1s.append(f1)
    out["macroF1"] = float(np.nanmean(f1s))
    return out


def main(labels_csv):
    lab = pd.read_csv(labels_csv)
    key = pd.read_csv(VAL / "validation_key.csv")
    area = pd.read_csv(VAL / "strata_weights.csv").set_index("stratum").area_km2
    df = key.merge(lab[["point_id", "label", "confidence", "sentinel2_used", "image_date"]], on="point_id", how="inner")
    print(f"{len(lab)} labels read, {len(df)} matched to the key")
    print(pd.crosstab(df.stratum_label, df.label).to_string(), "\n")
    excl = ~df.label.isin([k for k, v in CODE.items() if v != 4])
    print(f"excluded (Bare / Unclear): {int(excl.sum())}")
    df = df[~excl].reset_index(drop=True)
    df["ref"] = df.label.map(CODE)
    n_h = df.stratum.value_counts()
    df["w"] = df.stratum.map(area / n_h)

    lon, lat = df.lon.to_numpy(), df.lat.to_numpy()
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32721", always_xy=True).transform(lon, lat)
    preds = {"WorldCover": df.stratum.to_numpy()}
    for e, coords in [("tessera", (x, y)), ("alphaearth", (lon, lat))]:
        m = joblib.load(RESULTS_ROOT / "v2" / "spatial_block" / "manaus" / e / "best_model.pkl")
        with rasterio.open(manaus.EMBEDDINGS[e].raster_path) as s:
            X = pd.DataFrame(np.array(list(s.sample(list(zip(*coords))))), columns=m.feature_names_in_)
        preds[e] = m.predict(X)
    preds["s2s1_baseline"] = baseline_model().predict(sample_at(DATA_ROOT / "Manaus" / "s2s1_baseline" / "s2s1_2021.tif", lon, lat))
    for k, p in preds.items():
        df[f"pred_{k}"] = p

    ref, w, strata = df.ref.to_numpy(), df.w.to_numpy(), df.stratum.to_numpy()
    est = {k: metrics(ref, preds[k], w) for k in MAPS}
    rng = np.random.default_rng(SEED)
    idx_h = {h: np.where(strata == h)[0] for h in np.unique(strata)}
    boot = {k: [] for k in MAPS}
    for _ in range(N_BOOT):
        ii = np.concatenate([rng.choice(v, len(v), replace=True) for v in idx_h.values()])
        for k in MAPS:
            boot[k].append(metrics(ref[ii], preds[k][ii], w[ii]))
    boot = {k: pd.DataFrame(v) for k, v in boot.items()}

    res = {"n_scored": int(len(df)), "n_excluded": int(excl.sum()), "n_per_stratum": {NAME[int(h)]: int(n) for h, n in n_h.items()},
           "maps": {}, "differences": {}}
    for k in MAPS:
        res["maps"][k] = {m: [est[k][m], *np.nanpercentile(boot[k][m], [2.5, 97.5])] for m in est[k]}
    for a, b in [("tessera", "WorldCover"), ("alphaearth", "WorldCover"), ("s2s1_baseline", "WorldCover"),
                 ("tessera", "s2s1_baseline"), ("alphaearth", "s2s1_baseline"), ("alphaearth", "tessera")]:
        res["differences"][f"{a}-{b}"] = {}
        for m in ["OA", "macroF1"]:
            d = boot[a][m] - boot[b][m]
            p = 2 * min((d <= 0).mean(), (d >= 0).mean())
            res["differences"][f"{a}-{b}"][m] = [est[a][m] - est[b][m], *np.percentile(d, [2.5, 97.5]), min(p, 1.0)]
    sure = df.confidence == "sure"
    res["sure_only"] = {"n": int(sure.sum()),
                        **{k: metrics(ref[sure], preds[k][sure], df.stratum[sure].map(area / df.stratum[sure].value_counts()).to_numpy())["OA"]
                           for k in MAPS}}
    res["confidence"] = df.groupby("stratum_label").confidence.value_counts().unstack(fill_value=0).to_dict("index")
    res["stratum_correct"] = {NAME[int(h)]: {k: int((g.ref == g[f"pred_{k}"]).sum()) for k in MAPS} | {"n": len(g)}
                              for h, g in df.groupby("stratum")}
    res["reference_by_stratum"] = pd.crosstab(df.stratum.map(NAME), df.label).to_dict("index")
    dates = pd.to_datetime(df.loc[df.image_date.astype(str).str.len() == 10, "image_date"])
    gap = (dates - pd.Timestamp("2021-07-01")).abs().dt.days / 365.25
    res["imagery"] = {"n_vhr": int(len(dates)), "first": str(dates.min().date()), "last": str(dates.max().date()),
                      "median_years_from_mid2021": float(gap.median()), "within_1y": float((gap <= 1).mean()),
                      "within_2y": float((gap <= 2).mean()), "sentinel2_used": int((df.sentinel2_used == "yes").sum())}

    pd.set_option("display.width", 200)
    tab = pd.DataFrame({k: {m: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" for m, v in res["maps"][k].items()} for k in MAPS})
    print(tab.to_string())
    for k, v in res["differences"].items():
        print(k, {m: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}] p={x[3]:.3f}" for m, x in v.items()})
    print("sure only:", res["sure_only"])
    print("imagery:", res["imagery"])
    print("correct by stratum:", res["stratum_correct"])
    with open(VAL / "validation_results.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    df.to_csv(VAL / "validation_scored_points.csv", index=False)
    print(f"wrote {VAL / 'validation_results.json'}")


if __name__ == "__main__":
    main(sys.argv[1])

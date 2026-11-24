"""Reference-swap experiment (RSASE-D round 2, Reviewer #2 comment 3).

Section 3.2 changed training AND evaluation labels together (in situ -> ESA WorldCover). Here
only the TRAINING reference changes, and every model is evaluated on the same points:

  train {in situ (GEOSTAT / LUCAS), ESA WorldCover}  x  test {in situ labels, WorldCover labels}

at the in situ spatial-block test points of Bern and Madrid (results/v2/bootstrap_ci_block/
<region>/test_predictions.csv, which also holds the in situ models' predictions).

WorldCover-trained models:
  - training points: class-proportional random sample of ESA WorldCover 2021 pixels, keeping
    only points outside the in situ TEST blocks (same 2 km grid), so no training point
    falls in a test block
  - classes: CLASSES_ESA.csv with Grassland (30) -> Natural Vegetation, as in GEOSTAT and
    LUCAS; snow and ice -> Water as glaciers in GEOSTAT; restricted to the classes modelled
    with the in situ reference (Madrid: no Water)
  - training size = the in situ training set (main) and 10,000 points (as in Manaus)
  - same embedding raster/year and the same tuned RF hyperparameters as the in situ model
    of that region/embedding (results/v2/spatial_block/<region>/<emb>/best_hyperparameters_*)
  - test features = exactly those of the in situ test points

Output: results/v2/reference_swap/<region>/{results.json, test_predictions.csv, report.txt}

  python run_reference_swap.py --region {bern,madrid,all} [--ncore 8]
"""
import argparse
import json

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.transform import xy
from sklearn.ensemble import RandomForestClassifier

from geoembeddings import classes as cls_mod, sampling, splitting
from geoembeddings.config import DATA_ROOT, LC_CLASSES_DIR, RESULTS_ROOT
from geoembeddings.regions import bern, madrid
from geoembeddings.shared_points import build_intersected_tables
from geoembeddings.uncertainty import block_bootstrap_ci, paired_block_bootstrap
from run_uncertainty import BLOCK_SIZE_M

REGIONS = {"bern": (bern, "Interlaken"), "madrid": (madrid, "Madrid")}
EMBS = ["tessera", "alphaearth"]
N_POOL = 40_000          # WorldCover candidates drawn before test-block exclusion and subsampling
N_FIXED = 10_000
SEED = 42


def region_tables(region_module):
    """Per-embedding calibration tables exactly as run_uncertainty.py builds them."""
    if hasattr(region_module, "build_shared_calibration_table"):
        tables, _, _ = build_intersected_tables(region_module)
        return tables
    cfg = region_module.CONFIG
    out = {}
    for e in EMBS:
        table, cols = region_module.build_feature_table(e)
        table = cls_mod.apply_class_mapping(table, "raw_class", cls_mod.load_class_mapping(cfg.class_table), out_col="value")
        table = table[table["value"].notna()].reset_index(drop=True)
        table = sampling.drop_rare_classes(table, "value", min_count=cfg.rare_class_min_count, min_frac=cfg.rare_class_min_frac)
        if cfg.n_sample is not None:
            table = sampling.stratified_budget_sample(table, "raw_class", cfg.n_sample, cfg.random_state)
        out[e] = (table, cols)
    return out


def wc_mapping():
    m = cls_mod.load_class_mapping(LC_CLASSES_DIR / "CLASSES_ESA.csv")
    m = {int(k): v for k, v in m.items()}
    m[30] = 3          # grassland -> Natural Vegetation (as GEOSTAT 8/9 and LUCAS E10/E20)
    return m


def sample_wc_pool(esa_path, n, seed):
    """Class-proportional random sample of WorldCover pixels (lon, lat, code)."""
    with rasterio.open(esa_path) as src:
        data = np.nan_to_num(src.read(1)).astype(np.uint16)
        T = src.transform
        nod = src.nodata
    valid = data != 0 if nod is None else (data != nod) & (data != 0)
    codes, counts = np.unique(data[valid], return_counts=True)
    per = np.round(counts / counts.sum() * n).astype(int)
    rng = np.random.default_rng(seed)
    parts = []
    for c, k in zip(codes, per):
        if k == 0:
            continue
        r, cc = np.where(data == c)
        ch = rng.choice(len(r), size=min(k, len(r)), replace=False)
        lon, lat = xy(T, r[ch], cc[ch])
        parts.append(pd.DataFrame({"lon": lon, "lat": lat, "code": int(c)}))
    return pd.concat(parts, ignore_index=True)


def sample_raster(path, lon, lat):
    with rasterio.open(path) as src:
        x, y = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True).transform(np.asarray(lon), np.asarray(lat))
        return np.array(list(src.sample(list(zip(x, y))))).astype(float)


def read_params(region, emb):
    p = {}
    for st in (1, 2):
        for line in (RESULTS_ROOT / "v2" / "spatial_block" / region / emb / f"best_hyperparameters_stage{st}.txt").read_text().splitlines():
            if ":" in line:
                k, v = (s.strip() for s in line.split(":", 1))
                p[k] = None if v == "None" else int(v) if v.lstrip("-").isdigit() else v
    return p


def run(region, ncore):
    rm, folder = REGIONS[region]
    cfg = rm.CONFIG
    out_dir = RESULTS_ROOT / "v2" / "reference_swap" / region
    out_dir.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(RESULTS_ROOT / "v2" / "bootstrap_ci_block" / region / "test_predictions.csv")
    test["point_id"] = test.point_id.astype(str)
    tables = region_tables(rm)
    classes = sorted(test.y_true.unique())
    mapping = wc_mapping()

    # WorldCover label at the test points
    t0 = tables["tessera"][0].assign(point_id=lambda d: d.point_id.astype(str)).set_index("point_id")
    test = test.join(t0[["lon", "lat"]], on="point_id")
    esa_path = DATA_ROOT / folder / "ESA" / "ESA_WorldCover_2021.tif"
    test["wc_code"] = np.nan_to_num(sample_raster(esa_path, test.lon, test.lat)[:, 0]).astype(int)
    test["y_wc"] = test.wc_code.map(mapping)
    test.loc[~test.y_wc.isin(classes), "y_wc"] = np.nan

    # WorldCover training pool outside the test blocks
    pool = sample_wc_pool(esa_path, N_POOL, SEED)
    pool["value"] = pool.code.map(mapping)
    pool = pool[pool.value.isin(classes)]
    pool["block_id"] = splitting.make_spatial_blocks(pool.lon, pool.lat, cfg.metric_epsg, BLOCK_SIZE_M).to_numpy()
    n_pool0 = len(pool)
    pool = pool[~pool.block_id.isin(set(test.block_id))].sample(frac=1, random_state=SEED).reset_index(drop=True)
    n_train_insitu = len(tables["tessera"][0]) - len(test)
    print(f"[{region}] test points {len(test)}, in situ training size {n_train_insitu}; WorldCover pool "
          f"{n_pool0} -> {len(pool)} outside test blocks; WorldCover label available at "
          f"{int(test.y_wc.notna().sum())} test points")

    res = {"n_test": len(test), "n_train_insitu": n_train_insitu, "classes": classes,
           "agreement_insitu_vs_wc_labels": float((test.y_true == test.y_wc)[test.y_wc.notna()].mean())}
    for emb in EMBS:
        table, cols = tables[emb]
        tt = table.assign(point_id=table.point_id.astype(str)).set_index("point_id").loc[test.point_id]
        X_test = tt[cols].to_numpy().astype(float)
        params = read_params(region, emb)
        feats_pool = None
        for size_name, n in [("matched", n_train_insitu), ("10000", N_FIXED)]:
            if n > len(pool):
                print(f"[{region}/{emb}] pool too small for {n}")
                continue
            sub = pool.iloc[:n]
            if feats_pool is None or len(feats_pool) < n:
                feats_pool = sample_raster(rm.EMBEDDINGS[emb].raster_path, pool.lon.iloc[:N_FIXED * 2], pool.lat.iloc[:N_FIXED * 2])
            X_tr = feats_pool[:n]
            ok = ~(X_tr == 0).all(axis=1) & ~np.isnan(X_tr).any(axis=1)
            rf = RandomForestClassifier(**params, n_jobs=ncore, random_state=cfg.random_state)
            rf.fit(X_tr[ok], sub.value.to_numpy()[ok])
            col = f"pred_wc_{size_name}_{emb}"
            test[col] = rf.predict(X_test)
            print(f"[{region}/{emb}] WorldCover-trained ({size_name}, n={int(ok.sum())}) fitted")

        # evaluation: 2 x 2 (train in situ / WorldCover) x (test in situ / WorldCover labels)
        r = {}
        for lab, ycol in [("insitu_labels", "y_true"), ("wc_labels", "y_wc")]:
            d = test[test[ycol].notna()]
            r[lab] = {"train_insitu": block_bootstrap_ci(d[ycol], d[f"pred_{emb}"], d.block_id)}
            for size_name in ("matched", "10000"):
                c = f"pred_wc_{size_name}_{emb}"
                if c in d:
                    r[lab][f"train_wc_{size_name}"] = block_bootstrap_ci(d[ycol], d[c], d.block_id)
                    r[lab][f"wc_{size_name}_minus_insitu"] = paired_block_bootstrap(d[ycol], d[c], d[f"pred_{emb}"], d.block_id)
        res[emb] = r
    test.to_csv(out_dir / "test_predictions.csv", index=False)
    with open(out_dir / "results.json", "w") as f:
        json.dump(res, f, indent=1, default=float)

    lines = [f"Reference swap - {region} ({len(test)} in situ test points)",
             f"agreement of WorldCover with in situ labels at the test points: {res['agreement_insitu_vs_wc_labels']:.3f}", ""]
    for emb in EMBS:
        for lab in ("insitu_labels", "wc_labels"):
            for k, v in res[emb][lab].items():
                if k.startswith("train"):
                    lines.append(f"{emb:10s} test={lab:13s} {k:17s} F1 {v['f1_macro']:.3f} [{v['f1_macro_ci'][0]:.3f}-{v['f1_macro_ci'][1]:.3f}]"
                                 f"  OA {v['accuracy']:.3f} [{v['accuracy_ci'][0]:.3f}-{v['accuracy_ci'][1]:.3f}]  n={v['n_test']}")
                else:
                    lines.append(f"{emb:10s} test={lab:13s} {k:17s} dF1 {v['diff_f1_macro']:+.3f} [{v['diff_f1_macro_ci'][0]:+.3f},{v['diff_f1_macro_ci'][1]:+.3f}] p={v['p_f1_macro']:.3f}"
                                 f"  dOA {v['diff_accuracy']:+.3f} [{v['diff_accuracy_ci'][0]:+.3f},{v['diff_accuracy_ci'][1]:+.3f}] p={v['p_accuracy']:.3f}")
        lines.append("")
    rep = "\n".join(lines)
    print(rep)
    (out_dir / "report.txt").write_text(rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", choices=list(REGIONS) + ["all"], default="all")
    ap.add_argument("--ncore", type=int, default=8)
    a = ap.parse_args()
    for r in (list(REGIONS) if a.region == "all" else [a.region]):
        run(r, a.ncore)


if __name__ == "__main__":
    main()

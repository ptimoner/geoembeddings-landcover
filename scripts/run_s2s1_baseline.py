"""Conventional Sentinel-2/1 baseline models (RSASE-D round 2, Reviewer #2), on exactly the
points, spatial-block split and RF procedure of the embeddings.

For each region:
  - the TESSERA table and its spatial-block split are rebuilt as in run_uncertainty.py
    (same points, same train/test blocks), and the baseline raster
    (<Region>/s2s1_baseline/s2s1_<year>.tif, from run_s2s1_baseline_export.py, on the
    TESSERA grid) is sampled at the same points. As a check, the TESSERA raster is
    re-sampled at the same coordinates and must reproduce the TESSERA features exactly.
  - two-stage grid search with spatial-block CV on the training blocks
    (modeling.two_stage_grid_search, as in run_spatial_block_shared.py), refit on the
    training blocks, prediction of the test blocks.
  - block-bootstrap CI of the baseline, and paired block bootstrap of each embedding minus
    the baseline, on the test points shared with
    results/v2/bootstrap_ci_block/<region>/test_predictions.csv.

Output: results/v2/s2s1_baseline/<region>/

  python run_s2s1_baseline.py --region {bern,madrid,manaus,all} [--ncore 8]
"""
import argparse
import json

import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio

from geoembeddings import evaluate, modeling, splitting
from geoembeddings.config import DATA_ROOT, RESULTS_ROOT
from geoembeddings.regions import bern, madrid, manaus
from geoembeddings.shared_points import build_intersected_tables
from geoembeddings.uncertainty import block_bootstrap_ci, paired_block_bootstrap
from run_uncertainty import BLOCK_SIZE_M, _split_with_pid

REGIONS = {"bern": (bern, "Interlaken", 2020), "madrid": (madrid, "Madrid", 2018),
           "manaus": (manaus, "Manaus", 2021)}


def tessera_table(region_module):
    """The TESSERA calibration table exactly as run_uncertainty.py builds it."""
    if hasattr(region_module, "build_shared_calibration_table"):
        tables, _, _ = build_intersected_tables(region_module)
        return tables["tessera"]
    from geoembeddings import classes as cls_mod, sampling
    cfg = region_module.CONFIG
    table, cols = region_module.build_feature_table("tessera")
    table = cls_mod.apply_class_mapping(table, "raw_class", cls_mod.load_class_mapping(cfg.class_table), out_col="value")
    table = table[table["value"].notna()].reset_index(drop=True)
    table = sampling.drop_rare_classes(table, "value", min_count=cfg.rare_class_min_count,
                                       min_frac=cfg.rare_class_min_frac)
    if cfg.n_sample is not None:
        table = sampling.stratified_budget_sample(table, "raw_class", cfg.n_sample, cfg.random_state)
    return table, cols


def sample_at(raster_path, lon, lat):
    with rasterio.open(raster_path) as src:
        x, y = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True).transform(np.asarray(lon), np.asarray(lat))
        vals = np.array(list(src.sample(list(zip(x, y)))))
        names = [d or f"band_{i + 1}" for i, d in enumerate(src.descriptions)]
    return pd.DataFrame(vals, columns=names)


def run(region_name, ncore):
    region_module, folder, year = REGIONS[region_name]
    cfg = region_module.CONFIG
    out_dir = RESULTS_ROOT / "v2" / "s2s1_baseline" / region_name
    out_dir.mkdir(parents=True, exist_ok=True)

    table, tess_cols = tessera_table(region_module)
    check = sample_at(region_module.EMBEDDINGS["tessera"].raster_path, table["lon"], table["lat"])
    n_same = int((np.abs(check.to_numpy() - table[tess_cols].to_numpy()).max(axis=1) < 1e-4).sum())
    print(f"[{region_name}] {len(table)} points; TESSERA re-sampled at the same coordinates: "
          f"identical at {n_same} points")
    if region_name != "madrid":
        # Bern/Manaus features are sampled from the TESSERA raster itself: the baseline must
        # read exactly the same pixels. Madrid's TESSERA features (tessera.csv) were extracted
        # at the LUCAS GPS position from the original TESSERA tiles, whose grid differs from
        # the merged raster by up to about one pixel; there every feature set is sampled at
        # the GPS position on its own grid.
        assert n_same == len(table), "baseline would not be sampled at the embedding pixels"

    base = sample_at(DATA_ROOT / folder / "s2s1_baseline" / f"s2s1_{year}.tif", table["lon"], table["lat"])
    base_cols = list(base.columns)
    X = base.set_index(table.index)
    X_train, X_test, y_train, y_test, pid_train, pid_test, block_test = _split_with_pid(
        X, table["value"], table["point_id"], table["lon"], table["lat"], "spatial_block", cfg)
    groups_train = splitting.make_spatial_blocks(table.loc[X_train.index, "lon"], table.loc[X_train.index, "lat"],
                                                 cfg.metric_epsg, BLOCK_SIZE_M).reset_index(drop=True)

    ok_tr, ok_te = ~(X_train == 0).all(axis=1).to_numpy(), ~(X_test == 0).all(axis=1).to_numpy()
    print(f"[{region_name}] baseline nodata: {int((~ok_tr).sum())} train, {int((~ok_te).sum())} test points dropped")
    X_train, y_train, groups_train = X_train[ok_tr], y_train[ok_tr], groups_train[ok_tr]
    X_test, y_test = X_test[ok_te], y_test[ok_te]
    pid_test, block_test = pid_test.reset_index(drop=True)[ok_te], block_test[ok_te]

    print(f"[{region_name}] tuning (train={len(X_train)}, test={len(X_test)}, {len(base_cols)} features)...")
    best_rf, p1, p2 = modeling.two_stage_grid_search(X_train, y_train, groups=groups_train.to_numpy(),
                                                     n_jobs=ncore, random_state=cfg.random_state)
    evaluate.save_params(p1, out_dir / "best_hyperparameters_stage1.txt", "Stage 1 best parameters")
    evaluate.save_params(p2, out_dir / "best_hyperparameters_stage2.txt", "Stage 2 best hyperparameters")
    print(evaluate.evaluate_and_save(best_rf, X_test, y_test, out_dir / "classification_report.txt"))

    pred = pd.DataFrame({"point_id": pid_test.to_numpy(), "block_id": block_test.to_numpy(),
                         "y_true": y_test.to_numpy(), "pred_s2s1": best_rf.predict(X_test)})
    pred.to_csv(out_dir / "test_predictions.csv", index=False)

    res = {"block_bootstrap": block_bootstrap_ci(pred.y_true, pred.pred_s2s1, pred.block_id)}
    emb = pd.read_csv(RESULTS_ROOT / "v2" / "bootstrap_ci_block" / region_name / "test_predictions.csv")
    pred["point_id"], emb["point_id"] = pred.point_id.astype(str), emb.point_id.astype(str)
    m = emb.merge(pred[["point_id", "pred_s2s1"]], on="point_id", how="inner")
    print(f"[{region_name}] paired points with the embeddings: {len(m)} / {len(emb)}")
    for e in ("tessera", "alphaearth"):
        res[f"{e}_minus_s2s1"] = paired_block_bootstrap(m.y_true, m[f"pred_{e}"], m.pred_s2s1, m.block_id)
    with open(out_dir / "results.json", "w") as f:
        json.dump(res, f, indent=2, default=str)

    s = res["block_bootstrap"]
    lines = [f"S2/S1 baseline - {region_name} ({year})", "",
             f"F1-macro {s['f1_macro']:.3f} [{s['f1_macro_ci'][0]:.3f}-{s['f1_macro_ci'][1]:.3f}], "
             f"OA {s['accuracy']:.3f} [{s['accuracy_ci'][0]:.3f}-{s['accuracy_ci'][1]:.3f}] "
             f"({s['n_test']} test points, {s['n_blocks']} blocks)", ""]
    for e in ("tessera", "alphaearth"):
        d = res[f"{e}_minus_s2s1"]
        lines.append(f"{e} - baseline ({d['n_points']} paired points): "
                     f"dF1 {d['diff_f1_macro']:+.3f} [{d['diff_f1_macro_ci'][0]:+.3f}, {d['diff_f1_macro_ci'][1]:+.3f}] "
                     f"p={d['p_f1_macro']:.3f}; dOA {d['diff_accuracy']:+.3f} "
                     f"[{d['diff_accuracy_ci'][0]:+.3f}, {d['diff_accuracy_ci'][1]:+.3f}] p={d['p_accuracy']:.3f}")
    report = "\n".join(lines) + "\n"
    print(report)
    (out_dir / "report.txt").write_text(report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", choices=list(REGIONS) + ["all"], default="all")
    parser.add_argument("--ncore", type=int, default=8)
    args = parser.parse_args()
    for r in (list(REGIONS) if args.region == "all" else [args.region]):
        run(r, args.ncore)


if __name__ == "__main__":
    main()

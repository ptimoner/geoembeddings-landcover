"""Bootstrap CIs + a paired TESSERA-vs-AlphaEarth significance test, per region.

Reuses each region's already-found best hyperparameters rather than re-running the grid
search: rebuilds the identical calibration table + train/test split, refits once on the
train split only (the saved production model is fit on train+test combined, so it has no
genuinely held-out data), and bootstraps the held-out test predictions.

Two sources, controlled by --source:
  v1            (default) random-split baseline - results/v1/<region>/<embedding>/
                -> results/v2/bootstrap_ci/<region>/
  spatial_block spatial-block CV results         - results/v2/spatial_block/<region>/<embedding>/
                -> results/v2/bootstrap_ci_spatial_block/<region>/
Both are worth having: v1-sourced CIs describe uncertainty in the published Table 3
numbers; spatial_block-sourced CIs (and the paired test) speak directly to whether
TESSERA-vs-AlphaEarth comparability holds up under the more rigorous,
autocorrelation-aware validation the reviewer asked for.

Shared-point regions: build_feature_table() filters (Bern/Manaus: budget-samples too)
independently per embedding, and each region's two rasters have slightly different
bounding boxes (different CRS - a rectangle in one isn't a rectangle in the other after
reprojection). That's enough for the positional `.sample()`/StratifiedGroupKFold split to
draw poorly-overlapping test sets per embedding, worst under spatial_block (observed
paired coverage: Bern 21/4000 (0.5%) random-split; Manaus 341/1999 (17%) spatial-block).
Any region exposing `build_shared_calibration_table()`/`extract_features()` (currently
bern, manaus) is routed through the shared-point path instead, which intersects both
rasters' bounding boxes and samples once so both embeddings score identical
points/blocks. Madrid doesn't need this (joins on a fixed POINT_ID, so its point set is
embedding-independent by construction).
"""
import argparse
import json

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from geoembeddings import classes as cls_mod
from geoembeddings import sampling
from geoembeddings import splitting
from geoembeddings.config import RESULTS_ROOT
from geoembeddings.regions import bern, madrid, manaus
from geoembeddings.shared_points import build_intersected_tables
from geoembeddings.uncertainty import (block_bootstrap_ci, bootstrap_ci, format_block_report, format_report,
                                       mcnemar_test, paired_block_bootstrap, refit_test_model)

REGIONS = {"bern": bern, "madrid": madrid, "manaus": manaus}
BLOCK_SIZE_M = 2000


def _split_with_pid(X, y, pid, lon, lat, strategy, cfg):
    """Random or spatial-block split, splitting `pid` consistently alongside X/y so the
    resulting test set can be paired against another embedding's by point_id. Also returns
    the spatial block of each test point (None for the random split), for the block bootstrap.
    """
    if strategy == "random":
        return (*train_test_split(X, y, pid, test_size=0.2, random_state=cfg.random_state, stratify=y), None)

    block_id = splitting.make_spatial_blocks(lon, lat, cfg.metric_epsg, BLOCK_SIZE_M)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cfg.random_state)
    train_idx, test_idx = next(cv.split(X, y, groups=block_id))
    return (
        X.iloc[train_idx], X.iloc[test_idx],
        y.iloc[train_idx], y.iloc[test_idx],
        pid.iloc[train_idx], pid.iloc[test_idx],
        block_id.iloc[test_idx].reset_index(drop=True),
    )


def build_shared_splits(region_module, hyperparam_root, strategy):
    """Even with an identical shared *candidate* table, `extract_features` drops
    all-zero/nodata rows independently per embedding (each raster has its own real
    nodata gaps) - typically a ~1-point difference. That's enough to make
    StratifiedGroupKFold's block-to-fold assignment diverge substantially between
    embeddings: observed paired-test coverage was still only 341/1999 (17%) for Manaus
    even after fixing the candidate-pool sharing (99.99% candidate overlap). Fix (in
    shared_points.build_intersected_tables, also used by run_spatial_block_shared.py so
    the two scripts' splits can't diverge): extract both embeddings' tables first,
    intersect on point_id (drop any point that's nodata in *either* embedding), then
    split *once* on that common point set so both embeddings get an identical
    block_id/groups/y sequence into StratifiedGroupKFold - which is what the split
    actually depends on, not the embedding-specific X content.
    """
    cfg = region_module.CONFIG
    tables, n_shared, n_common = build_intersected_tables(region_module)
    print(f"  points valid (non-nodata) in every embedding: {n_common} / {n_shared}")

    splits = {}
    for embedding_name, (table, band_cols) in tables.items():
        X, y, pid = table[band_cols], table["value"], table["point_id"]
        lon, lat = table["lon"], table["lat"]
        X_train, X_test, y_train, y_test, pid_train, pid_test, block_test = _split_with_pid(
            X, y, pid, lon, lat, strategy, cfg
        )

        results_dir = hyperparam_root / cfg.name / embedding_name
        print(f"  [{embedding_name}] refitting on train split only (test={len(X_test)})...")
        model = refit_test_model(results_dir, X_train, y_train, random_state=cfg.random_state, n_jobs=2)
        y_pred = model.predict(X_test)
        splits[embedding_name] = {
            "y_test": y_test.reset_index(drop=True),
            "y_pred": pd.Series(y_pred),
            "point_id": pid_test.reset_index(drop=True),
            "block_id": block_test,
        }
    return splits


def build_split(region_module, embedding_name, hyperparam_root, strategy):
    cfg = region_module.CONFIG
    print(f"  [{embedding_name}] building calibration table...")
    table, feature_cols = region_module.build_feature_table(embedding_name)

    mapping = cls_mod.load_class_mapping(cfg.class_table)
    table = cls_mod.apply_class_mapping(table, "raw_class", mapping, out_col="value")
    table = table[table["value"].notna()].reset_index(drop=True)
    table = sampling.drop_rare_classes(
        table, "value", min_count=cfg.rare_class_min_count, min_frac=cfg.rare_class_min_frac
    )
    if cfg.n_sample is not None:
        table = sampling.stratified_budget_sample(table, "raw_class", cfg.n_sample, cfg.random_state)

    X, y, pid = table[feature_cols], table["value"], table["point_id"]
    lon, lat = table["lon"], table["lat"]
    X_train, X_test, y_train, y_test, pid_train, pid_test, block_test = _split_with_pid(
        X, y, pid, lon, lat, strategy, cfg
    )

    results_dir = hyperparam_root / cfg.name / embedding_name
    print(f"  [{embedding_name}] refitting on train split only (test={len(X_test)})...")
    model = refit_test_model(results_dir, X_train, y_train, random_state=cfg.random_state, n_jobs=2)
    y_pred = model.predict(X_test)

    return {
        "y_test": y_test.reset_index(drop=True),
        "y_pred": pd.Series(y_pred),
        "point_id": pid_test.reset_index(drop=True),
        "block_id": block_test,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", choices=list(REGIONS) + ["all"], default="all")
    parser.add_argument("--source", choices=["v1", "spatial_block"], default="spatial_block",
                         help="spatial_block = models of the article (default); v1 = earlier random-split models")
    parser.add_argument("--bootstrap", choices=["point", "block"], default="block",
                         help="block (default, article) = resample whole 2 km blocks, with a paired block "
                              "bootstrap test; point = resample individual points, with McNemar's test")
    args = parser.parse_args()
    if args.bootstrap == "block" and args.source != "spatial_block":
        parser.error("--bootstrap block requires --source spatial_block")
    regions_to_run = list(REGIONS) if args.region == "all" else [args.region]
    strategy = "random" if args.source == "v1" else "spatial_block"

    hyperparam_root = RESULTS_ROOT / ("v1" if args.source == "v1" else "v2/spatial_block")
    out_root = RESULTS_ROOT / "v2" / ("bootstrap_ci" if args.source == "v1" else
                                      "bootstrap_ci_block" if args.bootstrap == "block" else "bootstrap_ci_spatial_block")
    out_root.mkdir(parents=True, exist_ok=True)

    summary = {}
    for region_name in regions_to_run:
        region_module = REGIONS[region_name]
        print(f"=== {region_name} ({args.source}) ===")
        if hasattr(region_module, "build_shared_calibration_table"):
            splits = build_shared_splits(region_module, hyperparam_root, strategy)
        else:
            splits = {
                embedding: build_split(region_module, embedding, hyperparam_root, strategy)
                for embedding in ("tessera", "alphaearth")
            }

        if args.bootstrap == "block":
            out_dir = out_root / region_name
            out_dir.mkdir(parents=True, exist_ok=True)
            t, a = splits["tessera"], splits["alphaearth"]
            pred = pd.DataFrame({"point_id": t["point_id"], "block_id": t["block_id"], "y_true": t["y_test"],
                                 "pred_tessera": t["y_pred"]}).merge(
                pd.DataFrame({"point_id": a["point_id"], "block_id_a": a["block_id"], "y_true_a": a["y_test"],
                              "pred_alphaearth": a["y_pred"]}), on="point_id", how="inner")
            assert (pred.y_true == pred.y_true_a).all() and (pred.block_id == pred.block_id_a).all()
            pred = pred.drop(columns=["y_true_a", "block_id_a"])
            pred.to_csv(out_dir / "test_predictions.csv", index=False)  # reused for the Sentinel baseline
            block_results = {e: block_bootstrap_ci(s["y_test"], s["y_pred"], s["block_id"]) for e, s in splits.items()}
            paired_result = paired_block_bootstrap(pred.y_true, pred.pred_tessera, pred.pred_alphaearth, pred.block_id)
            report = format_block_report(region_name, block_results, paired_result)
            report += (f"\nPaired coverage: {len(pred)} shared points out of {len(t['y_test'])} (tessera) / "
                       f"{len(a['y_test'])} (alphaearth) test points.\n")
            print(report)
            (out_dir / "report.txt").write_text(report)
            with open(out_dir / "results.json", "w") as f:
                json.dump({"block_bootstrap": block_results, "paired_block_bootstrap": paired_result},
                          f, indent=2, default=str)
            summary[region_name] = {"block_bootstrap": block_results, "paired": paired_result}
            continue

        bootstrap_results = {
            embedding: bootstrap_ci(s["y_test"], s["y_pred"]) for embedding, s in splits.items()
        }

        t, a = splits["tessera"], splits["alphaearth"]
        df_t = pd.DataFrame({"point_id": t["point_id"], "y_true": t["y_test"], "y_pred_t": t["y_pred"]})
        df_a = pd.DataFrame({"point_id": a["point_id"], "y_true_a": a["y_test"], "y_pred_a": a["y_pred"]})
        paired = df_t.merge(df_a, on="point_id", how="inner")
        mismatched = int((paired["y_true"] != paired["y_true_a"]).sum())
        if mismatched:
            print(f"  WARNING: {mismatched} paired points have a different y_true between "
                  f"embeddings (unexpected) - dropping them from the paired test")
            paired = paired[paired["y_true"] == paired["y_true_a"]]

        print(f"  paired test points: {len(paired)} "
              f"(tessera_test={len(t['y_test'])}, alphaearth_test={len(a['y_test'])})")

        mcnemar_result = mcnemar_test(paired["y_true"], paired["y_pred_t"], paired["y_pred_a"])

        report = format_report(region_name, bootstrap_results, mcnemar_result)
        report += (f"\nPaired-test coverage: {len(paired)} shared points out of "
                    f"{len(t['y_test'])} (tessera) / {len(a['y_test'])} (alphaearth) "
                    f"test points.\n")
        print(report)

        out_dir = out_root / region_name
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.txt").write_text(report)
        with open(out_dir / "results.json", "w") as f:
            json.dump(
                {"bootstrap": bootstrap_results, "mcnemar": mcnemar_result, "n_paired_points": len(paired)},
                f, indent=2, default=str,
            )

        summary[region_name] = {"bootstrap": bootstrap_results, "mcnemar": mcnemar_result}

    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()

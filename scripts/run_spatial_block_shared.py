"""Spatial-block validation rebuilt on a SHARED point set (both embeddings score
identical points) for regions where independent per-embedding filtering causes a
comparability problem - currently Bern and Manaus (both have per-embedding raster-bbox
filtering; Madrid doesn't, since it joins on a fixed POINT_ID, so it's unaffected).

Why: the original spatial-block runs (like the v1 baseline) filtered independently per
embedding. Each region's two rasters have slightly different bounding boxes (different
CRS - a rectangle in one isn't a rectangle in the other after reprojection), which
StratifiedGroupKFold's block-based fold assignment turns out to be quite sensitive to
(a boundary block shifting membership drags many points with it) - observed paired-test
coverage: Bern 21/4000 (0.5%), Manaus 341/1999 (17%) under the original per-embedding
sampling. `<region>.build_shared_calibration_table()` fixes the candidate-pool part of
this; `shared_points.build_intersected_tables()` additionally intersects on point_id
*after* each embedding's own nodata drop (a ~1-point difference was still enough to
diverge StratifiedGroupKFold's block assignment - see that module's docstring), and is
also what run_uncertainty.py's bootstrap CI / paired-test script uses, so this script's
Table 3 numbers and the CI/McNemar numbers are guaranteed to come from the same test set.

Output: results/v2/spatial_block/<region>/<embedding>/ (overwrites the previous
per-embedding-sampled spatial-block results for that region).

Usage: python run_spatial_block_shared.py --region {bern,manaus}
"""
import argparse

import joblib

from geoembeddings import evaluate
from geoembeddings import modeling
from geoembeddings import splitting
from geoembeddings.config import RESULTS_ROOT
from geoembeddings.regions import bern, manaus
from geoembeddings.shared_points import build_intersected_tables

REGIONS = {"bern": bern, "manaus": manaus}
NCORE = 2
BLOCK_SIZE_M = 2000


def run(region_module):
    cfg = region_module.CONFIG
    out_root = RESULTS_ROOT / "v2" / "spatial_block" / cfg.name

    print(f"[{cfg.name}] building shared (both-rasters-intersected, point_id-intersected) "
          f"calibration table...")
    tables, n_shared, n_common = build_intersected_tables(region_module)
    print(f"[{cfg.name}] points valid (non-nodata) in every embedding: {n_common} / {n_shared}")

    for embedding_name in region_module.EMBEDDINGS:
        out_dir = out_root / embedding_name
        out_dir.mkdir(parents=True, exist_ok=True)

        table, band_cols = tables[embedding_name]
        print(f"[{cfg.name}/{embedding_name}] {len(table)} observations, {len(band_cols)} features")

        X = table[band_cols]
        y = table["value"]
        X_train, X_test, y_train, y_test, groups_train = splitting.spatial_block_split(
            X, y, table["lon"], table["lat"], cfg.metric_epsg, BLOCK_SIZE_M,
            random_state=cfg.random_state,
        )

        print(f"[{cfg.name}/{embedding_name}] tuning (train={len(X_train)}, test={len(X_test)}, "
              f"cv=spatial_block)...")
        best_rf, stage1_params, stage2_params = modeling.two_stage_grid_search(
            X_train, y_train, groups=groups_train, n_jobs=NCORE, random_state=cfg.random_state
        )
        evaluate.save_params(stage1_params, out_dir / "best_hyperparameters_stage1.txt",
                              "Stage 1 best parameters")
        evaluate.save_params(stage2_params, out_dir / "best_hyperparameters_stage2.txt",
                              "Stage 2 best hyperparameters")

        report = evaluate.evaluate_and_save(best_rf, X_test, y_test, out_dir / "classification_report.txt")
        print(report)

        print(f"[{cfg.name}/{embedding_name}] refitting final model on all {len(table)} "
              f"shared-sample observations...")
        final_model = modeling.refit_final_model(best_rf, X, y, n_jobs=NCORE)
        joblib.dump(final_model, out_dir / "best_model.pkl")

        note = (
            "Shared-sample note\n===================\n\n"
            f"This run uses {cfg.name}.build_shared_calibration_table() (both rasters' "
            "bounding boxes intersected before any embedding-specific step) AND "
            "shared_points.build_intersected_tables() (point_id intersected across "
            "embeddings after each one's own nodata drop) instead of independently "
            "filtering per embedding, so TESSERA and AlphaEarth are evaluated on "
            "identical points/blocks. This is the same intersected point set "
            "run_uncertainty.py uses for the bootstrap CI / paired McNemar test, so those "
            "numbers and this classification_report.txt are directly consistent. It "
            "replaces an earlier run that did not have this property (see README.md).\n"
        )
        (out_dir / "SHARED_SAMPLE_NOTE.txt").write_text(note)

    print(f"[{cfg.name}] spatial-block (shared-sample) run complete for both embeddings.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", choices=list(REGIONS), required=True)
    args = parser.parse_args()
    run(REGIONS[args.region])


if __name__ == "__main__":
    main()

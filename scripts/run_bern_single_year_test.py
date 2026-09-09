"""Actually runs the comparison the paper's Methods section claims but never reports
(RSASE-D Major #5): "representative sampling across multiple years was found to improve
model performance compared to using non-exhaustive data from a single year."

This is a DIFFERENT test from run_bern_temporal.py (which compares multi-year-vs-2020
against 2020/2021-year-matched - a temporal-*alignment* question). This one isolates
sample *exhaustiveness*: GEOSTAT reference restricted to FJ==2020 only (a single rotating-
panel year, "non-exhaustive") vs. the current default (FJ 2013-2020, "representative
multi-year"), both matched to the same 2020 AlphaEarth embedding, same 20,000-point
budget, same spatial-block CV - so the only thing that differs is how many distinct
survey years the reference points are drawn from.

Reports full per-class breakdown, not just aggregate OA/F1, since rare classes are the
most likely to be starved by single-year (rotating-panel) sampling even if common classes
look fine in aggregate.

Output: results/v2/single_year_sensitivity/bern/alphaearth/
"""
import joblib
import pandas as pd

from geoembeddings import classes as cls_mod
from geoembeddings import evaluate
from geoembeddings import modeling
from geoembeddings import raster_utils as ru
from geoembeddings import sampling
from geoembeddings import splitting
from geoembeddings.config import RESULTS_ROOT
from geoembeddings.regions import bern

NCORE = 2
BLOCK_SIZE_M = 2000
EMBEDDING_NAME = "alphaearth"


def main():
    cfg = bern.CONFIG
    embedding = bern.EMBEDDINGS[EMBEDDING_NAME]
    out_dir = RESULTS_ROOT / "v2" / "single_year_sensitivity" / "bern" / EMBEDDING_NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading GEOSTAT reference, restricting to FJ == 2020 only...")
    ref = bern._load_reference().rename(columns={bern.RAW_CLASS_COL: "raw_class"})
    ref = ref[ref["FJ"] == 2020].reset_index(drop=True)
    print(f"  FJ==2020 candidate points (nationwide): {len(ref)}")

    df_in = ru.filter_points_in_raster(ref, "lon", "lat", embedding.raster_path)
    samples, band_cols = ru.sample_raster_at_points(embedding.raster_path, df_in["lon"], df_in["lat"])
    features = pd.DataFrame(samples, columns=band_cols, index=df_in.index)
    table = pd.concat([df_in[["point_id", "raw_class", "FJ", "lon", "lat"]], features], axis=1)
    table = table[~(features == 0).all(axis=1)].reset_index(drop=True)
    print(f"  after raster-sampling/nodata filtering: {len(table)}")

    mapping = cls_mod.load_class_mapping(cfg.class_table)
    table = cls_mod.apply_class_mapping(table, "raw_class", mapping, out_col="value")
    table = table[table["value"].notna()].reset_index(drop=True)
    table = sampling.drop_rare_classes(table, "value", min_count=cfg.rare_class_min_count)
    table = sampling.stratified_budget_sample(table, "raw_class", cfg.n_sample, cfg.random_state)
    print(f"Final table (single-year-2020, budget-sampled to {cfg.n_sample}): {len(table)} points")
    print(f"Class distribution:\n{table['value'].value_counts().sort_index()}")

    X = table[band_cols]
    y = table["value"]
    X_train, X_test, y_train, y_test, groups_train = splitting.spatial_block_split(
        X, y, table["lon"], table["lat"], cfg.metric_epsg, BLOCK_SIZE_M, random_state=cfg.random_state
    )

    print(f"Tuning (train={len(X_train)}, test={len(X_test)}, cv=spatial_block, FJ=2020 only)...")
    best_rf, stage1_params, stage2_params = modeling.two_stage_grid_search(
        X_train, y_train, groups=groups_train, n_jobs=NCORE, random_state=cfg.random_state
    )
    evaluate.save_params(stage1_params, out_dir / "best_hyperparameters_stage1.txt", "Stage 1 best parameters")
    evaluate.save_params(stage2_params, out_dir / "best_hyperparameters_stage2.txt", "Stage 2 best hyperparameters")

    report = evaluate.evaluate_and_save(best_rf, X_test, y_test, out_dir / "classification_report.txt")
    print(report)

    print("Refitting final model on all observations...")
    final_model = modeling.refit_final_model(best_rf, X, y, n_jobs=NCORE)
    joblib.dump(final_model, out_dir / "best_model.pkl")

    baseline_path = RESULTS_ROOT / "v2" / "spatial_block" / "bern" / "alphaearth" / "classification_report.txt"
    note = (
        "Single-year (FJ==2020 only) vs multi-year (FJ 2013-2020, current default) "
        "sensitivity test note\n"
        "======================================================================\n\n"
        f"This run (single-year, FJ==2020 only, n={len(table)} after budget sampling): "
        "see classification_report.txt in this folder.\n"
        f"Current default (multi-year 2013-2020, same budget/embedding/CV): see {baseline_path}\n\n"
        "Tests the paper's specific claim (Methods 2.4.1): 'representative sampling across "
        "multiple years was found to improve model performance compared to using "
        "non-exhaustive data from a single year.' Compare per-class F1/support here, not "
        "just aggregate OA/macro-F1 - rare classes are most likely to be affected by "
        "single-year rotating-panel sampling even if aggregate metrics look similar.\n"
    )
    (out_dir / "COMPARISON.txt").write_text(note)
    print(note)


if __name__ == "__main__":
    main()

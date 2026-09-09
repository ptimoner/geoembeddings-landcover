"""Bern temporal-mismatch test (ANALYSIS_ACTION_PLAN.md item 7 / RSASE-D Major #5).

The baseline Bern model matches reference data spanning 2013-2020 against a single 2020
embedding snapshot. This script instead restricts to the two GEOSTAT survey years for
which we actually have a matching AlphaEarth embedding (2020 and 2021 - Interlaken has
both EE_exports/ and EE_exports_2021/), sampling each reference point against its OWN
year's embedding raster, then runs the identical modelling pipeline. Comparing this
report against results/v1/bern/alphaearth/classification_report.txt is the reviewer-
requested evidence for how much the temporal mismatch matters.

AlphaEarth only, since TESSERA embeddings aren't available pre-2018/for 2021 the same
way here - this mirrors the manuscript's own reasoning for using a single embedding year
in the baseline (consistent feature space).

Output: results/v2/bern_temporal/alphaearth/
"""
import joblib
import pandas as pd

from geoembeddings import classes as cls_mod
from geoembeddings import evaluate
from geoembeddings import modeling
from geoembeddings import raster_utils as ru
from geoembeddings import sampling
from geoembeddings import splitting
from geoembeddings.config import DATA_ROOT, RESULTS_ROOT
from geoembeddings.regions import bern

YEAR_RASTERS = {
    2020: DATA_ROOT / "Interlaken" / "EE_exports" / "embedding_2020_merged.tif",
    2021: DATA_ROOT / "Interlaken" / "EE_exports_2021" / "embedding_2021_merged.tif",
}
N_SAMPLE = bern.CONFIG.n_sample  # 20,000 - same budget as the baseline, for a fair comparison
NCORE = 2


def build_year_matched_table():
    ref = bern._load_reference().rename(columns={bern.RAW_CLASS_COL: "raw_class"})
    ref = ref[ref["FJ"].isin(YEAR_RASTERS)].reset_index(drop=True)
    print(f"GEOSTAT points with FJ in {sorted(YEAR_RASTERS)}: {len(ref)}")

    parts = []
    band_cols = None
    for year, raster_path in YEAR_RASTERS.items():
        sub = ref[ref["FJ"] == year]
        print(f"  year {year}: {len(sub)} candidate points")
        sub_in = ru.filter_points_in_raster(sub, "lon", "lat", raster_path)
        samples, band_cols = ru.sample_raster_at_points(raster_path, sub_in["lon"], sub_in["lat"])
        features = pd.DataFrame(samples, columns=band_cols, index=sub_in.index)
        part = pd.concat([sub_in[["point_id", "raw_class", "FJ", "lon", "lat"]], features], axis=1)
        part = part[~(features == 0).all(axis=1)].reset_index(drop=True)
        print(f"  year {year}: {len(part)} points after raster-sampling/nodata filtering")
        parts.append(part)

    table = pd.concat(parts, ignore_index=True)
    return table, band_cols


def main():
    out_dir = RESULTS_ROOT / "v2" / "bern_temporal" / "alphaearth"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Building year-matched calibration table...")
    table, feature_cols = build_year_matched_table()

    mapping = cls_mod.load_class_mapping(bern.CONFIG.class_table)
    table = cls_mod.apply_class_mapping(table, "raw_class", mapping, out_col="value")
    table = table[table["value"].notna()].reset_index(drop=True)
    table = sampling.drop_rare_classes(table, "value", min_count=bern.CONFIG.rare_class_min_count)
    table = sampling.stratified_budget_sample(table, "raw_class", N_SAMPLE, bern.CONFIG.random_state)
    print(f"Final table: {len(table)} observations, {len(feature_cols)} features, "
          f"year distribution: {table['FJ'].value_counts().to_dict()}")

    X = table[feature_cols]
    y = table["value"]
    X_train, X_test, y_train, y_test, groups_train = splitting.random_split(
        X, y, random_state=bern.CONFIG.random_state
    )

    print(f"Tuning (train={len(X_train)}, test={len(X_test)})...")
    best_rf, stage1_params, stage2_params = modeling.two_stage_grid_search(
        X_train, y_train, groups=groups_train, n_jobs=NCORE, random_state=bern.CONFIG.random_state
    )
    evaluate.save_params(stage1_params, out_dir / "best_hyperparameters_stage1.txt", "Stage 1 best parameters")
    evaluate.save_params(stage2_params, out_dir / "best_hyperparameters_stage2.txt", "Stage 2 best hyperparameters")

    report = evaluate.evaluate_and_save(best_rf, X_test, y_test, out_dir / "classification_report.txt")
    print(report)

    print("Refitting final model on all observations...")
    final_model = modeling.refit_final_model(best_rf, X, y, n_jobs=NCORE)
    joblib.dump(final_model, out_dir / "best_model.pkl")

    (out_dir / "year_distribution.txt").write_text(
        "GEOSTAT survey-year distribution in the final (post rare-class-removal, "
        "post budget-sample) calibration table:\n\n" + table["FJ"].value_counts().to_string()
    )

    baseline_report_path = RESULTS_ROOT / "v1" / "bern" / "alphaearth" / "classification_report.txt"
    comparison = (
        "Comparison note\n================\n\n"
        f"This run (year-matched, FJ in {sorted(YEAR_RASTERS)}, AlphaEarth 2020/2021): "
        f"see classification_report.txt in this folder.\n"
        f"Baseline (all years 2013-2020 matched to a single 2020 AlphaEarth embedding): "
        f"see {baseline_report_path}\n"
    )
    (out_dir / "COMPARISON.txt").write_text(comparison)
    print(comparison)


if __name__ == "__main__":
    main()

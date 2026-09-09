"""ANALYSIS_ACTION_PLAN.md item 6 / RSASE-D Major #6 sensitivity test: how much do Manaus
results shift if ESA WorldCover's Grassland class is assigned to Natural Vegetation
instead of Cultivated Vegetation - i.e. treated the same way Bern and Madrid treat it by
default, rather than the Manaus-specific reassignment the paper currently uses (rationale:
grassland in Manaus is predominantly pasture/deforestation-driven, not natural).

Full grid search + spatial-block CV (matching how the actual spatial-block results were
produced, not a shortcut reuse of existing hyperparameters), on the same shared-sample
methodology as run_spatial_block_shared.py, so this is directly comparable to the current
results/v2/spatial_block/manaus/ numbers.

Output: results/v2/grassland_sensitivity/manaus/<embedding>/ (separate from, does not
overwrite, results/v2/spatial_block/manaus/)
"""
import joblib

from geoembeddings import evaluate
from geoembeddings import modeling
from geoembeddings import splitting
from geoembeddings.config import LC_CLASSES_DIR, RESULTS_ROOT
from geoembeddings.regions import manaus

ALT_CLASS_TABLE = LC_CLASSES_DIR / "CLASSES_ESA_ALT_GRASSLAND_NATURAL.csv"
NCORE = 2
BLOCK_SIZE_M = 2000


def main():
    cfg = manaus.CONFIG
    out_root = RESULTS_ROOT / "v2" / "grassland_sensitivity" / "manaus"

    print("Building shared calibration table with grassland -> Natural Vegetation...")
    shared_table = manaus.build_shared_calibration_table(class_table=ALT_CLASS_TABLE)
    print(f"Shared table: {len(shared_table)} points, "
          f"class distribution:\n{shared_table['value'].value_counts()}")

    for embedding_name in manaus.EMBEDDINGS:
        out_dir = out_root / embedding_name
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"[{embedding_name}] sampling raster at the {len(shared_table)} shared points...")
        table, band_cols = manaus.extract_features(embedding_name, shared_table)
        print(f"[{embedding_name}] {len(table)} observations, {len(band_cols)} features")

        X = table[band_cols]
        y = table["value"]
        X_train, X_test, y_train, y_test, groups_train = splitting.spatial_block_split(
            X, y, table["lon"], table["lat"], cfg.metric_epsg, BLOCK_SIZE_M,
            random_state=cfg.random_state,
        )

        print(f"[{embedding_name}] tuning (train={len(X_train)}, test={len(X_test)}, "
              f"cv=spatial_block, grassland->Natural)...")
        best_rf, stage1_params, stage2_params = modeling.two_stage_grid_search(
            X_train, y_train, groups=groups_train, n_jobs=NCORE, random_state=cfg.random_state
        )
        evaluate.save_params(stage1_params, out_dir / "best_hyperparameters_stage1.txt",
                              "Stage 1 best parameters")
        evaluate.save_params(stage2_params, out_dir / "best_hyperparameters_stage2.txt",
                              "Stage 2 best hyperparameters")

        report = evaluate.evaluate_and_save(best_rf, X_test, y_test, out_dir / "classification_report.txt")
        print(report)

        print(f"[{embedding_name}] refitting final model on all {len(table)} observations...")
        final_model = modeling.refit_final_model(best_rf, X, y, n_jobs=NCORE)
        joblib.dump(final_model, out_dir / "best_model.pkl")

        note = (
            "Grassland sensitivity-test note\n================================\n\n"
            "Grassland (ESA WorldCover code 30) mapped to Natural Vegetation (matching "
            "Bern/Madrid's default) instead of Cultivated Vegetation (the paper's current "
            "Manaus-specific reassignment). Same shared-sample spatial-block methodology as "
            "results/v2/spatial_block/manaus/ - compare against that directly to see how much "
            "the reassignment decision changes results.\n"
        )
        (out_dir / "NOTE.txt").write_text(note)

    print("Manaus grassland sensitivity test complete for both embeddings.")


if __name__ == "__main__":
    main()

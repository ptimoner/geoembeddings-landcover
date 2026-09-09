import joblib

from . import classes as cls_mod
from . import evaluate
from . import modeling
from . import raster_utils as ru
from . import sampling
from . import splitting
from .config import RESULTS_ROOT
from .regions import bern, madrid, manaus

REGIONS = {"bern": bern, "madrid": madrid, "manaus": manaus}


def run(region_name, embedding_name, cv_strategy="random", ncore=2,
        block_size_m=2000, predict=True, output_root=RESULTS_ROOT):
    """Reproduce one region x embedding model: build the calibration table, tune and
    evaluate a two-stage Random Forest, refit it on the full calibration set, and
    (optionally) predict the full embedding raster.
    """
    region = REGIONS[region_name]
    cfg = region.CONFIG
    embedding = cfg.embeddings[embedding_name]
    out_dir = output_root / region_name / embedding_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{region_name}/{embedding_name}] building calibration table...")
    table, feature_cols = region.build_feature_table(embedding_name)

    mapping = cls_mod.load_class_mapping(cfg.class_table)
    table = cls_mod.apply_class_mapping(table, "raw_class", mapping, out_col="value")
    table = table[table["value"].notna()].reset_index(drop=True)

    table = sampling.drop_rare_classes(
        table, "value", min_count=cfg.rare_class_min_count, min_frac=cfg.rare_class_min_frac
    )
    if cfg.n_sample is not None:
        table = sampling.stratified_budget_sample(table, "raw_class", cfg.n_sample, cfg.random_state)

    print(f"[{region_name}/{embedding_name}] {len(table)} observations, {len(feature_cols)} features")

    X = table[feature_cols]
    y = table["value"]

    if cv_strategy == "spatial_block":
        X_train, X_test, y_train, y_test, groups_train = splitting.spatial_block_split(
            X, y, table["lon"], table["lat"], cfg.metric_epsg, block_size_m,
            random_state=cfg.random_state,
        )
    else:
        X_train, X_test, y_train, y_test, groups_train = splitting.random_split(
            X, y, random_state=cfg.random_state
        )

    print(f"[{region_name}/{embedding_name}] tuning (train={len(X_train)}, test={len(X_test)}, "
          f"cv={cv_strategy})...")
    best_rf, stage1_params, stage2_params = modeling.two_stage_grid_search(
        X_train, y_train, groups=groups_train, n_jobs=ncore, random_state=cfg.random_state
    )
    evaluate.save_params(stage1_params, out_dir / "best_hyperparameters_stage1.txt",
                          "Stage 1 best parameters")
    evaluate.save_params(stage2_params, out_dir / "best_hyperparameters_stage2.txt",
                          "Stage 2 best hyperparameters")

    report = evaluate.evaluate_and_save(best_rf, X_test, y_test, out_dir / "classification_report.txt")
    print(report)

    print(f"[{region_name}/{embedding_name}] refitting final model on all {len(table)} observations...")
    final_model = modeling.refit_final_model(best_rf, X, y, n_jobs=ncore)
    model_path = out_dir / "best_model.pkl"
    joblib.dump(final_model, model_path)

    pred_path = None
    if predict:
        pred_path = out_dir / "predicted.tif"
        print(f"[{region_name}/{embedding_name}] predicting full raster -> {pred_path}")
        ru.predict_raster_blockwise(embedding.raster_path, final_model, pred_path)

    return {
        "region": region_name,
        "embedding": embedding_name,
        "cv_strategy": cv_strategy,
        "n_obs": len(table),
        "n_features": len(feature_cols),
        "model_path": str(model_path),
        "predicted_path": str(pred_path) if pred_path else None,
    }

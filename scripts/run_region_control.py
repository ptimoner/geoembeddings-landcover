"""Region control analysis (Methods 2.4.2 / Results 3.2, Figure 8): retrain Bern and
Madrid using ESA WorldCover as the calibration reference (AlphaEarth only), the same way
Manaus is normally calibrated, to test whether cross-region accuracy differences are
driven by the reference dataset rather than intrinsic land cover complexity.

v2 rebuild, since no working v2 or even complete v1 version of this existed (Bern's
original run stalled after stage-1 tuning and was never finished; Madrid's original
notebook reused LUCAS-tuned hyperparameters rather than retuning fresh ones). This version:
  - spatial-block CV, matching the rest of the paper's now-standard methodology
  - fresh two-stage hyperparameter search per region (not reused from the standard model)
  - 2021 AlphaEarth embeddings for both regions, matching Manaus's own standard setup
    (ESA WorldCover 2021 + AlphaEarth 2021) so embedding year matches reference year
    consistently across all three regions in this specific controlled comparison
  - AlphaEarth only, per the paper's stated scope for this analysis
  - same 10,000-point budget as Manaus's own ESA-based calibration

Output: results/v2/region_control/<region>/alphaearth/
"""
import argparse

import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import xy

from geoembeddings import classes as cls_mod
from geoembeddings import evaluate
from geoembeddings import modeling
from geoembeddings import raster_utils as ru
from geoembeddings import sampling
from geoembeddings import splitting
from geoembeddings.config import DATA_ROOT, LC_CLASSES_DIR, RESULTS_ROOT

N_SAMPLE = 10_000
RARE_CLASS_MIN_COUNT = 30
BLOCK_SIZE_M = 2000
NCORE = 2
RANDOM_STATE = 42

REGIONS = {
    "bern": {
        "esa_raster": DATA_ROOT / "Interlaken" / "ESA" / "ESA_WorldCover_2021.tif",
        "embedding_raster": DATA_ROOT / "Interlaken" / "EE_exports_2021" / "embedding_2021_merged.tif",
        "metric_epsg": 2056,
    },
    "madrid": {
        "esa_raster": DATA_ROOT / "Madrid" / "ESA" / "ESA_WorldCover_2021.tif",
        "embedding_raster": DATA_ROOT / "Madrid" / "EE_exports_2021" / "embedding_2021_merged.tif",
        "metric_epsg": 32630,
    },
}
CLASS_TABLE = LC_CLASSES_DIR / "CLASSES_ESA.csv"


def sample_esa_reference(esa_raster_path, n_samples_total, random_state):
    """Class-proportional stratified sample of raster pixels - same memory-safe approach
    as regions/manaus.py's _sample_esa_reference (one boolean mask + np.where per class,
    avoids materialising a full-image index array).
    """
    with rasterio.open(esa_raster_path) as src:
        data = src.read(1)
        transform = src.transform
        nodata = src.nodata

    valid = (data != nodata) if nodata is not None else None
    data_valid = data[valid] if valid is not None else data.ravel()

    classes, counts = np.unique(data_valid, return_counts=True)
    proportions = counts / counts.sum()
    samples_per_class = np.round(proportions * n_samples_total).astype(int)
    samples_per_class[np.argmax(samples_per_class)] += n_samples_total - samples_per_class.sum()

    rng = np.random.default_rng(random_state)
    parts = []
    for cls, n_cls in zip(classes, samples_per_class):
        if n_cls == 0:
            continue
        class_mask = (data == cls) if valid is None else ((data == cls) & valid)
        r, c = np.where(class_mask)
        del class_mask
        n_cls = min(n_cls, len(r))
        chosen = rng.choice(len(r), size=n_cls, replace=False)
        r, c = r[chosen], c[chosen]
        lon, lat = xy(transform, r, c)
        point_id = [f"{ri}_{ci}" for ri, ci in zip(r, c)]
        parts.append(pd.DataFrame({"point_id": point_id, "raw_class": cls, "lon": lon, "lat": lat}))

    return pd.concat(parts, ignore_index=True)


def run(region_name):
    cfg = REGIONS[region_name]
    out_dir = RESULTS_ROOT / "v2" / "region_control" / region_name / "alphaearth"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{region_name}] sampling ESA WorldCover reference ({N_SAMPLE} points)...")
    ref = sample_esa_reference(cfg["esa_raster"], N_SAMPLE, RANDOM_STATE)
    print(f"[{region_name}] {len(ref)} reference points sampled")

    print(f"[{region_name}] filtering to AlphaEarth 2021 raster bounds and extracting features...")
    ref_in = ru.filter_points_in_raster(ref, "lon", "lat", cfg["embedding_raster"])
    samples, band_cols = ru.sample_raster_at_points(cfg["embedding_raster"], ref_in["lon"], ref_in["lat"])
    features = pd.DataFrame(samples, columns=band_cols, index=ref_in.index)
    table = pd.concat([ref_in[["point_id", "raw_class", "lon", "lat"]], features], axis=1)
    table = table[~(features == 0).all(axis=1)].reset_index(drop=True)
    print(f"[{region_name}] {len(table)} points after raster-sampling/nodata filtering")

    mapping = cls_mod.load_class_mapping(CLASS_TABLE)
    table = cls_mod.apply_class_mapping(table, "raw_class", mapping, out_col="value")
    table = table[table["value"].notna()].reset_index(drop=True)
    table = sampling.drop_rare_classes(table, "value", min_count=RARE_CLASS_MIN_COUNT)
    print(f"[{region_name}] {len(table)} points after class mapping + rare-class removal, "
          f"class distribution: {table['value'].value_counts().to_dict()}")

    X = table[band_cols]
    y = table["value"]
    X_train, X_test, y_train, y_test, groups_train = splitting.spatial_block_split(
        X, y, table["lon"], table["lat"], cfg["metric_epsg"], BLOCK_SIZE_M,
        random_state=RANDOM_STATE,
    )

    print(f"[{region_name}] tuning (train={len(X_train)}, test={len(X_test)}, cv=spatial_block)...")
    best_rf, stage1_params, stage2_params = modeling.two_stage_grid_search(
        X_train, y_train, groups=groups_train, n_jobs=NCORE, random_state=RANDOM_STATE
    )
    evaluate.save_params(stage1_params, out_dir / "best_hyperparameters_stage1.txt", "Stage 1 best parameters")
    evaluate.save_params(stage2_params, out_dir / "best_hyperparameters_stage2.txt", "Stage 2 best hyperparameters")

    report = evaluate.evaluate_and_save(best_rf, X_test, y_test, out_dir / "classification_report.txt")
    print(report)

    print(f"[{region_name}] refitting final model on all {len(table)} observations...")
    final_model = modeling.refit_final_model(best_rf, X, y, n_jobs=NCORE)
    joblib.dump(final_model, out_dir / "best_model.pkl")

    note = (
        "Region control analysis note\n=============================\n\n"
        f"{region_name} calibrated with ESA WorldCover 2021 (instead of its usual "
        "reference) and AlphaEarth 2021 embeddings (matching Manaus's own standard "
        "ESA WorldCover 2021 + AlphaEarth 2021 setup), AlphaEarth only, spatial-block CV, "
        "fresh two-stage hyperparameter search (not reused from the standard model). "
        "See Methods 2.4.2 / Results 3.2 / Figure 8.\n"
    )
    (out_dir / "NOTE.txt").write_text(note)
    print(f"[{region_name}] done.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", choices=list(REGIONS) + ["all"], default="all")
    args = parser.parse_args()
    regions_to_run = list(REGIONS) if args.region == "all" else [args.region]
    for region_name in regions_to_run:
        run(region_name)


if __name__ == "__main__":
    main()

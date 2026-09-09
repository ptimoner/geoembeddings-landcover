"""Leak-free rerun of the Copernicus Crop Type comparison (RSASE-D Major #9).

The original notebook (Interlaken_Agro_Copernicus.ipynb) draws an ~891k-point GEOSTAT
evaluation set from the same underlying pool it separately draws a 20,000-point training
sample from, with no exclusion step - confirmed by reading the notebook: cells 1-14 build
the evaluation set from the full geostat_all_2020.csv filtered only by raster bounds, and
cells 15-38 draw a stratified 20,000-point training sample from that same pool, with
nothing in between removing the training points from the evaluation set.

Fix: reuse the CURRENT v2 spatial-block Bern model directly (not retrain a new one).
Since build_intersected_tables() is deterministic (fixed random_state, no network/GEE
calls), rerunning it reproduces the exact point_id set used to fit the saved
best_model.pkl (refit on ALL of that table, train+test combined) without needing to have
saved point_ids at training time. Those point_ids are excluded from the GEOSTAT evaluation
pool; the model predicts directly on the held-out points (no wall-to-wall raster needed).

Output: results/v2/copernicus_leak_free/report.txt
"""
import numpy as np
import pandas as pd
import rasterio
import joblib
from pyproj import Transformer

from geoembeddings import raster_utils as ru
from geoembeddings.config import DATA_ROOT, LC_CLASSES_DIR, RESULTS_ROOT
from geoembeddings.regions import bern
from geoembeddings.shared_points import build_intersected_tables
from sklearn.metrics import precision_score, recall_score, f1_score

GEOSTAT_FULL = DATA_ROOT / "Interlaken" / "geostat_all_2020.csv"
COPERNICUS_RASTER = DATA_ROOT / "Interlaken" / "copernicus" / "copernicus_crop_binary_4326.tif"
OUT_DIR = RESULTS_ROOT / "v2" / "copernicus_leak_free"


def get_training_point_ids():
    """Reproduce the exact point_id set the current best_model.pkl was fit on (train+test
    combined, per modeling.refit_final_model) by rerunning the deterministic table build.
    """
    tables, n_shared, n_common = build_intersected_tables(bern)
    ids_by_embedding = {name: set(t["point_id"]) for name, (t, _) in tables.items()}
    all_ids = set.union(*ids_by_embedding.values())
    print(f"Training point_ids: alphaearth={len(ids_by_embedding['alphaearth'])}, "
          f"tessera={len(ids_by_embedding['tessera'])}, union={len(all_ids)}")
    return all_ids


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_ids = get_training_point_ids()

    print("Loading full GEOSTAT dataset...")
    df = pd.read_csv(GEOSTAT_FULL)
    df["point_id"] = df["RELI"].astype(str)
    # The file's own precomputed lon/lat/x_32632/y_32632 columns are broken (near-constant,
    # not spanning the region - verified: lat stuck around 43.1 which isn't even in
    # Switzerland). Recompute from E_COORD/N_COORD (EPSG:2056) the same way bern.py's
    # _load_reference() does, which is validated and used throughout the rest of this
    # project.
    to_4326 = Transformer.from_crs("EPSG:2056", "EPSG:4326", always_xy=True)
    to_32632 = Transformer.from_crs("EPSG:2056", "EPSG:32632", always_xy=True)
    df["lon"], df["lat"] = to_4326.transform(df["E_COORD"].values, df["N_COORD"].values)
    df["x_32632"], df["y_32632"] = to_32632.transform(df["E_COORD"].values, df["N_COORD"].values)
    print(f"  {len(df)} total GEOSTAT points")

    n_before_exclusion = len(df)
    df = df[~df["point_id"].isin(train_ids)].reset_index(drop=True)
    n_excluded = n_before_exclusion - len(df)
    print(f"  excluded {n_excluded} points that were used to fit the current Bern models")

    with rasterio.open(COPERNICUS_RASTER) as src:
        cop_bounds = src.bounds
    ae_bounds = bern.EMBEDDINGS["alphaearth"].raster_path
    tess_bounds = bern.EMBEDDINGS["tessera"].raster_path
    with rasterio.open(ae_bounds) as src:
        ae_b = src.bounds
    with rasterio.open(tess_bounds) as src:
        tess_b = src.bounds

    # AlphaEarth raster is in lon/lat; TESSERA is in x_32632/y_32632 - filter each
    # embedding's candidate points against its own raster's bounds in its own CRS,
    # then intersect with Copernicus's bounds (also lon/lat) via the lon/lat columns.
    xmin = max(cop_bounds.left, ae_b.left)
    xmax = min(cop_bounds.right, ae_b.right)
    ymin = max(cop_bounds.bottom, ae_b.bottom)
    ymax = min(cop_bounds.top, ae_b.top)
    mask_ll = (df["lon"] >= xmin) & (df["lon"] <= xmax) & (df["lat"] >= ymin) & (df["lat"] <= ymax)
    mask_utm = (
        (df["x_32632"] >= tess_b.left) & (df["x_32632"] <= tess_b.right) &
        (df["y_32632"] >= tess_b.bottom) & (df["y_32632"] <= tess_b.top)
    )
    df = df[mask_ll & mask_utm].reset_index(drop=True)
    print(f"  {len(df)} points after intersecting Copernicus + AlphaEarth + TESSERA raster bounds")

    classes_csv = LC_CLASSES_DIR / "CLASSES_GEOSTAT.csv"
    classes_df = pd.read_csv(classes_csv)
    code_to_value = dict(zip(classes_df["code"], classes_df["value"]))
    df["value"] = df["AS_17"].map(code_to_value)
    df["ref"] = (df["value"] == 2).astype(int)

    print("Sampling Copernicus raster at held-out points...")
    with rasterio.open(COPERNICUS_RASTER) as src:
        coords = list(zip(df["lon"], df["lat"]))
        df["copernicus_value"] = [v[0] for v in src.sample(coords)]

    print("Sampling AlphaEarth embedding + predicting with current best_model.pkl...")
    ae_model = joblib.load(RESULTS_ROOT / "v2" / "spatial_block" / "bern" / "alphaearth" / "best_model.pkl")
    df_ae_in = ru.filter_points_in_raster(df, "lon", "lat", bern.EMBEDDINGS["alphaearth"].raster_path, verbose=False)
    samples, band_cols = ru.sample_raster_at_points(
        bern.EMBEDDINGS["alphaearth"].raster_path, df_ae_in["lon"], df_ae_in["lat"]
    )
    features = pd.DataFrame(samples, columns=band_cols, index=df_ae_in.index)
    valid = ~(features == 0).all(axis=1)
    df_ae_in = df_ae_in[valid].reset_index(drop=True)
    features = features[valid].reset_index(drop=True)
    ae_pred = ae_model.predict(features)
    df_ae_in["alphaearth_crop"] = (ae_pred == 2).astype(int)

    print("Sampling TESSERA embedding + predicting with current best_model.pkl...")
    tess_model = joblib.load(RESULTS_ROOT / "v2" / "spatial_block" / "bern" / "tessera" / "best_model.pkl")
    df_tess_in = ru.filter_points_in_raster(df, "x_32632", "y_32632", bern.EMBEDDINGS["tessera"].raster_path, verbose=False)
    samples, band_cols = ru.sample_raster_at_points(
        bern.EMBEDDINGS["tessera"].raster_path, df_tess_in["x_32632"], df_tess_in["y_32632"]
    )
    features = pd.DataFrame(samples, columns=band_cols, index=df_tess_in.index)
    valid = ~(features == 0).all(axis=1)
    df_tess_in = df_tess_in[valid].reset_index(drop=True)
    features = features[valid].reset_index(drop=True)
    tess_pred = tess_model.predict(features)
    df_tess_in["tessera_crop"] = (tess_pred == 2).astype(int)

    # Common set: points valid in Copernicus (already all, since we sampled it above) AND
    # both embeddings (needed for a like-for-like 3-way comparison table).
    common_ids = set(df_ae_in["point_id"]) & set(df_tess_in["point_id"])
    df_common = df[df["point_id"].isin(common_ids)].merge(
        df_ae_in[["point_id", "alphaearth_crop"]], on="point_id"
    ).merge(
        df_tess_in[["point_id", "tessera_crop"]], on="point_id"
    )
    df_common = df_common[df_common["copernicus_value"].isin([0, 1])].reset_index(drop=True)
    print(f"  final common evaluation set (leak-free, all 3 sources valid): {len(df_common)} points")

    def metrics(y_true, y_pred, name):
        p = precision_score(y_true, y_pred, zero_division=0)
        r = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        return f"{name}: Precision={p:.3f} Recall={r:.3f} F1={f1:.3f}"

    lines = [
        "Copernicus Crop Type comparison - leak-free rerun (RSASE-D Major #9)",
        "=" * 70,
        "",
        f"GEOSTAT points excluded (used to fit the current Bern models): {n_excluded}",
        f"Final leak-free evaluation set: {len(df_common)} points",
        "",
        metrics(df_common["ref"], df_common["copernicus_value"], "Copernicus"),
        metrics(df_common["ref"], df_common["alphaearth_crop"], "AlphaEarth (v2 spatial-block model)"),
        metrics(df_common["ref"], df_common["tessera_crop"], "TESSERA   (v2 spatial-block model)"),
        "",
        "For reference, the original (leaky) notebook reported:",
        "  Copernicus: Precision=0.907 Recall=0.527 F1=0.666",
        "  AlphaEarth: Precision=0.790 Recall=0.970 F1=0.871",
        "  TESSERA:    Precision=0.765 Recall=0.915 F1=0.833",
    ]
    report = "\n".join(lines)
    print("\n" + report)
    (OUT_DIR / "report.txt").write_text(report)
    df_common.to_csv(OUT_DIR / "leak_free_evaluation_points.csv", index=False)


if __name__ == "__main__":
    main()

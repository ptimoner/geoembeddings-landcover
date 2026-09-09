"""Manaus circularity check (ANALYSIS_ACTION_PLAN.md item 9 / RSASE-D Major #1):
compare the ALREADY-TRAINED Manaus models' predictions (inference only, no retraining)
against MapBiomas Collection 11 (30m, Landsat-based) - a land-cover product independently
produced from ESA WorldCover (different team, different methodology, and critically for
TESSERA specifically, a different core sensor: Landsat rather than Sentinel-1/2).
Doesn't fully escape the "shared raw EO source" concern (AlphaEarth's inputs do include
Landsat), but breaks the direct circularity of evaluating a model against the exact
product it was trained on.

Method: class-stratified random sample of MapBiomas pixel locations within the Manaus
ROI (same pattern as manaus.py's own ESA-based reference sampling - one boolean mask +
np.where per class, not the O(n_classes x n_pixels) pattern that caused memory issues
earlier), reclassified to FAO LCCS via LC_classes/CLASSES_MAPBIOMAS.csv. At each sampled
point: read the embedding value, predict with the already-trained (results/v2/
spatial_block/manaus/<embedding>/best_model.pkl) model, compare against MapBiomas.

Output: results/v2/mapbiomas_check/manaus/<embedding>/{classification_report.txt,NOTE.txt}
"""
import argparse

import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import xy
from pyproj import Transformer
from sklearn.metrics import classification_report

from geoembeddings import classes as cls_mod
from geoembeddings import raster_utils as ru
from geoembeddings.config import DATA_ROOT, LC_CLASSES_DIR, RESULTS_ROOT
from geoembeddings.regions import manaus

# Collection 11 = 30m, Landsat-based - stronger independence from TESSERA (Sentinel-1/2
# only); Collection 4 = 10m, Sentinel-based - matches our prediction resolution exactly,
# but shares the same core sensor as TESSERA/ESA WorldCover, so a weaker independence
# check. Both use the same MapBiomas class legend (verified: Collection 4's codes are a
# subset of Collection 11's).
MAPBIOMAS_URLS = {
    "11": (
        "/vsicurl/https://storage.googleapis.com/mapbiomas-public/initiatives/brasil/"
        "collection11/lulc/coverage/brazil_coverage/brazil_coverage-col11_2021.tif"
    ),
    "4": (
        "/vsicurl/https://storage.googleapis.com/mapbiomas-public/initiatives/brasil/"
        "lulc_10m/collection4/coverage/brazil_coverage/brazil_coverage-col4_10m_2021.tif"
    ),
}
CLASS_TABLE = LC_CLASSES_DIR / "CLASSES_MAPBIOMAS.csv"
ROI_SHP = DATA_ROOT / "Manaus" / "ROI" / "Manaus.shp"
N_SAMPLES = 20_000
RANDOM_STATE = 42


def sample_mapbiomas_points(collection="11", n_samples_total=N_SAMPLES, random_state=RANDOM_STATE):
    import geopandas as gpd

    roi = gpd.read_file(ROI_SHP).to_crs("EPSG:4326")
    bounds = roi.total_bounds

    print(f"Reading MapBiomas Collection {collection} window for the Manaus ROI "
          f"(remote COG, HTTP range reads)...")
    with rasterio.open(MAPBIOMAS_URLS[collection]) as src:
        window = rasterio.windows.from_bounds(*bounds, transform=src.transform)
        transform = src.window_transform(window)
        data = src.read(1, window=window)
    print(f"  window shape: {data.shape}")

    valid = data != 0  # 0 = MapBiomas nodata/outside-Brazil mask
    data_valid = data[valid]
    classes, counts = np.unique(data_valid, return_counts=True)
    proportions = counts / counts.sum()
    samples_per_class = np.round(proportions * n_samples_total).astype(int)
    samples_per_class[np.argmax(samples_per_class)] += n_samples_total - samples_per_class.sum()

    rng = np.random.default_rng(random_state)
    parts = []
    for cls, n_cls in zip(classes, samples_per_class):
        if n_cls == 0:
            continue
        class_mask = data == cls
        r, c = np.where(class_mask)
        del class_mask
        n_cls = min(n_cls, len(r))
        chosen = rng.choice(len(r), size=n_cls, replace=False)
        r, c = r[chosen], c[chosen]
        lon, lat = xy(transform, r, c)
        parts.append(pd.DataFrame({"mapbiomas_code": cls, "lon": lon, "lat": lat}))

    df = pd.concat(parts, ignore_index=True)
    print(f"  sampled {len(df)} points across {len(classes)} MapBiomas classes")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", choices=["11", "4"], default="11",
                         help="11 = 30m Landsat (stronger independence); "
                              "4 = 10m Sentinel (matches prediction resolution, weaker independence)")
    args = parser.parse_args()

    out_root = RESULTS_ROOT / "v2" / "mapbiomas_check" / f"manaus_col{args.collection}"

    df = sample_mapbiomas_points(collection=args.collection)
    mapping = cls_mod.load_class_mapping(CLASS_TABLE)
    df = cls_mod.apply_class_mapping(df, "mapbiomas_code", mapping, out_col="value")
    n_before = len(df)
    df = df[df["value"].notna()].reset_index(drop=True)
    print(f"Points with a mapped FAO LCCS class: {len(df)} / {n_before}")

    for embedding_name, embedding in manaus.EMBEDDINGS.items():
        out_dir = out_root / embedding_name
        out_dir.mkdir(parents=True, exist_ok=True)

        df_e = df.copy()
        if embedding_name == "tessera":
            transformer = Transformer.from_crs("EPSG:4326", "EPSG:32721", always_xy=True)
            df_e["x_32721"], df_e["y_32721"] = transformer.transform(df_e["lon"].values, df_e["lat"].values)
            x_col, y_col = "x_32721", "y_32721"
        else:
            x_col, y_col = "lon", "lat"

        df_in = ru.filter_points_in_raster(df_e, x_col, y_col, embedding.raster_path)
        samples, band_cols = ru.sample_raster_at_points(embedding.raster_path, df_in[x_col], df_in[y_col])
        features = pd.DataFrame(samples, columns=band_cols, index=df_in.index)
        table = pd.concat([df_in[["value"]].reset_index(drop=True), features.reset_index(drop=True)], axis=1)
        table = table[~(features.reset_index(drop=True) == 0).all(axis=1)].reset_index(drop=True)
        print(f"[{embedding_name}] {len(table)} points with valid embedding values")

        model_path = RESULTS_ROOT / "v2" / "spatial_block" / "manaus" / embedding_name / "best_model.pkl"
        print(f"[{embedding_name}] loading already-trained model from {model_path} (inference only)...")
        model = joblib.load(model_path)

        y_true = table["value"]
        y_pred = model.predict(table[band_cols])
        report = classification_report(y_true, y_pred)
        print(report)
        collection_desc = "30m, Landsat-based" if args.collection == "11" else "10m, Sentinel-based"
        (out_dir / "classification_report.txt").write_text(
            f"Classification Report (MapBiomas Collection {args.collection} as reference)\n"
            "=============================================================\n\n" + report
        )

        note = (
            "Manaus circularity-check note\n==============================\n\n"
            "Compares the already-trained (results/v2/spatial_block/manaus/"
            f"{embedding_name}/best_model.pkl) model's predictions - inference only, no "
            f"retraining - against MapBiomas Collection {args.collection} ({collection_desc}), an "
            "independently-produced product not used anywhere in training. Class-stratified "
            f"random sample of {N_SAMPLES} MapBiomas pixel locations within the Manaus ROI, "
            "reclassified to FAO LCCS via LC_classes/CLASSES_MAPBIOMAS.csv (same Manaus-specific "
            "grassland -> Cultivated Vegetation convention used elsewhere in this project).\n\n"
            "Caveat: this reduces but does not eliminate the independence concern - AlphaEarth's "
            "inputs include Landsat as well as Sentinel-1/2, so some input overlap with MapBiomas "
            "remains (TESSERA is Sentinel-1/2 only, so its overlap with this specific check is "
            "weaker still). Treat this as evidence the model isn't purely reproducing ESA "
            "WorldCover's own errors, not as fully independent validation.\n"
        )
        (out_dir / "NOTE.txt").write_text(note)

    print("Manaus MapBiomas circularity check complete for both embeddings.")


if __name__ == "__main__":
    main()

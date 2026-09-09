"""Bern/Interlaken region: GEOSTAT AS_17 reference points (~930k, Swiss 100m grid),
sampled directly against the merged embedding rasters.
"""
import pandas as pd
from pyproj import Transformer

from .. import classes as cls_mod
from .. import raster_utils as ru
from .. import sampling
from ..config import DATA_ROOT, LC_CLASSES_DIR, EmbeddingConfig, RegionConfig

REF_CSV = DATA_ROOT / "Interlaken" / "arealstatistik_2056.csv"
RAW_CLASS_COL = "AS_17"

EMBEDDINGS = {
    "alphaearth": EmbeddingConfig(
        name="alphaearth",
        raster_path=DATA_ROOT / "Interlaken" / "EE_exports" / "embedding_2020_merged.tif",
        n_bands=64,
    ),
    "tessera": EmbeddingConfig(
        name="tessera",
        raster_path=DATA_ROOT / "Interlaken" / "tessera" / "merged_clipped.tif",
        n_bands=128,
    ),
}

CONFIG = RegionConfig(
    name="bern",
    class_table=LC_CLASSES_DIR / "CLASSES_GEOSTAT.csv",
    embeddings=EMBEDDINGS,
    n_sample=20_000,
    rare_class_min_count=30,
    metric_epsg=2056,
    random_state=42,
)


def _load_reference():
    df = pd.read_csv(REF_CSV, sep=";")
    to_4326 = Transformer.from_crs("EPSG:2056", "EPSG:4326", always_xy=True)
    to_32632 = Transformer.from_crs("EPSG:2056", "EPSG:32632", always_xy=True)
    df["lon"], df["lat"] = to_4326.transform(df["E_COORD"].values, df["N_COORD"].values)
    df["x_32632"], df["y_32632"] = to_32632.transform(df["E_COORD"].values, df["N_COORD"].values)
    # RELI is the Swiss areal-statistics grid's own unique cell id - used as a stable
    # point_id so results can be paired across embeddings/analyses (e.g. the
    # TESSERA-vs-AlphaEarth significance test needs the same evaluation points).
    df["point_id"] = df["RELI"].astype(str)
    return df[["point_id", RAW_CLASS_COL, "FJ", "lon", "lat", "x_32632", "y_32632"]]


def build_feature_table(embedding_name):
    embedding = EMBEDDINGS[embedding_name]
    df = _load_reference().rename(columns={RAW_CLASS_COL: "raw_class"})
    x_col, y_col = ("lon", "lat") if embedding_name == "alphaearth" else ("x_32632", "y_32632")

    df_in = ru.filter_points_in_raster(df, x_col, y_col, embedding.raster_path)
    samples, band_cols = ru.sample_raster_at_points(embedding.raster_path, df_in[x_col], df_in[y_col])
    features = pd.DataFrame(samples, columns=band_cols, index=df_in.index)

    table = pd.concat([df_in[["point_id", "raw_class", "FJ", "lon", "lat"]], features], axis=1)
    table = table[~(features == 0).all(axis=1)].reset_index(drop=True)
    return table, band_cols


def build_shared_calibration_table():
    """Reference points valid for BOTH embedding rasters (bbox intersection),
    reclassified, rare-class-filtered, and budget-sampled ONCE - so both embeddings can
    be evaluated/compared on identical points (paired significance tests, spatial-block
    splits that need to be the same for both embeddings).

    Why this exists: `build_feature_table` filters+budget-samples independently per
    embedding, and Bern's two rasters have slightly different bounding boxes (AlphaEarth
    is WGS84, TESSERA is UTM32N - a rectangle in one isn't a rectangle in the other after
    reprojection). That ~3% difference in candidate-pool membership was enough for the
    positional `.sample(random_state=42)` budget step to draw almost entirely disjoint
    20,000-point subsamples per embedding (observed: 21/4000 overlap). Intersecting the
    bounding boxes and sampling once fixes that. Doesn't affect `build_feature_table`
    (still used by the baseline/spatial-block-original results, which don't need
    cross-embedding pairing) or any other region (Madrid joins on a shared POINT_ID;
    Manaus draws its reference sample once, before either raster is touched - neither has
    this problem).

    Returns the point table (point_id, value, raw_class, FJ, lon, lat, x_32632, y_32632)
    - not yet embedding-specific; pass to `extract_features` per embedding.
    """
    df = _load_reference().rename(columns={RAW_CLASS_COL: "raw_class"})

    df_alpha = ru.filter_points_in_raster(
        df, "lon", "lat", EMBEDDINGS["alphaearth"].raster_path, verbose=False
    )
    df_tess = ru.filter_points_in_raster(
        df, "x_32632", "y_32632", EMBEDDINGS["tessera"].raster_path, verbose=False
    )
    shared_ids = set(df_alpha["point_id"]) & set(df_tess["point_id"])
    df_shared = df[df["point_id"].isin(shared_ids)].reset_index(drop=True)
    print(f"  shared candidate pool (both rasters' bbox intersection): "
          f"{len(df_shared)} / {len(df)} "
          f"(alphaearth-only pool was {len(df_alpha)}, tessera-only was {len(df_tess)})")

    mapping = cls_mod.load_class_mapping(CONFIG.class_table)
    df_shared = cls_mod.apply_class_mapping(df_shared, "raw_class", mapping, out_col="value")
    df_shared = df_shared[df_shared["value"].notna()].reset_index(drop=True)
    df_shared = sampling.drop_rare_classes(df_shared, "value", min_count=CONFIG.rare_class_min_count)
    df_shared = sampling.stratified_budget_sample(df_shared, "raw_class", CONFIG.n_sample, CONFIG.random_state)
    print(f"  shared budget sample (used for both embeddings): {len(df_shared)} points")
    return df_shared


def extract_features(embedding_name, points_df):
    """Sample `embedding_name`'s raster at the given (already-selected) points."""
    embedding = EMBEDDINGS[embedding_name]
    x_col, y_col = ("lon", "lat") if embedding_name == "alphaearth" else ("x_32632", "y_32632")
    samples, band_cols = ru.sample_raster_at_points(embedding.raster_path, points_df[x_col], points_df[y_col])
    features = pd.DataFrame(samples, columns=band_cols, index=points_df.index)
    table = pd.concat([points_df[["point_id", "value", "FJ", "lon", "lat"]], features], axis=1)
    table = table[~(features == 0).all(axis=1)].reset_index(drop=True)
    return table, band_cols

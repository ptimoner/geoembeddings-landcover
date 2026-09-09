"""Manaus region: no in-situ data available, so the reference set is a class-stratified
random sample of ESA WorldCover 2021 pixels, then sampled against the embedding rasters
like Bern.
"""
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.transform import xy

from .. import classes as cls_mod
from .. import raster_utils as ru
from .. import sampling
from ..config import DATA_ROOT, LC_CLASSES_DIR, EmbeddingConfig, RegionConfig

ESA_REF_RASTER = DATA_ROOT / "Manaus" / "observations" / "ESA_WorldCover_2021_manaus.tif"
N_REF_SAMPLES = 10_000

EMBEDDINGS = {
    "alphaearth": EmbeddingConfig(
        name="alphaearth",
        raster_path=DATA_ROOT / "Manaus" / "EE_exports" / "embedding_2021_merged.tif",
        n_bands=64,
    ),
    "tessera": EmbeddingConfig(
        name="tessera",
        raster_path=DATA_ROOT / "Manaus" / "tessera" / "merged_clipped.tif",
        n_bands=128,
    ),
}

CONFIG = RegionConfig(
    name="manaus",
    class_table=LC_CLASSES_DIR / "CLASSES_ESA.csv",
    embeddings=EMBEDDINGS,
    n_sample=None,  # the ESA stratified pixel draw below already targets the 10,000 budget
    rare_class_min_count=30,
    metric_epsg=32721,
    random_state=42,
)


def _sample_esa_reference(n_samples_total=N_REF_SAMPLES, random_state=42):
    """Class-proportional random sample of raster pixels.

    Note: this raster is ~230M pixels. The original notebook first built row/col index
    arrays for *every* valid pixel, then re-scanned all of them once per class via fancy
    indexing (data[rows, cols] == cls) - O(n_classes * n_pixels) and, combined with
    np.random.choice's internal permutation over a candidate array that can itself be
    ~100M+ elements for the dominant class, was observed to use 50+ GB and get killed.
    Doing one boolean mask + np.where per class instead avoids ever materialising a
    full-image index array, so peak memory stays proportional to a single class's pixel
    count rather than the whole image repeated per class.
    """
    with rasterio.open(ESA_REF_RASTER) as src:
        data = src.read(1)
        transform = src.transform
        nodata = src.nodata

    if nodata is not None:
        valid = data != nodata
        data_valid = data[valid]
    else:
        valid = None
        data_valid = data.ravel()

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
        # (row, col) uniquely identifies the sampled pixel (each pixel has exactly one
        # class, so no collisions across classes) - used as a stable point_id so this
        # same deterministic draw can be paired across embeddings/analyses.
        point_id = [f"{ri}_{ci}" for ri, ci in zip(r, c)]
        parts.append(pd.DataFrame({"point_id": point_id, "raw_class": cls, "lon": lon, "lat": lat}))

    return pd.concat(parts, ignore_index=True)


def build_feature_table(embedding_name):
    embedding = EMBEDDINGS[embedding_name]
    df = _sample_esa_reference(random_state=CONFIG.random_state)

    if embedding_name == "tessera":
        transformer = Transformer.from_crs("EPSG:4326", "EPSG:32721", always_xy=True)
        df["x_32721"], df["y_32721"] = transformer.transform(df["lon"].values, df["lat"].values)
        x_col, y_col = "x_32721", "y_32721"
    else:
        x_col, y_col = "lon", "lat"

    df_in = ru.filter_points_in_raster(df, x_col, y_col, embedding.raster_path)
    samples, band_cols = ru.sample_raster_at_points(embedding.raster_path, df_in[x_col], df_in[y_col])
    features = pd.DataFrame(samples, columns=band_cols, index=df_in.index)

    table = pd.concat([df_in[["point_id", "raw_class", "lon", "lat"]], features], axis=1)
    table = table[~(features == 0).all(axis=1)].reset_index(drop=True)
    return table, band_cols


def build_shared_calibration_table(class_table=None):
    """Reference points valid for BOTH embedding rasters (bbox intersection), reclassified
    and rare-class-filtered - so both embeddings evaluate on identical points.

    Why this exists: `build_feature_table` filters independently per embedding, and
    Manaus's two rasters (TESSERA UTM21S, AlphaEarth WGS84) have slightly different
    bounding boxes. That's a minor effect under random splitting (~89% paired-test
    overlap observed), but StratifiedGroupKFold's block-based assignment turns out to be
    much more sensitive to small candidate-pool differences - a block near a boundary
    shifting membership drags many points with it (observed: paired coverage collapsed to
    17% under spatial-block CV). Same underlying issue as Bern, smaller in magnitude here
    because Manaus has no separate budget-sampling step to compound it.

    `class_table` defaults to CONFIG.class_table (CLASSES_ESA.csv); pass an alternate
    mapping (e.g. grassland -> Natural Vegetation instead of Cultivated Vegetation, for
    the RSASE-D Major #6 sensitivity test) to reclassify differently without touching the
    default region config.

    Returns the point table (point_id, value, raw_class, lon, lat) - not yet
    embedding-specific; pass to `extract_features` per embedding.
    """
    class_table = class_table or CONFIG.class_table
    df = _sample_esa_reference(random_state=CONFIG.random_state)

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32721", always_xy=True)
    df["x_32721"], df["y_32721"] = transformer.transform(df["lon"].values, df["lat"].values)

    df_alpha = ru.filter_points_in_raster(
        df, "lon", "lat", EMBEDDINGS["alphaearth"].raster_path, verbose=False
    )
    df_tess = ru.filter_points_in_raster(
        df, "x_32721", "y_32721", EMBEDDINGS["tessera"].raster_path, verbose=False
    )
    shared_ids = set(df_alpha["point_id"]) & set(df_tess["point_id"])
    df_shared = df[df["point_id"].isin(shared_ids)].reset_index(drop=True)
    print(f"  shared candidate pool (both rasters' bbox intersection): "
          f"{len(df_shared)} / {len(df)} "
          f"(alphaearth-only pool was {len(df_alpha)}, tessera-only was {len(df_tess)})")

    mapping = cls_mod.load_class_mapping(class_table)
    df_shared = cls_mod.apply_class_mapping(df_shared, "raw_class", mapping, out_col="value")
    df_shared = df_shared[df_shared["value"].notna()].reset_index(drop=True)
    df_shared = sampling.drop_rare_classes(df_shared, "value", min_count=CONFIG.rare_class_min_count)
    return df_shared


def extract_features(embedding_name, points_df):
    """Sample `embedding_name`'s raster at the given (already-selected) points."""
    embedding = EMBEDDINGS[embedding_name]
    x_col, y_col = ("lon", "lat") if embedding_name == "alphaearth" else ("x_32721", "y_32721")
    samples, band_cols = ru.sample_raster_at_points(embedding.raster_path, points_df[x_col], points_df[y_col])
    features = pd.DataFrame(samples, columns=band_cols, index=points_df.index)
    table = pd.concat([points_df[["point_id", "value", "lon", "lat"]], features], axis=1)
    table = table[~(features == 0).all(axis=1)].reset_index(drop=True)
    return table, band_cols

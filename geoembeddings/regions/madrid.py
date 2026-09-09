"""Madrid region: LUCAS 2018 survey points (1,155, Madrid-only), joined by POINT_ID
against precomputed per-point embeddings (TESSERA via geotessera, AlphaEarth via a
Google Earth Engine CSV export) rather than sampled from a raster.
"""
import re

import pandas as pd

from ..config import DATA_ROOT, LC_CLASSES_DIR, EmbeddingConfig, RegionConfig

LUCAS_MADRID_CSV = DATA_ROOT / "Madrid" / "LUCAS-2018-Madrid.csv"

EMBEDDINGS = {
    "alphaearth": EmbeddingConfig(
        name="alphaearth",
        raster_path=DATA_ROOT / "Madrid" / "EE_exports" / "embedding_2018_merged.tif",
        n_bands=64,
        # NOTE: GEE_2.csv is a later, bad re-export (verified empirically: it reproduces
        # the stale/incorrect "_spain" results, not the published ones) - GEE.csv is correct.
        feature_csv=DATA_ROOT / "Madrid" / "calibration" / "GEE.csv",
        feature_col_pattern=r"^A\d{2}$",
    ),
    "tessera": EmbeddingConfig(
        name="tessera",
        raster_path=DATA_ROOT / "Madrid" / "tessera" / "merged_clipped.tif",
        n_bands=128,
        # NOTE: tessera_2.csv is likewise a later re-export that no longer matches the
        # published results as closely - tessera.csv is correct.
        feature_csv=DATA_ROOT / "Madrid" / "calibration" / "tessera.csv",
        feature_col_pattern=r"^band_\d+$",
    ),
}

CONFIG = RegionConfig(
    name="madrid",
    class_table=LC_CLASSES_DIR / "CLASSES_LUCAS.csv",
    embeddings=EMBEDDINGS,
    n_sample=None,  # all 1,155 available observations are used, per the paper
    rare_class_min_frac=0.01,
    metric_epsg=32630,
    random_state=42,
)


def _normalize_lc1(code):
    """Collapse LUCAS sub-codes to the level used by CLASSES_LUCAS.csv (e.g. B13 -> B10)."""
    if pd.isna(code):
        return code
    match = re.match(r"([A-Z]+)(\d+)", str(code))
    if not match:
        return code
    letter, number = match.groups()
    return f"{letter}{(int(number) // 10) * 10}"


def build_feature_table(embedding_name):
    embedding = EMBEDDINGS[embedding_name]

    lucas = pd.read_csv(LUCAS_MADRID_CSV)
    lucas["raw_class"] = lucas["LC1"].apply(_normalize_lc1)
    ref = lucas[["POINT_ID", "raw_class", "GPS_LONG", "GPS_LAT"]].rename(
        columns={"GPS_LONG": "lon", "GPS_LAT": "lat"}
    )
    ref["POINT_ID"] = ref["POINT_ID"].astype(str)

    emb_df = pd.read_csv(embedding.feature_csv)
    emb_df["POINT_ID"] = emb_df["POINT_ID"].astype(str)
    feature_cols = [c for c in emb_df.columns if re.match(embedding.feature_col_pattern, c)]

    table = ref.merge(emb_df[["POINT_ID"] + feature_cols], on="POINT_ID", how="left")
    table = table.dropna(subset=feature_cols).reset_index(drop=True)
    # Standardize to `point_id` (same name as the other regions) so results can be
    # paired across embeddings/analyses (e.g. the TESSERA-vs-AlphaEarth significance test).
    table = table.rename(columns={"POINT_ID": "point_id"})
    return table, feature_cols

import numpy as np
import pandas as pd
from pyproj import Transformer
from sklearn.model_selection import train_test_split, StratifiedGroupKFold


def random_split(X, y, test_size=0.2, random_state=42):
    """Default strategy: stratified random 80/20 split (matches the published results)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test, None


def make_spatial_blocks(lon, lat, metric_epsg, block_size_m=2000):
    if metric_epsg == 4326:
        raise ValueError("metric_epsg must be a projected (metres) CRS for spatial blocking")
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{metric_epsg}", always_xy=True)
    x, y = transformer.transform(np.asarray(lon), np.asarray(lat))
    block_id = (
        (x // block_size_m).astype(int).astype(str) + "_" +
        (y // block_size_m).astype(int).astype(str)
    )
    return pd.Series(block_id, index=getattr(lon, "index", None))


def spatial_block_split(X, y, lon, lat, metric_epsg, block_size_m=2000, n_splits=5, random_state=42):
    """Optional strategy for the reviewer-requested spatial-autocorrelation check: holds out
    whole ~block_size_m x block_size_m tiles instead of individual points."""
    block_id = make_spatial_blocks(lon, lat, metric_epsg, block_size_m)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(cv.split(X, y, groups=block_id))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = block_id.iloc[train_idx].reset_index(drop=True)
    return X_train, X_test, y_train, y_test, groups_train

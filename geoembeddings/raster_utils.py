import os

# GDAL's default raster block cache scales with total system RAM (observed ~100GB on
# this host's 2TB), not with what this workload actually needs. Repeatedly sampling
# points from the large compressed embedding GeoTIFFs let that cache balloon toward the
# default and get the process killed (by a per-user memory limit) well before any
# model-fitting code ran. Must be set before the first GDAL/rasterio raster I/O call
# in the process, so this needs to happen at import time, here.
os.environ.setdefault("GDAL_CACHEMAX", "1024")  # MB

import numpy as np
import rasterio
import rasterio.windows


def raster_bounds(raster_path):
    with rasterio.open(raster_path) as src:
        return src.bounds, src.count


def filter_points_in_raster(df, x_col, y_col, raster_path, verbose=True):
    bounds, _ = raster_bounds(raster_path)
    mask = (
        (df[x_col] >= bounds.left) & (df[x_col] <= bounds.right) &
        (df[y_col] >= bounds.bottom) & (df[y_col] <= bounds.top)
    )
    df_in = df[mask].copy()
    if verbose:
        kept = len(df_in) / len(df) if len(df) else 0.0
        print(f"  points before filtering: {len(df)} | after: {len(df_in)} | kept: {kept:.2%}")
    return df_in


def sample_raster_at_points(raster_path, xs, ys):
    with rasterio.open(raster_path) as src:
        coords = list(zip(xs, ys))
        samples = np.array(list(src.sample(coords)))
        n_bands = src.count
    band_cols = [f"band_{i + 1}" for i in range(n_bands)]
    return samples, band_cols


def predict_raster_blockwise(raster_path, model, output_path, block_shape=(512, 512), dtype="uint8"):
    with rasterio.open(raster_path) as src:
        profile = src.profile
        n_rows, n_cols = src.height, src.width
        profile.update(count=1, dtype=dtype)

        with rasterio.open(output_path, "w", **profile) as dst:
            for i in range(0, n_rows, block_shape[0]):
                for j in range(0, n_cols, block_shape[1]):
                    window = rasterio.windows.Window(
                        j, i,
                        min(block_shape[1], n_cols - j),
                        min(block_shape[0], n_rows - i),
                    )
                    block = src.read(window=window)
                    n_bands, h, w = block.shape
                    X_block = block.reshape(n_bands, -1).T.astype(np.float32)
                    y_block = model.predict(X_block)
                    dst.write(y_block.reshape(h, w).astype(dtype), 1, window=window)
    return output_path

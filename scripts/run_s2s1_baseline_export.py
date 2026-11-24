"""Conventional Sentinel-2/1 feature baseline (RSASE-D round 2, Reviewer #2), on the exact
TESSERA grid of each region, for the year of that region's standard setup.

Same recipe as the continuous-landcover baseline (37 int16 bands, 0 in all bands = nodata):
  S2 L2A (COPERNICUS/S2_SR_HARMONIZED), clouds masked with Cloud Score+ (cs_cdf >= 0.6)
    - three seasonal medians of B2 B3 B4 B5 B6 B7 B8 B8A B11 B12 (30 bands, reflectance x 1e4),
      gaps filled with the median over the whole S2 window
    - NDVI percentiles 10 / 50 / 90 over the S2 window (3 bands, x 1e4)
  S1 GRD IW (COPERNICUS/S1_GRD, dB): annual median and std of VV and VH (4 bands, x 100)
Seasons: Bern and Madrid Mar-May / Jun-Aug / Sep-Nov (window Mar-Nov); Manaus has no
thermal seasons and frequent clouds, so the whole year is split into Jan-Apr / May-Aug /
Sep-Dec (window Jan-Dec).

Downloaded with ee.data.computePixels in 512 x 512 tiles (resumable), then mosaicked into
<Region>/s2s1_baseline/s2s1_<year>.tif next to the region's embeddings.

  python run_s2s1_baseline_export.py <bern|madrid|manaus> [n_tiles_for_test]
"""
import concurrent.futures as cf
import os
import sys
import time

import ee
import numpy as np
import rasterio
from rasterio.windows import Window

from geoembeddings.config import DATA_ROOT

PROJECT = os.environ.get("GEOEMBEDDINGS_EE_PROJECT")  # your Google Earth Engine cloud project
TILE = 512
THREADS = 12
S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
NORTH_SEASONS = {"spr": ("03-01", "06-01"), "sum": ("06-01", "09-01"), "aut": ("09-01", "12-01")}
REGIONS = {
    "bern": dict(folder="Interlaken", year=2020, seasons=NORTH_SEASONS, window=("03-01", "12-01")),
    "madrid": dict(folder="Madrid", year=2018, seasons=NORTH_SEASONS, window=("03-01", "12-01")),
    "manaus": dict(folder="Manaus", year=2021,
                   seasons={"p1": ("01-01", "05-01"), "p2": ("05-01", "09-01"), "p3": ("09-01", "12-31")},
                   window=("01-01", "12-31")),
}


def build_image(region, year, seasons, window):
    d = lambda md: f"{year}-{md}"
    csp = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region)
          .filterDate(d(window[0]), d(window[1])).linkCollection(csp, ["cs_cdf"])
          .map(lambda im: im.updateMask(im.select("cs_cdf").gte(0.6)).select(S2_BANDS)))
    fallback = s2.median()
    parts = []
    for name, (a, b) in seasons.items():
        med = s2.filterDate(d(a), d(b)).median()
        parts.append(med.unmask(fallback).rename([f"{bd}_{name}" for bd in S2_BANDS]))
    ndvi = s2.map(lambda im: im.normalizedDifference(["B8", "B4"]).rename("ndvi"))
    pct = ndvi.reduce(ee.Reducer.percentile([10, 50, 90])).multiply(10000).rename(["ndvi_p10", "ndvi_p50", "ndvi_p90"])
    s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(region).filterDate(f"{year}-01-01", f"{year + 1}-01-01")
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
          .select(["VV", "VH"]))
    s1f = (s1.reduce(ee.Reducer.median().combine(ee.Reducer.stdDev(), sharedInputs=True))
           .multiply(100).rename(["VV_med", "VV_std", "VH_med", "VH_std"]))  # GEE order: per band, then per reducer
    img = ee.Image.cat(parts + [pct, s1f]).round().toInt16()
    return img.unmask(0)


def fetch(img, r0, c0, transform, h, w, crs, tile_dir):
    out = tile_dir / f"{r0:05d}_{c0:05d}.tif"
    if out.exists():
        return out, 0.0
    x0, y0 = transform * (c0, r0)
    req = {"expression": img, "fileFormat": "GEO_TIFF",
           "grid": {"dimensions": {"width": w, "height": h},
                    "affineTransform": {"scaleX": transform.a, "shearX": 0, "translateX": x0,
                                        "shearY": 0, "scaleY": transform.e, "translateY": y0},
                    "crsCode": crs}}
    t0 = time.time()
    for attempt in range(6):
        try:
            data = ee.data.computePixels(req)
            tmp = out.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(out)
            return out, time.time() - t0
        except Exception as e:  # quota / transient errors: back off and retry
            if "memory limit" in str(e) and h > 64:
                print(f"  tile {r0},{c0}: memory limit -> splitting into 4", flush=True)
                return fetch_split(img, r0, c0, transform, h, w, crs, tile_dir, out), time.time() - t0
            wait = 10 * 2 ** attempt
            print(f"  tile {r0},{c0}: {str(e)[:120]} -> retry in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"tile {r0},{c0} failed")


def fetch_split(img, r0, c0, transform, h, w, crs, tile_dir, out):
    h2, w2 = h // 2, w // 2
    parts = [(r0, c0, h2, w2), (r0, c0 + w2, h2, w - w2), (r0 + h2, c0, h - h2, w2), (r0 + h2, c0 + w2, h - h2, w - w2)]
    arr, prof = None, None
    for pr, pc, ph, pw in parts:
        sub = tile_dir / f"sub_{pr:05d}_{pc:05d}.tif"
        if not sub.exists():
            sub_out, _ = fetch(img, pr, pc, transform, ph, pw, crs, tile_dir)
            sub_out.rename(sub)
        with rasterio.open(sub) as t:
            a = t.read()
            if arr is None:
                arr = np.zeros((a.shape[0], h, w), a.dtype)
                prof = t.profile.copy()
            arr[:, pr - r0:pr - r0 + ph, pc - c0:pc - c0 + pw] = a
    x0, y0 = transform * (c0, r0)
    prof.update(height=h, width=w, transform=rasterio.Affine(transform.a, 0, x0, 0, transform.e, y0))
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(arr)
    return out


def main(region_name, n_test=None):
    r = REGIONS[region_name]
    ee.Initialize(project=PROJECT)
    ref_path = DATA_ROOT / r["folder"] / "tessera" / "merged_clipped.tif"
    out_dir = DATA_ROOT / r["folder"] / "s2s1_baseline"
    tile_dir = out_dir / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(ref_path) as ref:
        T, H, W, crs_obj = ref.transform, ref.height, ref.width, ref.crs
        b = ref.bounds
    crs = f"EPSG:{crs_obj.to_epsg()}"
    region = ee.Geometry.Rectangle([b.left, b.bottom, b.right, b.top], proj=crs, geodesic=False)
    img = build_image(region, r["year"], r["seasons"], r["window"])
    names = img.bandNames().getInfo()
    print(f"{region_name} {r['year']} {crs}: {len(names)} bands: {names}", flush=True)

    tiles = [(row, col, min(TILE, H - row), min(TILE, W - col)) for row in range(0, H, TILE) for col in range(0, W, TILE)]
    if n_test:
        mid = len(tiles) // 2
        tiles = tiles[mid:mid + int(n_test)]
    print(f"{len(tiles)} tiles", flush=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(THREADS) as ex:
        futs = [ex.submit(fetch, img, row, col, T, h, w, crs, tile_dir) for row, col, h, w in tiles]
        for i, f in enumerate(cf.as_completed(futs), 1):
            _, dt = f.result()
            if i % 10 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} tiles, last {dt:.0f}s, elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
    if n_test:
        return

    out_tif = out_dir / f"s2s1_{r['year']}.tif"
    prof = dict(driver="GTiff", height=H, width=W, count=len(names), dtype="int16", crs=crs_obj, transform=T,
                nodata=None, compress="deflate", tiled=True, blockxsize=256, blockysize=256, BIGTIFF="YES")
    with rasterio.open(out_tif, "w", **prof) as dst:
        for i, n in enumerate(names):
            dst.set_band_description(i + 1, n)
        for row, col, h, w in tiles:
            with rasterio.open(tile_dir / f"{row:05d}_{col:05d}.tif") as t:
                assert abs(t.transform.c - (T * (col, row))[0]) < 1e-3 and abs(t.transform.f - (T * (col, row))[1]) < 1e-3
                dst.write(t.read(), window=Window(col, row, w, h))
    print(f"wrote {out_tif}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])

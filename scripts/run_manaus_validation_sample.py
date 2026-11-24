"""Independent validation sample for Manaus (RSASE-D round 2, Reviewer #2): points to be
photo-interpreted on very-high-resolution imagery, blind to any map label.

Design (stratified random sampling, Olofsson et al., 2014):
  - strata = ESA WorldCover 2021 regrouped into the modelled LCCS classes (CLASSES_ESA.csv:
    Artificial, Cultivated, Natural vegetation, Water); WorldCover classes mapped to Bare
    (too rare in Manaus to be modelled) belong to no stratum, i.e. they are outside the
    assessed population, as water is in Madrid
  - domain = WorldCover pixels inside the area covered by TESSERA, AlphaEarth and the S2/S1
    baseline (a candidate is kept only if all three have data at it)
  - candidates closer than MIN_DIST_M to any of the 10,000 calibration points are discarded
  - N_PER_STRATUM points per stratum, drawn at random; stratum weights = area shares of each
    stratum in the domain, from pixel counts with the latitude-dependent pixel area (for the
    stratified estimators)

Outputs (results/v2/manaus_validation/):
  validation_key.csv            point_id, lon, lat, stratum, esa_code   (NOT for interpreters)
  strata_weights.csv            pixels and weight per stratum
  interpretation_points.csv/.kml  blind list (shuffled, neutral ids, 10 m pixel squares in the KML)
  interpretation_sheet.xlsx     sheet to fill (all points) + second-interpreter sheet + definitions
  ceo_points_interpreter{1,2}.csv  the same points as Collect Earth Online plot files

  python run_manaus_validation_sample.py
"""
import numpy as np
import pandas as pd
import rasterio
import rasterio.warp
from pyproj import Transformer
from rasterio.transform import xy
from rasterio.windows import from_bounds
from scipy.spatial import cKDTree

from geoembeddings import classes as cls_mod
from geoembeddings.config import DATA_ROOT, RESULTS_ROOT
from geoembeddings.regions import manaus

N_PER_STRATUM = 100
N_SECOND = 100            # points also given to a second interpreter
MIN_DIST_M = 300
SEED = 2026
STRATA = {1: "Artificial Surface", 2: "Cultivated Vegetation", 3: "Natural Vegetation", 5: "Water"}
OUT = RESULTS_ROOT / "v2" / "manaus_validation"
RASTERS = [manaus.EMBEDDINGS["tessera"].raster_path, manaus.EMBEDDINGS["alphaearth"].raster_path,
           DATA_ROOT / "Manaus" / "s2s1_baseline" / "s2s1_2021.tif"]
to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32721", always_xy=True)


def common_bounds_4326():
    """Intersection of the three rasters' extents, in lon/lat."""
    bb = []
    for p in RASTERS:
        with rasterio.open(p) as s:
            bb.append(rasterio.warp.transform_bounds(s.crs, "EPSG:4326", *s.bounds))
    return max(b[0] for b in bb), max(b[1] for b in bb), min(b[2] for b in bb), min(b[3] for b in bb)


def has_data(lon, lat):
    """True where all three feature rasters have data (0 in all bands = nodata)."""
    ok = np.ones(len(lon), bool)
    for p in RASTERS:
        with rasterio.open(p) as s:
            x, y = Transformer.from_crs("EPSG:4326", s.crs, always_xy=True).transform(lon, lat)
            v = np.array(list(s.sample(list(zip(x, y)))))
            ok &= ~(v == 0).all(axis=1) & ~np.isnan(v).any(axis=1)
    return ok


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mapping = cls_mod.load_class_mapping(manaus.CONFIG.class_table)
    lut = np.zeros(256, np.uint8)
    for code, value in mapping.items():
        if value in STRATA:
            lut[int(code)] = int(value)

    with rasterio.open(manaus.ESA_REF_RASTER) as src:
        win = from_bounds(*common_bounds_4326(), src.transform).round_offsets().round_lengths()
        esa = np.nan_to_num(src.read(1, window=win)).astype(np.uint8)  # stored as float; nodata -> 0
        T = src.window_transform(win)
    strata = lut[esa]
    # pixel area shrinks with cos(latitude) on the lon/lat grid: area per row, km²
    lat_rows = T.f + T.e * (np.arange(strata.shape[0]) + 0.5)
    row_km2 = abs(T.a * T.e) * 111.320 * 110.574 * np.cos(np.radians(lat_rows))
    weights = pd.DataFrame({"stratum": list(STRATA), "label": list(STRATA.values()),
                            "pixels": [int((strata == k).sum()) for k in STRATA],
                            "area_km2": [float(((strata == k).sum(axis=1) * row_km2).sum()) for k in STRATA]})
    weights["weight"] = weights.area_km2 / weights.area_km2.sum()
    print(weights.to_string(index=False))
    print(f"outside any stratum (bare / moss and lichen): {int(((strata == 0) & (esa != 0)).sum())} pixels")

    cal = manaus._sample_esa_reference(random_state=manaus.CONFIG.random_state)
    tree = cKDTree(np.column_stack(to_utm.transform(cal.lon.values, cal.lat.values)))

    rng = np.random.default_rng(SEED)
    parts = []
    for k, label in STRATA.items():
        r, c = np.where(strata == k)
        chosen = []
        for i in rng.choice(len(r), size=min(len(r), 20 * N_PER_STRATUM), replace=False):  # until enough pass both filters
            lon, lat = xy(T, r[i], c[i])
            if tree.query(to_utm.transform(lon, lat))[0] < MIN_DIST_M or not has_data([lon], [lat])[0]:
                continue
            chosen.append((lon, lat, int(esa[r[i], c[i]])))
            if len(chosen) == N_PER_STRATUM:
                break
        print(f"{label}: {len(chosen)} points")
        parts.append(pd.DataFrame(chosen, columns=["lon", "lat", "esa_code"]).assign(stratum=k, stratum_label=label))

    key = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
    key.insert(0, "point_id", [f"V{i + 1:03d}" for i in range(len(key))])
    key.to_csv(OUT / "validation_key.csv", index=False)
    weights.to_csv(OUT / "strata_weights.csv", index=False)

    blind = key[["point_id", "lon", "lat"]]
    second = np.sort(rng.choice(len(blind), N_SECOND, replace=False))
    blind.to_csv(OUT / "interpretation_points.csv", index=False)
    write_kml(blind, OUT / "interpretation_points.kml")
    write_sheet(blind, second)
    # Collect Earth Online plot files (PLOTID = number in point_id, V001 -> 1)
    ceo = pd.DataFrame({"PLOTID": blind.point_id.str[1:].astype(int), "LON": blind.lon.round(7), "LAT": blind.lat.round(7)})
    ceo.to_csv(OUT / "ceo_points_interpreter1.csv", index=False)
    ceo.iloc[second].to_csv(OUT / "ceo_points_interpreter2.csv", index=False)
    print(f"wrote {OUT}")


def write_kml(df, path):
    from_utm = Transformer.from_crs("EPSG:32721", "EPSG:4326", always_xy=True)
    marks = []
    for p in df.itertuples():
        x, y = to_utm.transform(p.lon, p.lat)
        sq = [from_utm.transform(x + dx, y + dy) for dx, dy in [(-5, -5), (5, -5), (5, 5), (-5, 5), (-5, -5)]]
        ring = " ".join(f"{a:.7f},{b:.7f},0" for a, b in sq)
        marks.append(f"<Placemark><name>{p.point_id}</name><MultiGeometry>"
                     f"<Point><coordinates>{p.lon:.7f},{p.lat:.7f},0</coordinates></Point>"
                     f"<Polygon><outerBoundaryIs><LinearRing><coordinates>{ring}</coordinates>"
                     f"</LinearRing></outerBoundaryIs></Polygon></MultiGeometry></Placemark>")
    path.write_text('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
                    "<name>Manaus validation points</name>"
                    "<Style id='s'><PolyStyle><fill>0</fill></PolyStyle><LineStyle><color>ff00ffff</color>"
                    "<width>2</width></LineStyle></Style>" + "".join(marks).replace("<Placemark>", "<Placemark><styleUrl>#s</styleUrl>")
                    + "</Document></kml>\n")


DEFINITIONS = [
    ("Artificial Surface", "Buildings, roads, paved or compacted surfaces, industrial and urban areas, "
     "including vegetation inside them only if the 10 m pixel is mostly built or paved."),
    ("Cultivated Vegetation", "Vegetation managed by people: cropland, plantations, and pastures "
     "(planted or regularly maintained grassland for livestock, typically on cleared forest)."),
    ("Natural Vegetation", "Natural and semi-natural vegetation: closed and open forest, secondary "
     "regrowth, shrubland, natural grassland and savanna (campina/campinarana), and herbaceous or "
     "wooded wetlands, including seasonally flooded vegetation (varzea, igapo)."),
    ("Water", "Open water present most of the year: rivers, lakes, ponds, reservoirs."),
    ("Bare", "Bare soil, sand banks, rock, quarries or mining areas without vegetation. Not a "
     "modelled class in Manaus: label it, it is excluded from the accuracy assessment."),
    ("Unclear", "No usable imagery or cannot be decided; explain in the notes."),
]
RULES = [
    "Label the 10 m square shown in the KML, by the cover that dominates it (more than half).",
    "Do not look at any land-cover map or product (ESA WorldCover, MapBiomas, Dynamic World...).",
    "Use very-high-resolution imagery as close as possible to 2021 (Google Earth historical imagery, "
    "Planet basemaps). Sentinel-2 images only if the VHR image is ambiguous (e.g. seasonal flooding): "
    "then tick 'Sentinel-2 used'.",
    "Confidence: sure = clearly visible; probable = likely but some doubt; unsure = guess.",
    "Record the date of the image used.",
]


def write_sheet(blind, second):
    cols = ["point_id", "lon", "lat", "label", "confidence", "image_source", "image_date",
            "sentinel2_used", "notes"]
    sheet = blind.assign(label="", confidence="", image_source="", image_date="", sentinel2_used="", notes="")[cols]
    second = sheet.iloc[second]
    defs = pd.DataFrame(DEFINITIONS, columns=["label", "definition"])
    rules = pd.DataFrame({"rule": RULES})
    with pd.ExcelWriter(OUT / "interpretation_sheet.xlsx") as w:
        sheet.to_excel(w, sheet_name="interpreter_1", index=False)
        second.to_excel(w, sheet_name="interpreter_2", index=False)
        defs.to_excel(w, sheet_name="class_definitions", index=False)
        rules.to_excel(w, sheet_name="rules", index=False)


if __name__ == "__main__":
    main()

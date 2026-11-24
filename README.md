# geoembeddings-landcover

Random Forest land cover classification (FAO LCCS Level-3, 5 classes) from TESSERA and
AlphaEarth geo-embeddings, for three regions: Bern (Switzerland), Madrid (Spain), Manaus
(Brazil). Code accompanying Timoner et al., "Exploring the potential of geo-embeddings to
produce relevant environmental descriptors for land cover mapping."

This repository contains **code only** — no raster or reference data (too large, and some
sources aren't freely redistributable). See "Data" below for what's needed and where to
get it.

## Structure

- `geoembeddings/` — the core package: config, raster sampling, class-mapping, train/test
  splitting (random and spatial-block), modelling (two-stage hyperparameter search),
  evaluation, and per-region data loading (`geoembeddings/regions/`).
- `run.py` — main CLI: trains/evaluates a region + embedding combination.
- `scripts/` — the additional analyses behind the paper's results and reviewer-response
  appendices (see below for what each one does).
- `LC_classes/` — CSV lookup tables mapping each reference dataset's own class codes
  (GEOSTAT, LUCAS, ESA WorldCover) to the shared 5-class FAO LCCS scheme.

## Data

Not included in this repo (too large, and some sources aren't freely redistributable).
Set `GEOEMBEDDINGS_DATA_ROOT` to a directory laid out as below (defaults to a sibling
`data/` folder if unset). All rasters must be readable by `rasterio`; all CSVs by
`pandas.read_csv`.

**Sources**: TESSERA — https://github.com/ucam-eo/tessera · AlphaEarth — Google Earth
Engine `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` · GEOSTAT (Swiss areal statistics) —
https://www.bfs.admin.ch · LUCAS — https://ec.europa.eu/eurostat/web/lucas · ESA
WorldCover — https://esa-worldcover.org · Copernicus Crop Type —
https://land.copernicus.eu

### Required for the main pipeline (`run.py`)

**`Interlaken/`** (Bern)
- `arealstatistik_2056.csv` — GEOSTAT reference points, `;`-separated. Required columns:
  `RELI` (unique cell id), `E_COORD`, `N_COORD` (EPSG:2056), `FJ` (survey year), `AS_17`
  (raw land-cover code, see `LC_classes/CLASSES_GEOSTAT.csv` for the mapping).
- `EE_exports/embedding_2020_merged.tif` — AlphaEarth, 64 bands, EPSG:4326.
- `tessera/merged_clipped.tif` — TESSERA, 128 bands, EPSG:32632.

**`Madrid/`**
- `LUCAS-2018-Madrid.csv` — LUCAS reference points. Required columns: `POINT_ID`, `LC1`
  (raw land-cover code, see `LC_classes/CLASSES_LUCAS.csv`), `GPS_LONG`, `GPS_LAT`.
- `calibration/GEE.csv` — AlphaEarth features pre-extracted per point (Google Earth
  Engine CSV export). Required columns: `POINT_ID`, plus one column per embedding band
  matching `^A\d{2}$` (e.g. `A00`...`A63`).
- `calibration/tessera.csv` — TESSERA features pre-extracted per point. Required columns:
  `POINT_ID`, plus one column per band matching `^band_\d+$`.
- (Madrid is joined by `POINT_ID` against these precomputed per-point CSVs rather than
  sampled from a raster; `EE_exports/embedding_2018_merged.tif` and
  `tessera/merged_clipped.tif` are only needed if you want to regenerate the CSVs yourself.)

**`Manaus/`**
- `observations/ESA_WorldCover_2021_manaus.tif` — ESA WorldCover 2021, used as the
  reference (single-band, codes per `LC_classes/CLASSES_ESA.csv`).
- `EE_exports/embedding_2021_merged.tif` — AlphaEarth, 64 bands, EPSG:4326.
- `tessera/merged_clipped.tif` — TESSERA, 128 bands, EPSG:32721.

### Additional data for `scripts/`

- `run_bern_temporal.py`, `run_region_control.py` — **`Interlaken/EE_exports_2021/embedding_2021_merged.tif`**
  (AlphaEarth 2021, same format as above but a different survey year).
- `run_region_control.py` — **`Interlaken/ESA/ESA_WorldCover_2021.tif`**,
  **`Madrid/ESA/ESA_WorldCover_2021.tif`** (ESA WorldCover 2021 for Bern/Madrid, used as
  an alternative calibration reference), **`Madrid/EE_exports_2021/embedding_2021_merged.tif`**
  (AlphaEarth 2021 for Madrid).
- `run_copernicus_leak_free.py` — **`Interlaken/geostat_all_2020.csv`** (full,
  unfiltered GEOSTAT dataset, same columns as `arealstatistik_2056.csv` above), and
  **`Interlaken/copernicus/copernicus_crop_binary_4326.tif`** (Copernicus Crop Type,
  reprojected to EPSG:4326, binary cultivated/non-cultivated).

- `run_s2s1_baseline.py`, `run_manaus_validation_sample.py`, `run_manaus_validation_accuracy.py` —
  **`<Region>/s2s1_baseline/s2s1_<year>.tif`** (Sentinel-2/1 feature stack from
  `run_s2s1_baseline_export.py`; 2020 for Bern, 2018 for Madrid, 2021 for Manaus).
- `run_reference_swap.py`, `run_landscape_complexity.py` — the ESA WorldCover 2021 rasters
  of Bern and Madrid listed above (`<Region>/ESA/ESA_WorldCover_2021.tif`).
- `run_manaus_validation_accuracy.py` — the photo-interpreted labels (CSV exported from the
  labelling page: `point_id`, `label`, `confidence`, `sentinel2_used`, `image_date`).

## Install

```bash
pip install -e .
```

## Usage

Main pipeline (trains + evaluates one region/embedding combination):

```bash
python run.py --region bern --embedding alphaearth --cv spatial_block
python run.py --region all --embedding both --cv spatial_block
```

`--cv spatial_block` (2 km tiles, holds out whole spatial blocks) is the validated,
recommended setting; `--cv random` reproduces the original random-split baseline.

### `scripts/`

| Script | What it does |
|---|---|
| `run_spatial_block_shared.py` | Official spatial-block training for Bern/Manaus, using a shared, point-intersected calibration table so TESSERA and AlphaEarth are evaluated on identical points (needed for the paired significance test below). |
| `run_uncertainty.py` | Bootstrap confidence intervals (F1, OA) and a paired McNemar test between TESSERA and AlphaEarth, per region. With `--source spatial_block --bootstrap block`, whole 2 km spatial blocks are resampled and McNemar is replaced by a paired block bootstrap (writes the shared `test_predictions.csv` used by the scripts below). |
| `run_region_control.py` | Retrains Bern/Madrid using ESA WorldCover as the calibration reference instead of GEOSTAT/LUCAS, to test whether cross-region accuracy differences reflect the reference dataset rather than land cover complexity. |
| `run_bern_temporal.py` | Bern sensitivity test: reference points matched to their own survey year's embedding, instead of all years matched to a single embedding year. |
| `run_bern_single_year_test.py` | Bern sensitivity test: single-year vs. multi-year reference sampling. |
| `run_manaus_grassland_sensitivity.py` | Manaus sensitivity test: ESA WorldCover's Grassland class mapped to Natural Vegetation instead of Cultivated Vegetation. |
| `run_copernicus_leak_free.py` | Bern cultivated-area comparison against the Copernicus Crop Type product, with training points explicitly excluded from evaluation. |
| `build_review_figures.py` | Parses all `classification_report.txt` outputs into tidy tables (`results/review_figures/`) for the R plotting scripts. |
| `plots_spatial_block.R`, `plots_figure8.R` | Figure generation (run after `build_review_figures.py`, from the repo root). |

Additional analyses of the second revision:

| Script | What it does |
|---|---|
| `run_block_size_sensitivity.py` | Confidence intervals and TESSERA vs AlphaEarth tests with individual points or 2 / 10 / 20 km blocks resampled; McNemar vs paired block bootstrap. |
| `run_s2s1_baseline_export.py` | Google Earth Engine export of a conventional Sentinel-2/1 feature stack (37 bands) on the TESSERA grid of each region. Requires `earthengine-api` and `GEOEMBEDDINGS_EE_PROJECT` (your Earth Engine cloud project). |
| `run_s2s1_baseline.py` | Random Forest baseline on the Sentinel-2/1 features, same points, spatial-block split and tuning as the geo-embedding models, with paired block-bootstrap comparisons. |
| `run_manaus_validation_sample.py` | Stratified random sample of 400 independent validation points in Manaus (strata = ESA WorldCover classes, at least 300 m from calibration points). |
| `build_manaus_labelling_html.py`, `manaus_label_template.html` | Standalone photo-interpretation pages for these points (Esri World Imagery Wayback, image closest to 2021; needs an internet connection). |
| `run_manaus_validation_accuracy.py` | Accuracy of the Manaus maps (TESSERA, AlphaEarth, Sentinel-2/1 baseline, ESA WorldCover) against the interpreted points, with stratified estimators: `python run_manaus_validation_accuracy.py <labels.csv>`. |
| `run_manaus_grassland_validation.py` | Same assessment with ESA WorldCover Grassland assigned to Natural instead of Cultivated Vegetation (uses the models of `run_manaus_grassland_sensitivity.py`). |
| `run_reference_swap.py` | Bern/Madrid models calibrated with ESA WorldCover instead of GEOSTAT/LUCAS, evaluated on the same in situ test points against both label sets. |
| `run_landscape_complexity.py` | Landscape metrics (edge density, patch size, local heterogeneity) and accuracy as a function of local heterogeneity. |
| `run_descriptors.py` | Bern six-class model with glaciers and permanent snow as a separate class; also an exploratory comparison of direct classification with separately modelled LCCS dichotomous-phase descriptors (not reported in the paper). |
| `build_figure8_r2_data.py`, `plots_figure8_r2.R` | Data and plot of the revised Figure 8 (reference swap and heterogeneity). |

All scripts read `GEOEMBEDDINGS_DATA_ROOT` (input) and write under
`GEOEMBEDDINGS_RESULTS_ROOT` (output, defaults to `results/`).

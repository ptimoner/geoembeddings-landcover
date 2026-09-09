# geoembeddings-landcover

Random Forest land cover classification (FAO LCCS Level-3, 5 classes) from TESSERA and
AlphaEarth geo-embeddings, for three regions: Bern (Switzerland), Madrid (Spain), Manaus
(Brazil). Code accompanying Timoner et al., "Exploring the potential of geo-embeddings...
for land cover mapping."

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
  (GEOSTAT, LUCAS, ESA WorldCover, MapBiomas) to the shared 5-class FAO LCCS scheme.

## Data

Not included in this repo. Set the environment variable `GEOEMBEDDINGS_DATA_ROOT` to a
directory containing one subfolder per region (`Interlaken/`, `Madrid/`, `Manaus/`) with
the geo-embedding rasters (TESSERA, AlphaEarth) and reference datasets (GEOSTAT, LUCAS,
ESA WorldCover) for that region — see `geoembeddings/regions/*.py` for the exact expected
filenames and paths. If unset, it defaults to a sibling `data/` folder.

- TESSERA embeddings: https://github.com/ucam-eo/tessera
- AlphaEarth embeddings: Google Earth Engine `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`
- GEOSTAT (Swiss areal statistics): https://www.bfs.admin.ch
- LUCAS: https://ec.europa.eu/eurostat/web/lucas
- ESA WorldCover: https://esa-worldcover.org
- MapBiomas: https://mapbiomas.org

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
| `run_uncertainty.py` | Bootstrap confidence intervals (F1, OA) and a paired McNemar test between TESSERA and AlphaEarth, per region. |
| `run_region_control.py` | Retrains Bern/Madrid using ESA WorldCover as the calibration reference instead of GEOSTAT/LUCAS, to test whether cross-region accuracy differences reflect the reference dataset rather than land cover complexity. |
| `run_bern_temporal.py` | Bern sensitivity test: reference points matched to their own survey year's embedding, instead of all years matched to a single embedding year. |
| `run_bern_single_year_test.py` | Bern sensitivity test: single-year vs. multi-year reference sampling. |
| `run_manaus_grassland_sensitivity.py` | Manaus sensitivity test: ESA WorldCover's Grassland class mapped to Natural Vegetation instead of Cultivated Vegetation. |
| `run_manaus_mapbiomas.py`, `diagnose_cultivated_confusion.py` | Cross-check Manaus predictions against MapBiomas as an independent-ish reference. |
| `run_esa_vs_mapbiomas.py` | Model-free baseline: ESA WorldCover vs. MapBiomas agreement, for interpreting the check above. |
| `run_copernicus_leak_free.py` | Bern cultivated-area comparison against the Copernicus Crop Type product, with training points explicitly excluded from evaluation. |
| `build_review_figures.py` | Parses all `classification_report.txt` outputs into tidy tables (`results/review_figures/`) for the R plotting scripts. |
| `plots_spatial_block.R`, `plots_figure8.R` | Figure generation (run after `build_review_figures.py`, from the repo root). |

All scripts read `GEOEMBEDDINGS_DATA_ROOT` (input) and write under
`GEOEMBEDDINGS_RESULTS_ROOT` (output, defaults to `results/`).

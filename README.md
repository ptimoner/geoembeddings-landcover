# geoembeddings-landcover

Code accompanying Timoner et al., "Exploring the potential of geo-embeddings for land cover
mapping".

Random Forest classification of five land cover classes derived from the FAO LCCS Level 3
classes (Artificial Surfaces, Cultivated Vegetation, Natural Vegetation, Bare Areas, Water)
from TESSERA and AlphaEarth geo-embeddings, in three regions: Bern (Switzerland, GEOSTAT
reference), Madrid (Spain, LUCAS reference) and Manaus (Brazil, ESA WorldCover reference).
All models use a spatial-block design: reference points are grouped in 2 km × 2 km blocks,
whole blocks are held out for testing (20%), hyperparameters are tuned by cross-validation
grouped by block, and confidence intervals are obtained by resampling the test blocks.

The repository contains **code only**: the rasters and reference datasets are too large to
host and some cannot be redistributed. See [Data](#data).

## Structure

- `geoembeddings/`: core package: configuration, raster sampling, class mapping, sampling,
  spatial-block splitting, two-stage Random Forest tuning, evaluation, block bootstrap, and
  the loading of each region's reference data (`geoembeddings/regions/`).
- `run.py`: trains and evaluates the models of one region and geo-embedding.
- `scripts/`: the analyses and figures of the article (see [Reproducing the article](#reproducing-the-article)).
- `LC_classes/`: correspondence between the classes of GEOSTAT, LUCAS and ESA WorldCover and
  the five classes (Table 1 of the article).

## Install

```bash
pip install -e .
```

R (with `readxl`, `ggplot2`, `dplyr`, `tidyr`, `ggpubr`, `cowplot`, `colorspace`) is needed
for the figure scripts, and `earthengine-api` for the Sentinel-1/2 export.

Inputs are read from `GEOEMBEDDINGS_DATA_ROOT` (default: `data/`) and outputs written under
`GEOEMBEDDINGS_RESULTS_ROOT` (default: `results/`). Run the Python scripts from `scripts/`
and the R scripts from the repository root.

## Reproducing the article

Run in this order; later steps use the outputs of earlier ones.

| Step | Article | Script(s) |
|---|---|---|
| 1. Geo-embedding models | Section 2.4.1, Table 3, Figures 3–7 | `scripts/run_spatial_block_shared.py --region bern` and `--region manaus` (TESSERA and AlphaEarth fitted and tested on identical points); `python run.py --region madrid --embedding both` |
| 2. Confidence intervals and TESSERA vs AlphaEarth test | Sections 2.4.1 and 3.1, Table 3 | `run_uncertainty.py` (2 km block bootstrap and paired block bootstrap; writes the test predictions used by steps 3, 7 and 9) |
| 3. Sensitivity to the block size | Sections 2.4.1 and 3.1 | `run_block_size_sensitivity.py` (individual points, 2 km and 20 km blocks; 10 km is also computed) |
| 4. Multi-year vs single-year sampling in Bern | Section 2.4.1 | `run_bern_single_year_test.py` |
| 5. Independent validation in Manaus | Sections 2.4.2 and 3.2, Appendix II | `run_manaus_validation_sample.py` (400 points, 100 per stratum, ≥ 300 m from calibration points); `build_manaus_labelling_html.py` with `manaus_label_template.html` (photo-interpretation page on Esri World Imagery Wayback); `run_manaus_validation_accuracy.py <labels.csv>` (stratified estimators, paired bootstrap) |
| 6. Grassland assignment in Manaus | Sections 2.3.1 and 3.2 | `run_manaus_grassland_sensitivity.py` (models with ESA WorldCover Grassland assigned to Natural Vegetation), then `run_manaus_grassland_validation.py` (both assignments against the validation points) |
| 7. Reference data and landscape complexity | Sections 2.4.3 and 3.3, Figure 8, Appendix III | `run_reference_swap.py` (Bern and Madrid models calibrated with ESA WorldCover, evaluated on the in situ test points); `run_landscape_complexity.py` (landscape metrics, accuracy by local heterogeneity, standardised accuracy); `run_landscape_sensitivity.py` (reference class as covariate, 50 m and 200 m windows); `build_figure8_r2_data.py` then `plots_figure8_r2.R` (Figure 8) |
| 8. Comparison with the Copernicus Crop Type product | Sections 2.4.4 and 3.4 | `run_copernicus_leak_free.py` (Bern, GEOSTAT points not used for calibration) |
| 9. Sentinel-1/2 baseline | Sections 2.4.5 and 3.5, Appendix IV | `run_s2s1_baseline_export.py <region>` (37 features on the TESSERA grid, from Google Earth Engine; set `GEOEMBEDDINGS_EE_PROJECT`), then `run_s2s1_baseline.py` |
| 10. Figures 3 and 4 | Section 3.1 | `build_review_figures.py`, then `plots_spatial_block.R` |

Figures 1, 2 and 5–7 (study areas, workflow, geo-embedding and land cover maps) were
produced in a GIS from the outputs of step 1 and are not scripted here. The selected
hyperparameters of all models (Appendix IV) are written by steps 1 and 9
(`best_hyperparameters_stage{1,2}.txt`).

## Data

Laid out under `GEOEMBEDDINGS_DATA_ROOT` as below. Rasters must be readable by `rasterio`
and tables by `pandas`.

**Sources**: TESSERA (https://github.com/ucam-eo/tessera, via GeoTessera) · AlphaEarth
(Google Earth Engine, `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`) · GEOSTAT, Swiss land use
statistics (https://www.bfs.admin.ch) · LUCAS 2018 (https://ec.europa.eu/eurostat/web/lucas)
· ESA WorldCover 2021 (https://esa-worldcover.org) · Copernicus Crop Types
(https://land.copernicus.eu).

### Geo-embedding models (steps 1–2)

**`Interlaken/`** (Bern, 2020 geo-embeddings)
- `arealstatistik_2056.csv`: GEOSTAT points, `;`-separated, with `RELI` (cell id),
  `E_COORD`, `N_COORD` (EPSG:2056), `FJ` (survey year) and `AS_17` (class code, see
  `LC_classes/CLASSES_GEOSTAT.csv`).
- `EE_exports/embedding_2020_merged.tif`: AlphaEarth, 64 bands, EPSG:4326.
- `tessera/merged_clipped.tif`: TESSERA, 128 bands, EPSG:32632.

**`Madrid/`** (2018 geo-embeddings)
- `LUCAS-2018-Madrid.csv`: LUCAS points with `POINT_ID`, `LC1` (class code, see
  `LC_classes/CLASSES_LUCAS.csv`), `GPS_LONG`, `GPS_LAT`.
- `calibration/GEE.csv` and `calibration/tessera.csv`: AlphaEarth (`A00`–`A63`) and TESSERA
  (`band_1`–`band_128`) values extracted at each `POINT_ID`.
- `EE_exports/embedding_2018_merged.tif` and `tessera/merged_clipped.tif`: only needed to
  predict the maps.

**`Manaus/`** (2021 geo-embeddings)
- `observations/ESA_WorldCover_2021_manaus.tif`: ESA WorldCover 2021, the reference (codes
  in `LC_classes/CLASSES_ESA.csv`).
- `EE_exports/embedding_2021_merged.tif`: AlphaEarth, 64 bands, EPSG:4326.
- `tessera/merged_clipped.tif`: TESSERA, 128 bands, EPSG:32721.

### Other analyses

- Steps 5 and 9: `<Region>/s2s1_baseline/s2s1_<year>.tif`, the Sentinel-1/2 feature stack
  written by `run_s2s1_baseline_export.py` (2020 for Bern, 2018 for Madrid, 2021 for Manaus).
- Step 5: the photo-interpreted labels, as exported from the labelling page (`point_id`,
  `label`, `confidence`, `sentinel2_used`, `image_date`).
- Step 7: `Interlaken/ESA/ESA_WorldCover_2021.tif` and `Madrid/ESA/ESA_WorldCover_2021.tif`.
- Step 8: `Interlaken/geostat_all_2020.csv` (all GEOSTAT points of the region, same columns
  as `arealstatistik_2056.csv`) and `Interlaken/copernicus/copernicus_crop_binary_4326.tif`
  (Copernicus Crop Types 2020 aggregated to cultivated / not cultivated, EPSG:4326).

## Reproducibility

A single random seed (`random_state = 42`) is used for sampling, train/test splitting,
cross-validation folds and Random Forest fitting; the Manaus validation sample uses seed
2026. Spatial blocks are defined in EPSG:2056 (Bern), EPSG:32630 (Madrid) and EPSG:32721
(Manaus).

## License

The code is released under the MIT License (see `LICENSE`).

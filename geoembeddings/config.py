import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

THIS_FILE = Path(__file__).resolve()
PACKAGE_DIR = THIS_FILE.parent           # .../geoembeddings-landcover/geoembeddings
REPO_ROOT = PACKAGE_DIR.parent           # .../geoembeddings-landcover

# This repo ships code only, not the underlying rasters/reference datasets (too large,
# some not freely redistributable - see README for sources). Point GEOEMBEDDINGS_DATA_ROOT
# at wherever you've downloaded those into a matching directory layout (Interlaken/,
# Madrid/, Manaus/ subfolders). Defaults to a sibling `data/` directory for convenience.
DATA_ROOT = Path(os.environ.get("GEOEMBEDDINGS_DATA_ROOT", REPO_ROOT / "data"))

RESULTS_ROOT = Path(os.environ.get("GEOEMBEDDINGS_RESULTS_ROOT", REPO_ROOT / "results"))
LC_CLASSES_DIR = REPO_ROOT / "LC_classes"


@dataclass(frozen=True)
class EmbeddingConfig:
    name: str
    raster_path: Path
    n_bands: int
    # Madrid only: features come from a precomputed per-point CSV instead of
    # sampling `raster_path` directly, since the reference data is a point
    # survey (LUCAS) rather than a wall-to-wall raster.
    feature_csv: Optional[Path] = None
    feature_col_pattern: Optional[str] = None


@dataclass(frozen=True)
class RegionConfig:
    name: str
    class_table: Path
    embeddings: dict
    # Budget for stratified subsampling of the reference points before
    # train/test split and model fitting. None = use all available points.
    n_sample: Optional[int] = None
    rare_class_min_count: Optional[int] = None
    rare_class_min_frac: Optional[float] = None
    # Projected (metres) CRS used only for spatial-block train/test splitting.
    metric_epsg: int = 4326
    random_state: int = 42

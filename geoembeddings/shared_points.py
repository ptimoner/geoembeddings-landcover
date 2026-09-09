"""Build a per-embedding feature table intersected on point_id, for regions that expose
`build_shared_calibration_table()`/`extract_features()` (currently bern, manaus).

Why this exists: a shared *candidate* table (build_shared_calibration_table) still gets
filtered independently per embedding inside `extract_features` (each raster has its own
real nodata gaps - typically a ~1-point difference). That's enough to make
StratifiedGroupKFold's block-to-fold assignment diverge substantially between embeddings
(observed paired-test coverage as low as 17% for Manaus even with a 99.99%-overlapping
candidate pool). The fix is to extract both embeddings' tables first, then intersect on
point_id (drop any point that's nodata in *either* embedding) before either embedding is
split - so both embeddings see an identical point/row sequence into the splitter.

Single source of truth: both the official spatial-block training script
(run_spatial_block_shared.py, which produces the numbers reported in Table 3) and the
bootstrap CI / paired-significance script (run_uncertainty.py) call this same function,
so their splits can't silently diverge the way they did before this fix (see README.md:
Manaus/AlphaEarth's official classification_report showed macro-F1=0.88 while the CI
script's own bootstrap mean was 0.929, a gap far outside normal bootstrap noise, traced to
exactly this inconsistency).
"""


def build_intersected_tables(region_module):
    """Returns ({embedding_name: (table, band_cols)}, n_shared_candidates, n_common)."""
    shared_table = region_module.build_shared_calibration_table()

    tables = {}
    for embedding_name in region_module.EMBEDDINGS:
        tables[embedding_name] = region_module.extract_features(embedding_name, shared_table)

    common_ids = set.intersection(*(set(t["point_id"]) for t, _ in tables.values()))

    result = {}
    for embedding_name, (table, band_cols) in tables.items():
        table = table[table["point_id"].isin(common_ids)].reset_index(drop=True)
        result[embedding_name] = (table, band_cols)

    return result, len(shared_table), len(common_ids)

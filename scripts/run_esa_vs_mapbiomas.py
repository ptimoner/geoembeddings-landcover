"""Baseline anchor for the Manaus circularity check: how much do ESA WorldCover and
MapBiomas disagree with EACH OTHER, independent of any model? No modeling at all - pure
label-vs-label, same style as the Bern GEOSTAT-vs-ESA-WorldCover check.

Why this is needed (not just "another comparison"): run_manaus_mapbiomas.py showed our
trained models disagree with MapBiomas noticeably more than they disagree with ESA
WorldCover (their own training reference) - but that alone doesn't tell us whether this
reflects the model overfitting to ESA WorldCover's specific errors (the circularity
concern), or simply that ESA WorldCover and MapBiomas disagree with each other by a
similar amount regardless of any model, or that MapBiomas itself is a noisier reference
for this region. This script provides the missing anchor point: if ESA-WorldCover-vs-
MapBiomas (no model) disagreement is *similar* to our model's disagreement with
MapBiomas, the model is just faithfully reproducing its training reference, not
overfitting to it beyond what the two products naturally disagree on anyway. If the
model disagrees with MapBiomas *more* than the two products disagree with each other,
that's the actual concerning signal.

Reuses the identical sampled points from run_manaus_mapbiomas.py (same random_state) for
a direct, apples-to-apples comparison against those results.

Output: results/v2/mapbiomas_check/esa_vs_mapbiomas_col{11,4}/classification_report.txt
"""
import pandas as pd
from sklearn.metrics import classification_report

from geoembeddings import classes as cls_mod
from geoembeddings import raster_utils as ru
from geoembeddings.config import DATA_ROOT, LC_CLASSES_DIR, RESULTS_ROOT
from run_manaus_mapbiomas import CLASS_TABLE, sample_mapbiomas_points

ESA_RASTER = DATA_ROOT / "Manaus" / "observations" / "ESA_WorldCover_2021_manaus.tif"
ESA_CLASS_TABLE = LC_CLASSES_DIR / "CLASSES_ESA.csv"


def run(collection):
    print(f"\n{'='*60}\nESA WorldCover vs MapBiomas Collection {collection} (no model)\n{'='*60}")
    out_dir = RESULTS_ROOT / "v2" / "mapbiomas_check" / f"esa_vs_mapbiomas_col{collection}"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = sample_mapbiomas_points(collection=collection)
    mb_mapping = cls_mod.load_class_mapping(CLASS_TABLE)
    df = cls_mod.apply_class_mapping(df, "mapbiomas_code", mb_mapping, out_col="mapbiomas_value")
    df = df[df["mapbiomas_value"].notna()].reset_index(drop=True)

    df_in = ru.filter_points_in_raster(df, "lon", "lat", ESA_RASTER)
    samples, _ = ru.sample_raster_at_points(ESA_RASTER, df_in["lon"], df_in["lat"])
    df_in = df_in.reset_index(drop=True)
    df_in["esa_code"] = samples[:, 0]

    esa_mapping = cls_mod.load_class_mapping(ESA_CLASS_TABLE)
    df_in = cls_mod.apply_class_mapping(df_in, "esa_code", esa_mapping, out_col="esa_value")
    df_in = df_in[df_in["esa_value"].notna()].reset_index(drop=True)
    print(f"Points with both a MapBiomas and ESA WorldCover class: {len(df_in)}")

    report = classification_report(df_in["mapbiomas_value"], df_in["esa_value"])
    print(report)
    (out_dir / "classification_report.txt").write_text(
        f"ESA WorldCover vs MapBiomas Collection {collection} (MapBiomas as reference, no model)\n"
        "=================================================================================\n\n"
        + report
    )
    return report


def main():
    for collection in ("11", "4"):
        run(collection)


if __name__ == "__main__":
    main()

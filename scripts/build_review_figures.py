"""Tables for Figures 3 and 4 of the article (plots_spatial_block.R).

Parses the classification_report.txt of the six spatial-block models
(results/v2/spatial_block/<region>/<embedding>/) into one tidy table (Category, ROI,
Embedding, Precision, Recall, F1-score, Support, Accuracy), with explicit empty rows for
classes not modelled in a region (Water in Madrid, Bare Areas in Manaus).

Output: results/v2/review_figures/results_for_R.xlsx (sheet "Sheet1") and results_long.csv
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from geoembeddings.config import RESULTS_ROOT

ROI_LABELS = {"bern": "Bern", "madrid": "Madrid", "manaus": "Manaus"}
EMB_LABELS = {"tessera": "TESSERA", "alphaearth": "AlphaEarth"}
OUT_DIR = RESULTS_ROOT / "v2" / "review_figures"


def parse_classification_report(path):
    """Returns (rows, accuracy) where rows is a list of dicts per class + macro/weighted avg."""
    text = Path(path).read_text()
    rows = []
    accuracy = None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("precision") or line.startswith("Classification") or set(line) == {"="}:
            continue
        # Class label can be a plain int (Bern/Manaus, e.g. "1") or a float (Madrid, "1.0")
        m = re.match(r"^(\d+)(?:\.0)?\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)$", line)
        if m:
            cls, p, r, f1, support = m.groups()
            rows.append({"Category": f"Cat{cls}", "Precision": float(p), "Recall": float(r),
                         "F1-score": float(f1), "Support": int(support)})
            continue
        m = re.match(r"^accuracy\s+([\d.]+)\s+(\d+)$", line)
        if m:
            accuracy = float(m.group(1))
            continue
        m = re.match(r"^macro avg\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)$", line)
        if m:
            p, r, f1, support = m.groups()
            rows.append({"Category": "Avg", "Precision": float(p), "Recall": float(r),
                         "F1-score": float(f1), "Support": int(support)})
            continue
        m = re.match(r"^weighted avg\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)$", line)
        if m:
            p, r, f1, support = m.groups()
            rows.append({"Category": "Avg_w", "Precision": float(p), "Recall": float(r),
                         "F1-score": float(f1), "Support": int(support)})
            continue
    return rows, accuracy


def build_long_table():
    records = []
    for region_key, region_label in ROI_LABELS.items():
        for emb_key, emb_label in EMB_LABELS.items():
            path = RESULTS_ROOT / "v2" / "spatial_block" / region_key / emb_key / "classification_report.txt"
            if not path.exists():
                print(f"  MISSING: {path}")
                continue
            rows, accuracy = parse_classification_report(path)
            for row in rows:
                records.append({"ROI": region_label, "Embedding": emb_label, **row, "Accuracy": accuracy})
            records.append({"ROI": region_label, "Embedding": emb_label, "Category": "Overall",
                            "Precision": np.nan, "Recall": np.nan, "F1-score": np.nan,
                            "Support": np.nan, "Accuracy": accuracy})
    return densify_categories(pd.DataFrame.from_records(records))


def densify_categories(df):
    """Ensure every (ROI, Embedding) group has a row for all 5 classes (Cat1..Cat5),
    with explicit NaN for classes that don't apply there (e.g. Madrid has no Water,
    Manaus has no Bare Area) - otherwise geom_tile in R just leaves those cells blank
    (background showing through) instead of grey (na.value), since there's no row to
    apply na.value to at all.
    """
    cat_rows = df[df["Category"].str.startswith("Cat")]
    other_rows = df[~df["Category"].str.startswith("Cat")]
    all_cats = [f"Cat{i}" for i in range(1, 6)]
    dense_parts = []
    for (roi, emb), group in cat_rows.groupby(["ROI", "Embedding"]):
        accuracy = group["Accuracy"].iloc[0]
        existing = set(group["Category"])
        dense_parts.append(group)
        for cat in all_cats:
            if cat not in existing:
                dense_parts.append(pd.DataFrame([{
                    "ROI": roi, "Embedding": emb, "Category": cat,
                    "Precision": np.nan, "Recall": np.nan, "F1-score": np.nan,
                    "Support": np.nan, "Accuracy": accuracy,
                }]))
    return pd.concat([pd.concat(dense_parts, ignore_index=True), other_rows], ignore_index=True)


def save_tables(df):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "results_long.csv", index=False)
    with pd.ExcelWriter(OUT_DIR / "results_for_R.xlsx", engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Sheet1", index=False)
    print(f"Saved {OUT_DIR / 'results_for_R.xlsx'} (input of plots_spatial_block.R)")


def main():
    save_tables(build_long_table())


if __name__ == "__main__":
    main()

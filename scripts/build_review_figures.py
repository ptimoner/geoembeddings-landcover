"""Parses classification_report.txt files into the same tidy shape as your existing
results.xlsx (Sheet1: Category, ROI, Embedding, Precision, Recall, F1-score, Support,
Accuracy), for both the random-split baseline and the new spatial-block results, then
generates:
  1. results_intermediate.xlsx / .csv - same shape as Sheet1, plus a `CV` column
     (random / spatial_block) - can be fed into plots.R almost as-is (point `path` at the
     new file; the CV column can be used as a facet/filter if wanted).
  2. spatial_vs_random_comparison.png - the key new figure for RSASE-D Major #3: OA and
     macro-F1, per region/embedding, random-split vs spatial-block, paired bars.
  3. figure4_style_tiles_spatial_block.png - same tile/heatmap layout as your existing
     Figure 4, but for spatial-block results (for the supplement or as a Figure 4
     replacement, depending on how you want to frame it).

Output: results/v2/review_figures/
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geoembeddings.config import RESULTS_ROOT

CAT_LABELS = {
    "1": "Artificial Surface",
    "2": "Cultivated Vegetation",
    "3": "Natural Vegetation",
    "4": "Bare Area",
    "5": "Water",
}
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
    for cv_name, cv_dir in [("random", "v1"), ("spatial_block", "v2/spatial_block")]:
        for region_key, region_label in ROI_LABELS.items():
            for emb_key, emb_label in EMB_LABELS.items():
                path = RESULTS_ROOT / cv_dir / region_key / emb_key / "classification_report.txt"
                if not path.exists():
                    print(f"  MISSING: {path}")
                    continue
                rows, accuracy = parse_classification_report(path)
                for row in rows:
                    records.append({
                        "CV": cv_name, "ROI": region_label, "Embedding": emb_label,
                        **row, "Accuracy": accuracy,
                    })
                records.append({
                    "CV": cv_name, "ROI": region_label, "Embedding": emb_label,
                    "Category": "Overall", "Precision": np.nan, "Recall": np.nan,
                    "F1-score": np.nan, "Support": np.nan, "Accuracy": accuracy,
                })
    df = pd.DataFrame.from_records(records)
    return densify_categories(df)


def densify_categories(df):
    """Ensure every (CV, ROI, Embedding) group has a row for all 5 classes (Cat1..Cat5),
    with explicit NaN for classes that don't apply there (e.g. Madrid has no Water,
    Manaus has no Bare Area) - otherwise geom_tile in R just leaves those cells blank
    (background showing through) instead of grey (na.value), since there's no row to
    apply na.value to at all.
    """
    cat_rows = df[df["Category"].str.startswith("Cat")]
    other_rows = df[~df["Category"].str.startswith("Cat")]
    all_cats = [f"Cat{i}" for i in range(1, 6)]
    dense_parts = []
    for (cv, roi, emb), group in cat_rows.groupby(["CV", "ROI", "Embedding"]):
        accuracy = group["Accuracy"].iloc[0]
        existing = set(group["Category"])
        dense_parts.append(group)
        for cat in all_cats:
            if cat not in existing:
                dense_parts.append(pd.DataFrame([{
                    "CV": cv, "ROI": roi, "Embedding": emb, "Category": cat,
                    "Precision": np.nan, "Recall": np.nan, "F1-score": np.nan,
                    "Support": np.nan, "Accuracy": accuracy,
                }]))
    return pd.concat([pd.concat(dense_parts, ignore_index=True), other_rows], ignore_index=True)


def save_intermediate(df):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "results_intermediate.csv", index=False)
    with pd.ExcelWriter(OUT_DIR / "results_intermediate.xlsx", engine="openpyxl") as writer:
        df[df["CV"] == "random"].drop(columns="CV").to_excel(writer, sheet_name="Sheet1", index=False)
        df[df["CV"] == "spatial_block"].drop(columns="CV").to_excel(writer, sheet_name="SpatialBlock", index=False)
        df.to_excel(writer, sheet_name="Combined_long", index=False)
    print(f"Saved {OUT_DIR / 'results_intermediate.csv'} and .xlsx "
          f"(Sheet1=random/baseline, SpatialBlock=new, Combined_long=both with CV column)")

    # plots_spatial_block.R reads a file named exactly this, sheet "Sheet1" - regenerated
    # here every run so it can never silently go stale relative to results_intermediate.xlsx
    # the way a one-off manual copy did (caught 2026-09-03: this file still had pre-fix
    # Bern/Manaus numbers hours after the retrain fix had already landed everywhere else).
    with pd.ExcelWriter(OUT_DIR / "results_for_R.xlsx", engine="openpyxl") as writer:
        df[df["CV"] == "spatial_block"].drop(columns="CV").to_excel(writer, sheet_name="Sheet1", index=False)
    print(f"Saved {OUT_DIR / 'results_for_R.xlsx'} (Sheet1=spatial_block, for plots_spatial_block.R)")


def plot_comparison(df):
    """Key new figure for Major #3: OA and macro-F1, random-split vs spatial-block."""
    d = df[df["Category"].isin(["Overall", "Avg"])].copy()
    oa = d[d["Category"] == "Overall"][["CV", "ROI", "Embedding", "Accuracy"]].drop_duplicates()
    f1 = d[d["Category"] == "Avg"][["CV", "ROI", "Embedding", "F1-score"]].drop_duplicates()

    rois = ["Bern", "Madrid", "Manaus"]
    embs = ["TESSERA", "AlphaEarth"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for ax, (metric_df, metric_col, title) in zip(
        axes, [(oa, "Accuracy", "Overall Accuracy"), (f1, "F1-score", "Macro-averaged F1-score")]
    ):
        x = np.arange(len(rois) * len(embs))
        labels = [f"{r}\n{e}" for r in rois for e in embs]
        width = 0.35
        random_vals = []
        sb_vals = []
        for r in rois:
            for e in embs:
                rv = metric_df[(metric_df.ROI == r) & (metric_df.Embedding == e) & (metric_df.CV == "random")]
                sv = metric_df[(metric_df.ROI == r) & (metric_df.Embedding == e) & (metric_df.CV == "spatial_block")]
                random_vals.append(rv[metric_col].values[0] if len(rv) else np.nan)
                sb_vals.append(sv[metric_col].values[0] if len(sv) else np.nan)
        ax.bar(x - width / 2, random_vals, width, label="Random split", color="#7ee867")
        ax.bar(x + width / 2, sb_vals, width, label="Spatial block", color="#008080")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.set_ylabel("Score")
        for xi, v in zip(x - width / 2, random_vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)
        for xi, v in zip(x + width / 2, sb_vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)
    axes[0].legend(loc="lower right", fontsize=9)
    fig.suptitle("Random-split vs. spatial-block cross-validation", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path = OUT_DIR / "spatial_vs_random_comparison.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_figure3_style(df, cv_name, out_name):
    """Same layout as the existing Figure 3: (A) boxplot by ROI, (B) boxplot by Embedding,
    both faceted by metric, per-class values as jittered points. Spatial-block only -
    this REPLACES the original Figure 3, not a companion to it.
    """
    d = df[(df["CV"] == cv_name) & (df["Category"].str.startswith("Cat"))].copy()
    metrics = ["Precision", "Recall", "F1-score"]
    rois = ["Bern", "Madrid", "Manaus"]
    embs = ["TESSERA", "AlphaEarth"]
    roi_colors = {"Bern": "#333333", "Madrid": "#808080", "Manaus": "#cccccc"}

    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    for j, metric in enumerate(metrics):
        # Panel A (row 0): by ROI
        ax = axes[0, j]
        data_by_roi = [d.loc[d.ROI == r, metric].dropna().values for r in rois]
        bp = ax.boxplot(data_by_roi, positions=range(len(rois)), widths=0.5,
                         patch_artist=True, showfliers=False)
        for patch, r in zip(bp["boxes"], rois):
            patch.set_facecolor(roi_colors[r])
            patch.set_alpha(0.8)
        for i, r in enumerate(rois):
            vals = d.loc[d.ROI == r, metric].dropna().values
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals, alpha=0.6, s=15, color="black")
        ax.set_xticks(range(len(rois)))
        ax.set_xticklabels(rois, rotation=45, ha="right")
        ax.set_title(metric)
        ax.set_ylim(0, 1.05)
        if j == 0:
            ax.set_ylabel("Score\n(A) by Region")

        # Panel B (row 1): by Embedding
        ax = axes[1, j]
        data_by_emb = [d.loc[d.Embedding == e, metric].dropna().values for e in embs]
        ax.boxplot(data_by_emb, positions=range(len(embs)), widths=0.5,
                   patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor="white"))
        for i, e in enumerate(embs):
            vals = d.loc[d.Embedding == e, metric].dropna().values
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals, alpha=0.6, s=15, color="black")
        ax.set_xticks(range(len(embs)))
        ax.set_xticklabels(embs, rotation=45, ha="right")
        ax.set_ylim(0, 1.05)
        if j == 0:
            ax.set_ylabel("Score\n(B) by Geo-embedding")

    fig.suptitle(f"Class-level metric distributions "
                 f"({'spatial-block CV' if cv_name == 'spatial_block' else 'random split'})",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path = OUT_DIR / out_name
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_figure4_style(df, cv_name, out_name):
    """Same tile/heatmap layout as the existing Figure 4, for a given CV strategy."""
    d = df[(df["CV"] == cv_name) & (df["Category"].str.startswith("Cat"))].copy()
    d["Category"] = d["Category"].map(lambda c: CAT_LABELS[c[3:]])
    cat_order = ["Artificial Surface", "Cultivated Vegetation", "Natural Vegetation", "Bare Area", "Water"]
    roi_order = ["Bern", "Madrid", "Manaus"]
    emb_order = ["TESSERA", "AlphaEarth"]
    metrics = ["Precision", "Recall", "F1-score"]

    my_colors = ["#008080", "#009d8a", "#00bb89", "#3ed47e", "#7ee867", "#bff645", "#ffff00"]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("custom", list(reversed(my_colors)))

    fig, axes = plt.subplots(len(metrics), len(emb_order), figsize=(11, 10), sharex=True, sharey=True)
    for i, metric in enumerate(metrics):
        for j, emb in enumerate(emb_order):
            ax = axes[i, j]
            sub = d[d["Embedding"] == emb]
            mat = np.full((len(roi_order), len(cat_order)), np.nan)
            support = np.full((len(roi_order), len(cat_order)), np.nan)
            for ri, roi in enumerate(roi_order):
                for ci, cat in enumerate(cat_order):
                    row = sub[(sub.ROI == roi) & (sub.Category == cat)]
                    if len(row):
                        mat[ri, ci] = row[metric].values[0]
                        support[ri, ci] = row["Support"].values[0]
            im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
            for ri in range(len(roi_order)):
                for ci in range(len(cat_order)):
                    if not np.isnan(mat[ri, ci]):
                        ax.text(ci, ri, f"{mat[ri, ci]:.2f}\n({int(support[ri, ci])})",
                                ha="center", va="center", fontsize=8)
            ax.set_xticks(range(len(cat_order)))
            ax.set_xticklabels(cat_order, rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(len(roi_order)))
            ax.set_yticklabels(roi_order, fontsize=9)
            if i == 0:
                ax.set_title(emb, fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(metric, fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=axes, shrink=0.6, label="Score", location="right")
    fig.suptitle(f"Per-class performance ({'spatial-block CV' if cv_name == 'spatial_block' else 'random split'})",
                 fontsize=13, fontweight="bold")
    out_path = OUT_DIR / out_name
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    print("Parsing classification reports...")
    df = build_long_table()
    save_intermediate(df)

    # Manuscript figures: spatial-block ONLY, replacing Figures 3 and 4 - not a companion.
    plot_figure3_style(df, "spatial_block", "figure3_replacement_boxplots_spatial_block.png")
    plot_figure4_style(df, "spatial_block", "figure4_replacement_tiles_spatial_block.png")

    # For your own records / the response letter only - NOT for the manuscript.
    plot_comparison(df)
    print("Done.")


if __name__ == "__main__":
    main()

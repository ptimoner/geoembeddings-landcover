"""Data for the round-2 Figure 8 (plots_figure8_r2.R): reference-swap OA (panel A, from
run_reference_swap.py, ESA WorldCover models with matched training size) and OA by local
heterogeneity class (panel B, from run_landscape_complexity.py).

Output: results/v2/review_figures_r2/{fig8a.csv, fig8b.csv}
"""
import json

import pandas as pd

from geoembeddings.config import RESULTS_ROOT

OUT = RESULTS_ROOT / "v2" / "review_figures_r2"
EMB = {"tessera": "TESSERA", "alphaearth": "AlphaEarth"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for region in ["bern", "madrid"]:
        J = json.load(open(RESULTS_ROOT / "v2" / "reference_swap" / region / "results.json"))
        for e, E in EMB.items():
            for lab, L in [("insitu_labels", "In situ labels"), ("wc_labels", "WorldCover labels")]:
                for tr, T in [("train_insitu", "In situ"), ("train_wc_matched", "ESA WorldCover")]:
                    v = J[e][lab][tr]
                    rows.append({"Region": region.capitalize(), "Embedding": E, "Evaluation": L, "Training": T,
                                 "OA": v["accuracy"], "lo": v["accuracy_ci"][0], "hi": v["accuracy_ci"][1],
                                 "F1": v["f1_macro"]})
    pd.DataFrame(rows).to_csv(OUT / "fig8a.csv", index=False)
    L = json.load(open(RESULTS_ROOT / "v2" / "landscape_complexity" / "results.json"))
    rows = []
    for region, v in L["by_region"].items():
        for e, E in EMB.items():
            for k, c in enumerate(["1", "2", "≥3"]):
                rows.append({"Region": region.capitalize(), "Embedding": E, "Classes": c,
                             "OA": v[e]["OA_by_bin"][k], "n": v[e]["n_by_bin"][k]})
    pd.DataFrame(rows).to_csv(OUT / "fig8b.csv", index=False)
    print("wrote", OUT / "fig8a.csv", OUT / "fig8b.csv")


if __name__ == "__main__":
    main()

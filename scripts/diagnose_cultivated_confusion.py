"""Follow-up diagnostic for run_manaus_mapbiomas.py: why is Cultivated Vegetation F1 weak
against MapBiomas? Reuses the identical deterministic sample (same random_state) and adds:
  (a) a full 5x5 confusion matrix, and
  (b) for MapBiomas-labeled Cultivated Vegetation points, a breakdown of the model's
      predicted class BY MAPBIOMAS SUB-CODE (Pasture, Grassland, Cropland, etc.) - to see
      whether errors concentrate in specific sub-classes (e.g. the grassland/pasture
      boundary) rather than being spread evenly across all "cultivated" sub-types.
"""
import joblib
import pandas as pd
from pyproj import Transformer
from sklearn.metrics import confusion_matrix

from geoembeddings import classes as cls_mod
from geoembeddings import raster_utils as ru
from geoembeddings.config import LC_CLASSES_DIR, RESULTS_ROOT
from geoembeddings.regions import manaus
from run_manaus_mapbiomas import CLASS_TABLE, sample_mapbiomas_points

LABELS = {1: "Artificial", 2: "Cultivated", 3: "Natural", 4: "Bare", 5: "Water"}
MB_CODE_LABELS = dict(pd.read_csv(CLASS_TABLE)[["code", "label"]].values)


def main():
    df = sample_mapbiomas_points()
    mapping = cls_mod.load_class_mapping(CLASS_TABLE)
    df = cls_mod.apply_class_mapping(df, "mapbiomas_code", mapping, out_col="value")
    df = df[df["value"].notna()].reset_index(drop=True)

    for embedding_name, embedding in manaus.EMBEDDINGS.items():
        print(f"\n{'='*60}\n{embedding_name}\n{'='*60}")
        df_e = df.copy()
        if embedding_name == "tessera":
            transformer = Transformer.from_crs("EPSG:4326", "EPSG:32721", always_xy=True)
            df_e["x_32721"], df_e["y_32721"] = transformer.transform(df_e["lon"].values, df_e["lat"].values)
            x_col, y_col = "x_32721", "y_32721"
        else:
            x_col, y_col = "lon", "lat"

        df_in = ru.filter_points_in_raster(df_e, x_col, y_col, embedding.raster_path, verbose=False)
        samples, band_cols = ru.sample_raster_at_points(embedding.raster_path, df_in[x_col], df_in[y_col])
        features = pd.DataFrame(samples, columns=band_cols, index=df_in.index)
        table = pd.concat(
            [df_in[["value", "mapbiomas_code"]].reset_index(drop=True), features.reset_index(drop=True)],
            axis=1,
        )
        table = table[~(features.reset_index(drop=True) == 0).all(axis=1)].reset_index(drop=True)

        model_path = RESULTS_ROOT / "v2" / "spatial_block" / "manaus" / embedding_name / "best_model.pkl"
        model = joblib.load(model_path)
        y_true = table["value"]
        y_pred = model.predict(table[band_cols])

        labels_sorted = sorted(LABELS)
        cm = confusion_matrix(y_true, y_pred, labels=labels_sorted)
        cm_df = pd.DataFrame(
            cm,
            index=[f"true:{LABELS[l]}" for l in labels_sorted],
            columns=[f"pred:{LABELS[l]}" for l in labels_sorted],
        )
        print("\nConfusion matrix (rows=MapBiomas truth, cols=model prediction):")
        print(cm_df.to_string())

        cult_mask = table["value"] == 2
        sub = table.loc[cult_mask, ["mapbiomas_code"]].copy()
        sub["predicted"] = pd.Series(y_pred, index=table.index)[cult_mask].map(LABELS)
        sub["mapbiomas_label"] = sub["mapbiomas_code"].map(MB_CODE_LABELS)
        breakdown = (
            sub.groupby(["mapbiomas_label", "predicted"]).size().unstack(fill_value=0)
        )
        breakdown["total"] = breakdown.sum(axis=1)
        breakdown = breakdown.sort_values("total", ascending=False)
        print("\nMapBiomas-labeled Cultivated Vegetation points, by sub-class -> model prediction:")
        print(breakdown.to_string())

        out_dir = RESULTS_ROOT / "v2" / "mapbiomas_check" / "manaus" / embedding_name
        cm_df.to_csv(out_dir / "confusion_matrix.csv")
        breakdown.to_csv(out_dir / "cultivated_subclass_breakdown.csv")


if __name__ == "__main__":
    main()

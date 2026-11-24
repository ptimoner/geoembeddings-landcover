"""Standalone labelling pages for the Manaus validation sample (RSASE-D round 2, R2.2).

For each point of results/v2/manaus_validation/interpretation_points.csv, the acquisition
date, resolution and sensor of the Esri World Imagery Wayback image shown at the point are
looked up in the metadata service of each yearly release (2017-2026, plus mid-2021), and
the page opens on the image acquired closest to mid-2021. A Sentinel-2 cloudless 2021
mosaic (EOX) is available for ambiguous cases only; viewing it is recorded per point.

Output (results/v2/manaus_validation/): label_manaus_interpreter1.html (400 points),
label_manaus_interpreter2.html (the 100-point second-interpreter subset), wayback_dates.csv.
The pages need an internet connection (imagery tiles and Leaflet are loaded live).

  python build_manaus_labelling_html.py
"""
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from geoembeddings.config import RESULTS_ROOT

OUT = RESULTS_ROOT / "v2" / "manaus_validation"
CONFIG_URL = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
YEARS = range(2017, 2027)
EXTRA = ["2021-06-30"]
TARGET = pd.Timestamp("2021-07-01")
META_LAYERS = [4, 5, 6]      # 30 cm, 60 cm, 1.2 m metadata layers (zoom 19 -> 17)
TEMPLATE = Path(__file__).with_name("manaus_label_template.html")
to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32721", always_xy=True)
from_utm = Transformer.from_crs("EPSG:32721", "EPSG:4326", always_xy=True)


def releases():
    cfg = json.load(urllib.request.urlopen(CONFIG_URL, timeout=60))
    rel = sorted(((v["itemTitle"][-11:-1], k, v["metadataLayerUrl"]) for k, v in cfg.items()))
    keep = {}
    for date, k, meta in rel:
        if int(date[:4]) in YEARS:
            keep[date[:4]] = (date, k, meta)          # last release of each year
        if date in EXTRA:
            keep[date] = (date, k, meta)
    return sorted(keep.values())


def query(meta_url, lon, lat):
    for layer in META_LAYERS:
        q = urllib.parse.urlencode(dict(geometry=f"{lon},{lat}", geometryType="esriGeometryPoint", inSR=4326,
                                        spatialRel="esriSpatialRelIntersects", returnGeometry="false", f="json",
                                        outFields="SRC_DATE,SRC_RES,SRC_DESC"))
        for _ in range(3):
            try:
                feats = json.load(urllib.request.urlopen(f"{meta_url}/{layer}/query?{q}", timeout=60)).get("features", [])
                break
            except Exception:  # noqa: BLE001  transient network errors: retry
                feats = None
        if feats:
            a = feats[0]["attributes"]
            if a.get("SRC_DATE"):
                return str(a["SRC_DATE"]), a.get("SRC_RES"), a.get("SRC_DESC")
    return None, None, None


def main():
    pts = pd.read_csv(OUT / "interpretation_points.csv")
    rel = releases()
    print("releases:", [r[0] for r in rel])
    jobs = [(p.point_id, p.lon, p.lat, d, k, m) for p in pts.itertuples() for d, k, m in rel]
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(lambda j: (j[0], j[3], j[4], *query(j[5], j[1], j[2])), jobs))
    dates = pd.DataFrame(res, columns=["point_id", "release", "release_id", "src_date", "src_res", "src_desc"])
    dates.to_csv(OUT / "wayback_dates.csv", index=False)

    items = []
    for p in pts.itertuples():
        d = dates[(dates.point_id == p.point_id) & dates.src_date.notna()].sort_values("release")
        d = d.drop_duplicates(["src_date", "src_desc"], keep="first")   # same image in several releases
        opts = [dict(rel=r.release_id, release=r.release, date=f"{r.src_date[:4]}-{r.src_date[4:6]}-{r.src_date[6:]}",
                     res=r.src_res, sensor=r.src_desc) for r in d.itertuples()]
        best = (int(np.argmin([abs((pd.Timestamp(o["date"]) - TARGET).days) for o in opts])) if opts else -1)
        x, y = to_utm.transform(p.lon, p.lat)
        sq = [list(from_utm.transform(x + dx, y + dy))[::-1] for dx, dy in [(-5, -5), (5, -5), (5, 5), (-5, 5)]]
        items.append(dict(id=p.point_id, lon=round(p.lon, 7), lat=round(p.lat, 7), sq=sq, opts=opts, best=best))

    n_none = sum(not it["opts"] for it in items)
    gap = [abs((pd.Timestamp(it["opts"][it["best"]]["date"]) - TARGET).days) / 365.25 for it in items if it["opts"]]
    print(f"points without dated VHR imagery: {n_none}; years from mid-2021 of the default image: "
          f"median {np.median(gap):.1f}, max {max(gap):.1f}; within 1 year: {np.mean(np.array(gap) <= 1):.0%}")

    sheet = pd.read_excel(OUT / "interpretation_sheet.xlsx", sheet_name="interpreter_2")
    subset = set(sheet.point_id)
    tpl = TEMPLATE.read_text()
    for name, its in [("interpreter1", items), ("interpreter2", [it for it in items if it["id"] in subset])]:
        html = tpl.replace("__ITEMS__", json.dumps(its)).replace("__KEY__", f"manaus_validation_{name}")
        (OUT / f"label_manaus_{name}.html").write_text(html)
        print(f"wrote label_manaus_{name}.html ({len(its)} points)")


if __name__ == "__main__":
    main()

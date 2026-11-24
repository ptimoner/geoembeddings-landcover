"""Landscape complexity, quantified (RSASE-D round 2, Reviewer #2 comment 3).

Land cover layer: ESA WorldCover 2021 aggregated to the five LCCS classes with each region's
mapping (Bern/Madrid: grassland -> Natural; Manaus: grassland -> Cultivated), the only
wall-to-wall layer available consistently in the three regions.

1. Region-level landscape metrics (whole WorldCover extent of each region): edge density
   (m/ha), mean patch size (ha, 8-connectivity), and the distribution of local heterogeneity
   at 20,000 random pixels: number of classes and Shannon entropy in a ~100 m x 100 m window.
2. Point-level heterogeneity at the evaluation points: in situ spatial-block test points in Bern
   and Madrid (models calibrated on GEOSTAT / LUCAS), independent photo-interpreted points in
   Manaus (final models, stratum weights). Accuracy by heterogeneity class (1, 2, >=3 classes
   in the window), and logistic regression of correct classification on window entropy, within
   each region and pooled with region terms (95% CI: bootstrap of 2 km blocks in Bern/Madrid,
   of points within strata in Manaus).
3. OA standardised to a common heterogeneity distribution (mean of the three regions'
   landscape distributions), to compare regions at equal landscape complexity.

Output: results/v2/landscape_complexity/{region_metrics.csv, points.csv, results.json, report.txt}
"""
import json

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage
from sklearn.linear_model import LogisticRegression

from geoembeddings import classes as cls_mod
from geoembeddings.config import DATA_ROOT, LC_CLASSES_DIR, RESULTS_ROOT
from geoembeddings.regions import manaus

OUT = RESULTS_ROOT / "v2" / "landscape_complexity"
WIN_M = 100.0
N_RANDOM = 20_000
N_BOOT = 1000
SEED = 42
EMBS = ["tessera", "alphaearth"]


def mapping(region):
    m = {int(k): v for k, v in cls_mod.load_class_mapping(LC_CLASSES_DIR / "CLASSES_ESA.csv").items()}
    if region != "manaus":
        m[30] = 3
    return m


def load_lc(region):
    path = {"bern": DATA_ROOT / "Interlaken" / "ESA" / "ESA_WorldCover_2021.tif",
            "madrid": DATA_ROOT / "Madrid" / "ESA" / "ESA_WorldCover_2021.tif",
            "manaus": manaus.ESA_REF_RASTER}[region]
    with rasterio.open(path) as s:
        raw = np.nan_to_num(s.read(1)).astype(np.uint16)
        T = s.transform
    lut = np.zeros(256, np.uint8)
    for code, v in mapping(region).items():
        lut[code] = int(v)
    lc = lut[np.clip(raw, 0, 255)]
    return lc, T


def window_shape(T, lat):
    h = abs(T.e) * 110_574.0
    w = abs(T.a) * 111_320.0 * np.cos(np.radians(lat))
    rr = int(round(WIN_M / h)) // 2
    cc = int(round(WIN_M / w)) // 2
    return rr, cc, h, w


def window_stats(lc, rows, cols, rr, cc):
    n_cls, ent = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    for i, (r, c) in enumerate(zip(rows, cols)):
        win = lc[max(r - rr, 0):r + rr + 1, max(c - cc, 0):c + cc + 1].ravel()
        win = win[win > 0]
        if len(win) < 0.5 * (2 * rr + 1) * (2 * cc + 1):
            continue
        p = np.bincount(win, minlength=6)[1:] / len(win)
        p = p[p > 0]
        n_cls[i], ent[i] = len(p), float(-(p * np.log(p)).sum())
    return n_cls, ent


def region_metrics(region, lc, T):
    lat0 = T.f + T.e * lc.shape[0] / 2
    rr, cc, h, w = window_shape(T, lat0)
    valid = lc > 0
    dh = (lc[:, 1:] != lc[:, :-1]) & valid[:, 1:] & valid[:, :-1]     # vertical boundaries, length h
    dv = (lc[1:, :] != lc[:-1, :]) & valid[1:, :] & valid[:-1, :]     # horizontal boundaries, length w
    area_ha = valid.sum() * h * w / 1e4
    edge = (dh.sum() * h + dv.sum() * w) / area_ha
    n_patch = sum(ndimage.label(lc == k, structure=np.ones((3, 3)))[1] for k in range(1, 6))
    rng = np.random.default_rng(SEED)
    r, c = np.where(valid)
    ch = rng.choice(len(r), N_RANDOM, replace=False)
    n_cls, ent = window_stats(lc, r[ch], c[ch], rr, cc)
    ok = ~np.isnan(n_cls)
    shares = {k: float(np.mean(np.minimum(n_cls[ok], 3) == k)) for k in (1, 2, 3)}
    return dict(region=region, area_km2=area_ha / 100, edge_density_m_ha=edge, mean_patch_ha=area_ha / n_patch,
                mean_entropy=float(np.mean(ent[ok])), share_1class=shares[1], share_2classes=shares[2],
                share_3plus=shares[3], window_px=f"{2 * rr + 1}x{2 * cc + 1}")


def point_stats(region, lc, T, lon, lat):
    inv = ~T
    cols, rows = inv * (np.asarray(lon), np.asarray(lat))
    rows, cols = np.floor(rows).astype(int), np.floor(cols).astype(int)
    rr, cc, _, _ = window_shape(T, float(np.mean(lat)))
    return window_stats(lc, rows, cols, rr, cc)


def logit_or(ent, correct, w=None):
    m = LogisticRegression(penalty=None, max_iter=1000)
    m.fit(ent.reshape(-1, 1), correct, sample_weight=w)
    return float(np.exp(m.coef_[0, 0]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, pts = [], []
    for region in ["bern", "madrid", "manaus"]:
        lc, T = load_lc(region)
        rows.append(region_metrics(region, lc, T))
        print(rows[-1], flush=True)
        if region == "manaus":
            d = pd.read_csv(RESULTS_ROOT / "v2" / "manaus_validation" / "validation_scored_points.csv")
            d = d.rename(columns={"ref": "y_true"}).assign(group=lambda x: "s" + x.stratum.astype(str))
        else:
            d = pd.read_csv(RESULTS_ROOT / "v2" / "reference_swap" / region / "test_predictions.csv")
            d = d.assign(w=1.0, group=d.block_id.astype(str))
        d["n_cls"], d["entropy"] = point_stats(region, lc, T, d.lon, d.lat)
        d["region"] = region
        pts.append(d[["region", "point_id", "lon", "lat", "group", "w", "y_true", "n_cls", "entropy"]
                     + [f"pred_{e}" for e in EMBS]])
        del lc
    reg = pd.DataFrame(rows)
    reg.to_csv(OUT / "region_metrics.csv", index=False)
    P = pd.concat(pts, ignore_index=True)
    P = P[P.entropy.notna()].reset_index(drop=True)
    P["bin"] = np.minimum(P.n_cls, 3).astype(int)
    P.to_csv(OUT / "points.csv", index=False)

    common = reg[["share_1class", "share_2classes", "share_3plus"]].mean().to_numpy()
    rng = np.random.default_rng(SEED)
    res = {"region_metrics": reg.to_dict("records"), "common_bin_shares": common.tolist(), "by_region": {}}
    for region, g in P.groupby("region"):
        rr = {"n": len(g), "point_bin_shares": [float(np.average(g.bin == k, weights=g.w)) for k in (1, 2, 3)]}
        groups = {k: np.where(g.group.to_numpy() == k)[0] for k in g.group.unique()}
        strata_mode = region == "manaus"
        for e in EMBS:
            corr = (g[f"pred_{e}"] == g.y_true).to_numpy().astype(int)
            acc_bin = [float(np.average(corr[g.bin.to_numpy() == k], weights=g.w.to_numpy()[g.bin.to_numpy() == k]))
                       if (g.bin == k).any() else np.nan for k in (1, 2, 3)]
            std = float(np.nansum(np.array(acc_bin) * common) / common[~np.isnan(acc_bin)].sum())
            OR = logit_or(g.entropy.to_numpy(), corr, g.w.to_numpy())
            bo, bs = [], []
            keys = list(groups)
            for _ in range(N_BOOT):
                if strata_mode:
                    ii = np.concatenate([rng.choice(v, len(v)) for v in groups.values()])
                else:
                    ii = np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])
                gb = g.iloc[ii]
                cb = corr[ii]
                if len(np.unique(cb)) < 2:
                    continue
                bo.append(logit_or(gb.entropy.to_numpy(), cb, gb.w.to_numpy()))
                ab = [np.average(cb[gb.bin.to_numpy() == k], weights=gb.w.to_numpy()[gb.bin.to_numpy() == k])
                      if (gb.bin == k).any() else np.nan for k in (1, 2, 3)]
                bs.append(np.nansum(np.array(ab) * common) / common[~np.isnan(ab)].sum())
            rr[e] = {"OA": float(np.average(corr, weights=g.w)), "OA_by_bin": acc_bin,
                     "n_by_bin": [int((g.bin == k).sum()) for k in (1, 2, 3)],
                     "OA_standardised": std, "OA_standardised_ci": np.percentile(bs, [2.5, 97.5]).tolist(),
                     "odds_ratio_entropy": OR, "odds_ratio_ci": np.percentile(bo, [2.5, 97.5]).tolist()}
        res["by_region"][region] = rr
    with open(OUT / "results.json", "w") as f:
        json.dump(res, f, indent=1, default=float)

    lines = ["Region-level landscape metrics (ESA WorldCover 2021, 5 LCCS classes)", reg.round(3).to_string(index=False), "",
             f"common heterogeneity distribution (1 / 2 / >=3 classes in ~100 m window): {np.round(common, 3)}", ""]
    for region, rr in res["by_region"].items():
        lines.append(f"{region}: {rr['n']} points, share of points in bins 1/2/>=3: {np.round(rr['point_bin_shares'], 3)}")
        for e in EMBS:
            v = rr[e]
            lines.append(f"  {e:10s} OA {v['OA']:.3f} | OA by bin {np.round(v['OA_by_bin'], 3)} (n {v['n_by_bin']}) | "
                         f"standardised OA {v['OA_standardised']:.3f} [{v['OA_standardised_ci'][0]:.3f}-{v['OA_standardised_ci'][1]:.3f}] | "
                         f"odds ratio per nat of entropy {v['odds_ratio_entropy']:.2f} [{v['odds_ratio_ci'][0]:.2f}-{v['odds_ratio_ci'][1]:.2f}]")
    rep = "\n".join(lines)
    print(rep)
    (OUT / "report.txt").write_text(rep + "\n")


if __name__ == "__main__":
    main()

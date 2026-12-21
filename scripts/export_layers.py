"""Export web-ready layers and tables from the original analysis folder into assets/.

    python scripts/export_layers.py /path/to/original/project                       # everything
    python scripts/export_layers.py /path/to/original/project --only ml_quintiles   # one map layer

The original project is only read. Needs rasterio, geopandas, pandas, numpy, scikit-learn and pillow
(none of which the dashboard itself needs, apart from pandas and numpy).
"""
import argparse
import ast
import json
import re
import shutil
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from PIL import Image
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import array_bounds
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ap = argparse.ArgumentParser()
ap.add_argument("source")
ap.add_argument("--only", metavar="LAYER", help="write this map layer only; leave every other file alone")
ARGS = ap.parse_args()
SRC = Path(ARGS.source).expanduser().resolve()
OUT = Path(__file__).resolve().parents[1] / "assets"
assert SRC != OUT.parent and SRC not in OUT.parents, "output must be outside the original project"
LAYERS, VECTORS, TABLES = OUT / "layers", OUT / "vectors", OUT / "tables"
WEB = "EPSG:3857"

# one-hue ramps, light to dark
SUSC = ["#fde3d3", "#fac4a3", "#f7a172", "#f47230", "#d1551a", "#a33f10", "#6f2a0a"]
FACTOR = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SUSC5 = ["#fde3d3", "#f9b48a", "#f47230", "#b94a14", "#6f2a0a"]
FLOOD = "#1757ac"
# colours published with ESA WorldCover
LULC_COLORS = {10: "#006400", 20: "#ffbb22", 30: "#ffff4c", 40: "#f096ff", 50: "#fa0000", 60: "#b4b4b4", 90: "#0096a0"}


def config_constants():
    """Literal constants from the original src/config.py, parsed without importing it."""
    out = {}
    for node in ast.parse((SRC / "src" / "config.py").read_text()).body:
        if isinstance(node, ast.Assign):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


CFG = config_constants()
WIN = json.loads((SRC / "data/interim/domain_window.json").read_text())
WINDOW = Window(WIN["col0"], WIN["row0"], WIN["col1"] - WIN["col0"], WIN["row1"] - WIN["row0"])
with rasterio.open(SRC / "data/interim/domain_mask.tif") as s:
    CRS, FULL_T = s.crs, s.transform
    DOMAIN = s.read(1, window=WINDOW) == 1
    GRID_T = s.window_transform(WINDOW)


def warp(a, tr, resampling, scale=1):
    """Warp a float array (NaN = no data) to EPSG:3857; returns array and transform."""
    h, w = a.shape
    b = array_bounds(h, w, tr)
    dt, dw, dh = calculate_default_transform(CRS, WEB, w, h, *b, dst_width=w * scale, dst_height=h * scale)
    dst = np.full((dh, dw), np.nan, "float32")
    reproject(a.astype("float32"), dst, src_transform=tr, src_crs=CRS, dst_transform=dt, dst_crs=WEB,
              src_nodata=np.nan, dst_nodata=np.nan, resampling=resampling)
    return dst, dt


def rgb(h):
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def save_layer(key, rgba, dt, meta):
    if ARGS.only and key != ARGS.only:
        return
    Image.fromarray(rgba, "RGBA").save(LAYERS / f"{key}.png", optimize=True)
    h, w = rgba.shape[:2]
    west, south, east, north = transform_bounds(WEB, "EPSG:4326", *array_bounds(h, w, dt))
    meta = dict(key=key, **meta, crs="EPSG:3857", width=w, height=h, bounds=[[south, west], [north, east]],
                transform_3857=list(dt)[:6])
    (LAYERS / f"{key}.json").write_text(json.dumps(meta, indent=1))
    print(f"{key:22s} {w}x{h} {(LAYERS / f'{key}.png').stat().st_size / 1e3:7.1f} kB  "
          f"{west:.4f}-{east:.4f} E {south:.4f}-{north:.4f} N  {meta['resampling']}")


def read_domain(rel):
    with rasterio.open(SRC / rel) as s:
        assert s.crs == CRS and s.transform == FULL_T
        a = s.read(1, window=WINDOW).astype("float32")
    a[~DOMAIN] = np.nan
    assert np.isfinite(a[DOMAIN]).all(), rel
    return a


def continuous(key, rel, title, group, units, ramp, vmin, vmax, note=""):
    a = read_domain(rel)
    v, dt = warp(a, GRID_T, Resampling.bilinear)
    inside, _ = warp(np.where(DOMAIN, 1.0, np.nan), GRID_T, Resampling.nearest)
    ok = np.isfinite(v) & (inside == 1)
    stops = np.array([rgb(c) for c in ramp], float)
    t = np.clip((np.nan_to_num(v) - vmin) / (vmax - vmin), 0, 1)
    t = np.round(t * 63) / 63 * (len(ramp) - 1)  # 64 colour steps keep the PNG small
    img = np.zeros((*v.shape, 4), "uint8")
    for i in range(3):
        img[..., i] = np.interp(t, np.arange(len(ramp)), stops[:, i])
    img[..., 3] = 255
    img[~ok] = 0
    save_layer(key, img, dt, dict(title=title, group=group, kind="continuous", units=units, min=float(vmin),
                                  max=float(vmax), palette=ramp, note=note, source=rel, resampling="bilinear"))


def categorical(key, rel, title, group, classes, note="", a=None, tr=GRID_T, units="class", scale=2):
    """classes: list of (value, label, colour); values not listed stay transparent."""
    if a is None:
        a = read_domain(rel)
    v, dt = warp(a, tr, Resampling.nearest, scale)  # finer pixels keep cell edges in place
    img = np.zeros((*v.shape, 4), "uint8")
    for val, _, col in classes:
        img[v == val] = [*rgb(col), 255]
    save_layer(key, img, dt, dict(title=title, group=group, kind="categorical", units=units,
                                  classes=[dict(value=x, label=l, color=c) for x, l, c in classes],
                                  note=note, source=rel, resampling="nearest"))


def quintiles(a):
    """Classes 1-5 of equal area over the domain. Scores are first rounded as in cells.csv.gz, so the map and the
    table give identical classes; a score equal to a break goes to the upper class, as in the AHP quintiles."""
    v = a[DOMAIN].astype(float).round(5)
    out = np.full(a.shape, np.nan, "float32")
    out[DOMAIN] = np.digitize(v, np.quantile(v, [0.2, 0.4, 0.6, 0.8])) + 1
    return out


def rasters():
    p, i = "data/processed/", "data/interim/"
    study = gpd.read_file(SRC / "data/raw/processed/study_area_boundery_32644.gpkg").to_crs(CRS)
    # 10 m SAR flood extent, study-area part
    rel = "data/raw/GEE/flood_extent_jabalpur_2024.tif"
    with rasterio.open(SRC / rel) as s:
        assert s.crs == CRS
        full = Window(0, 0, s.width, s.height)
        w = from_bounds(*study.total_bounds, s.transform).round_offsets().round_lengths().intersection(full)
        a = s.read(1, window=w).astype("float32")
        t10 = s.window_transform(w)
    a[geometry_mask(study.geometry, a.shape, t10)] = np.nan
    flood_km2 = float(np.nansum(a == 1) * abs(t10.a * t10.e) / 1e6)
    categorical("flood_sar_10m", rel, "SAR flood extent, August 2024 (10 m)", "Observed flood",
                [(1, "Flooded (Sentinel-1)", FLOOD)], "Study-area part of the satellite flood map.", a=a, tr=t10, scale=1)
    categorical("flood_label", i + "label.tif", "Flood label used by the models (30 m)", "Observed flood",
                [(1, "Flooded cell", FLOOD)], "A cell counts as flooded when at least half of it was flooded.")

    continuous("rf_oof", p + "fsi_ml_probability_spatial_oof.tif", "Random forest score (out-of-fold)",
               "Susceptibility", "relative score", SUSC, 0, 1,
               "Each cell is scored by a model that did not train on its block, so straight "
               "edges mark block boundaries. Uncalibrated: compare cells, do not read as a probability.")
    both = np.r_[read_domain(p + "fsi_ahp.tif")[DOMAIN], read_domain(p + "fsi_ahp_twifix.tif")[DOMAIN]]
    lo, hi = np.round([both.min(), both.max()], 2)
    note = "Both AHP score layers share one colour scale."
    continuous("ahp_original", p + "fsi_ahp.tif", "AHP score (original TWI)", "Susceptibility", "score, 1-5 scale",
               SUSC, lo, hi, note)
    continuous("ahp_corrected", p + "fsi_ahp_twifix.tif", "AHP score (corrected TWI)", "Susceptibility",
               "score, 1-5 scale", SUSC, lo, hi, note)
    names = CFG["CLASS_NAMES"]
    b = CFG["AHP_BREAKS"]
    rng = [f"below {b[0]}"] + [f"{x}-{y}" for x, y in zip(b, b[1:])] + [f"{b[-1]} and above"]
    a = read_domain(p + "fsi_ahp_classes.tif")
    present = set(np.unique(a[DOMAIN]).astype(int))
    categorical("ahp_classes", p + "fsi_ahp_classes.tif", "AHP classes (fixed breaks)", "Susceptibility",
                [(k + 1, f"{n} ({r})" + ("" if k + 1 in present else ", none here"), SUSC5[k])
                 for k, (n, r) in enumerate(zip(names, rng))], "Classes of the AHP score with the original TWI.")
    q = [(k + 1, n, SUSC5[k]) for k, n in enumerate(names)]
    categorical("ahp_quintiles", p + "fsi_ahp_classes_quintiles.tif", "AHP quintile classes", "Susceptibility", q,
                "Ranked within the analysed domain. Many cells share an AHP score, so class areas are unequal.")
    rel = p + "fsi_ml_probability_spatial_oof.tif"
    categorical("ml_quintiles", rel, "Random forest quintile classes (out-of-fold)", "Susceptibility", q,
                "Quintiles of the out-of-fold RF score, ranked within the analysed domain: each class covers a fifth of "
                "the area.", a=quintiles(read_domain(rel)))

    for key, title, units, d in (("elevation", "Elevation", "m", 0), ("slope", "Slope", "degrees", 1),
                                 ("twi", "Topographic wetness index (corrected)", "index", 1),
                                 ("dist_river", "Distance to river", "m", 0), ("ndwi", "NDWI", "index", 2),
                                 ("rainfall", "Monsoon rainfall, June-August average", "mm", 0)):
        v = read_domain(i + key + ".tif")[DOMAIN]
        lo, hi = np.round(np.percentile(v, [2, 98]), d)
        continuous(key, i + key + ".tif", title, "Factors", units, FACTOR, lo, hi,
                   "Colours cover the middle 96% of values.")
    v = read_domain(i + "lulc.tif")
    codes = np.unique(v[DOMAIN]).astype(int)
    categorical("lulc", i + "lulc.tif", "Land cover (ESA WorldCover 2021)", "Factors",
                [(int(c), CFG["ESA_NAMES"][int(c)], LULC_COLORS[int(c)]) for c in codes])
    return flood_km2


def round_coords(g):
    return shapely.set_precision(g, 1e-6)


def vectors():
    study = gpd.read_file(SRC / "data/raw/processed/study_area_boundery_32644.gpkg").to_crs(CRS)
    poly = study.union_all()
    gpd.GeoDataFrame({"name": ["Study area"]}, geometry=[round_coords(
        gpd.GeoSeries([shapely.segmentize(poly, 2000)], crs=CRS).to_crs(4326).iloc[0])], crs=4326).to_file(
        VECTORS / "study_area.geojson", driver="GeoJSON")
    r = gpd.read_file(SRC / "data/raw/processed/river_network.shp").to_crs(CRS)
    r = r[r["name"].fillna("").str.contains("Narmada")]
    line = shapely.line_merge(shapely.intersection(r.union_all(), poly)).simplify(10)
    gpd.GeoDataFrame({"name": ["Narmada"], "credit": ["OpenStreetMap contributors (ODbL)"]}, geometry=[round_coords(
        gpd.GeoSeries([line], crs=CRS).to_crs(4326).iloc[0])], crs=4326).to_file(
        VECTORS / "narmada.geojson", driver="GeoJSON")
    g = pd.read_csv(SRC / "results/tables/ghat_locations.csv")
    gpd.GeoDataFrame({"name": g.ghat}, geometry=gpd.points_from_xy(g.lon, g.lat), crs=4326).to_file(
        VECTORS / "ghats.geojson", driver="GeoJSON")
    for f in sorted(VECTORS.glob("*.geojson")):
        print(f"{f.name:22s} {f.stat().st_size / 1e3:7.1f} kB  bounds {gpd.read_file(f).total_bounds.round(4)}")


def cells():
    df = pd.read_pickle(SRC / "data/interim/domain_cells.pkl")
    oof = read_domain("data/processed/fsi_ml_probability_spatial_oof.tif")
    lon, lat = Transformer.from_crs(CRS, 4326, always_xy=True).transform(df.x.to_numpy(), df.y.to_numpy())
    # AHP scores keep 7 decimals: the saved AUCs depend on differences of about 1e-7 between near-tied scores
    out = pd.DataFrame(dict(
        lat=np.round(lat, 6), lon=np.round(lon, 6), label=df.label.to_numpy(),
        rf_oof=oof[df.row - WIN["row0"], df.col - WIN["col0"]].astype(float).round(5),
        ahp_original=df.fsi_ahp.astype(float).round(7).to_numpy(),
        ahp_corrected=df.fsi_ahp_twifix.astype(float).round(7).to_numpy(), lulc=df.lulc.to_numpy(),
        elevation=df.elevation.astype(float).round(0).astype(int).to_numpy(),
        slope=df.slope.astype(float).round(2).to_numpy(), twi=df.twi.astype(float).round(2).to_numpy(),
        dist_river=df.dist_river.astype(float).round(0).astype(int).to_numpy(),
        ndwi=df.ndwi.astype(float).round(3).to_numpy(), rainfall=df.rainfall.astype(float).round(1).to_numpy()))
    out.to_csv(OUT / "cells.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    return df, out


def oof_sample():
    """Out-of-fold scores with fold ids. The folds are rebuilt with the original rule (2 km blocks anchored at the
    grid origin, GroupKFold) and proven by reproducing every saved per-fold AUC."""
    o = pd.read_pickle(SRC / "data/interim/oof_main.pkl")
    size = 2000.0
    g = np.floor((o.x - FULL_T.c) / size).astype(int) * 10000 + np.floor((FULL_T.f - o.y) / size).astype(int)
    fold = np.zeros(len(o), int)
    for k, (_, te) in enumerate(GroupKFold(5).split(o, o.label, groups=g)):
        fold[te] = k
    pf = pd.read_csv(SRC / "results/tables/cv_metrics_per_fold.csv")
    pf = pf[(pf.scheme == "spatial_2km") & (pf.experiment == "a_7factors")]
    worst = max(abs(roc_auc_score(o.label[fold == r.fold], o[f"oof_{r.model}"][fold == r.fold]) - r.auc)
                for r in pf.itertuples())
    assert len(pf) == 15 and worst < 1e-9, worst
    print(f"fold ids reproduce {len(pf)} saved per-fold AUCs, largest difference {worst:.1e}")
    pd.DataFrame(dict(fold=fold, label=o.label.to_numpy(), lr=o["oof_Logistic regression"].round(6).to_numpy(),
                      rf=o["oof_Random forest"].round(6).to_numpy(), xgb=o["oof_XGBoost"].round(6).to_numpy(),
                      ahp_original=o.fsi_ahp.astype(float).round(7).to_numpy(),
                      ahp_corrected=o.fsi_ahp_twifix.astype(float).round(7).to_numpy())).to_csv(
        OUT / "oof_sample.csv.gz", index=False, compression=dict(method="gzip", mtime=0))


COPY = ["cv_metrics_summary", "ahp_auc", "domain_counts", "domain_auc_success_rate", "success_rate_curves_all",
        "cv_random_vs_spatial_auc", "shap_vs_ahp_weights", "shap_no_cropland", "flood_share_by_land_cover",
        "exposure", "ghat_buffers", "twi_old_vs_correct"]
ZONES = {"(a) 2024 flood extent, full SAR footprint": "2024 flood extent, full SAR footprint",
         "(a) 2024 flood extent, study area part": "2024 flood extent, study-area part",
         "(a) 2024 flood extent, analysis domain": "2024 flood extent, analysed domain",
         "(b) AHP High + Very High": "AHP High + Very High (fixed breaks), analysed domain",
         "(c) ML High + Very High": "ML High + Very High (AHP class proportions), analysed domain",
         "(b2) AHP top two quintiles": "AHP top two quintiles, analysed domain",
         "(c2) ML top two quintiles": "ML top two quintiles, analysed domain",
         "Context: AHP High + Very High": "Context: AHP High + Very High (fixed breaks), whole study area",
         "Context: whole analysis domain": "Context: whole analysed domain"}


def clean(name, col, v):
    """Neutral labels for text cells; numbers are never touched."""
    if name == "exposure" and col == "zone":
        return next(new for old, new in ZONES.items() if v.startswith(old))
    return re.sub(r"^AHP \([a-z]+\)(?=$|, class)", "AHP (original TWI)", v)


def tables():
    for name in COPY:
        src, dst = SRC / f"results/tables/{name}.csv", TABLES / f"{name}.csv"
        t = pd.read_csv(src, dtype=str, keep_default_na=False)  # strings: values stay byte-identical
        n = t.copy()
        for c in ("model", "map", "score", "zone"):
            if c in n:
                n[c] = [clean(name, c, v) for v in n[c]]
        if n.equals(t):
            shutil.copyfile(src, dst)
        else:
            n.to_csv(dst, index=False)
            ch = sorted({(a, b) for c in n for a, b in zip(t[c], n[c]) if a != b})
            print(f"{name}.csv: {len(ch)} label(s) renamed")


def method(flood_km2):
    inv = pd.read_csv(SRC / "results/tables/data_inventory.csv").set_index("file")
    (OUT / "method.json").write_text(json.dumps(dict(
        cell_size_m=[FULL_T.a, -FULL_T.e], ahp_breaks=CFG["AHP_BREAKS"], class_names=CFG["CLASS_NAMES"],
        esa_names={str(k): v for k, v in CFG["ESA_NAMES"].items()},
        ahp_land_cover_cell_m=float(inv.res_x["processed/lulc_reclass.tif"]),
        rainfall_cell_m=float(inv.res_x["processed/rainfall_avg_jabalpur.tif"]),
        flood_raster_cell_m=float(inv.res_x["GEE/flood_extent_jabalpur_2024.tif"]),
        exported_flood_extent_km2=flood_km2), indent=1))


def main():
    for d in (LAYERS, VECTORS, TABLES):
        d.mkdir(parents=True, exist_ok=True)
    flood_km2 = rasters()
    if ARGS.only:
        assert (LAYERS / f"{ARGS.only}.png").exists(), f"unknown layer {ARGS.only}"
        return
    print(f"exported 10 m flood extent: {flood_km2:.4f} km2")
    vectors()
    cells()
    oof_sample()
    tables()
    method(flood_km2)


if __name__ == "__main__":
    main()

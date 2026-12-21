"""Read-only access to the exported assets, plus small numeric helpers."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"
MODELS = ["Random forest", "XGBoost", "Logistic regression"]
AHP, AHP_FIX = "AHP (original TWI)", "AHP (corrected TWI)"
OOF_COLUMNS = {"Random forest": "rf", "XGBoost": "xgb", "Logistic regression": "lr", AHP: "ahp_original",
               AHP_FIX: "ahp_corrected"}
FACTORS = {"elevation": "Elevation (m)", "slope": "Slope (degrees)", "twi": "Wetness index (corrected)",
           "dist_river": "Distance to river (m)", "ndwi": "NDWI", "rainfall": "Monsoon rainfall (mm)"}


@st.cache_data
def table(name):
    t = pd.read_csv(ASSETS / "tables" / f"{name}.csv")
    if "label" in t:  # spell out abbreviations for display
        t["label"] = t["label"].replace({"LULC": "Land cover", "TWI": "Wetness index"})
    return t


@st.cache_data
def cells():
    return pd.read_csv(ASSETS / "cells.csv.gz")


@st.cache_data
def oof_sample():
    return pd.read_csv(ASSETS / "oof_sample.csv.gz")


@st.cache_data
def method():
    return json.loads((ASSETS / "method.json").read_text())


@st.cache_data
def layers():
    return {p.stem: json.loads(p.read_text()) for p in sorted((ASSETS / "layers").glob("*.json"))}


@st.cache_data
def vector(name):
    return json.loads((ASSETS / "vectors" / f"{name}.geojson").read_text())


def domain():
    """Headline counts and areas of the analysed domain."""
    t = table("domain_counts").set_index("step")
    dom = t.loc["& all 7 AHP reclass layers valid = analysis domain"]
    study = t.loc["Study area polygon (cell centre inside)"]
    flooded = t.loc["Domain: flooded cells (label = 1, fraction >= 0.5)"]
    return dict(cells=int(dom.cells), km2=dom.area_km2, study_km2=study.area_km2,
                share_of_study=dom.cells / study.cells, flooded=int(flooded.cells),
                flooded_share=flooded.cells / dom.cells)


def cv(model, scheme="spatial_2km", experiment="a_7factors"):
    """Row of cv_metrics_summary.csv; AHP rows are scored on the same test folds."""
    name = {AHP: "AHP (original TWI), class >= High", AHP_FIX: "AHP correct TWI, class >= High"}.get(model, model)
    if model in (AHP, AHP_FIX) and experiment == "a_7factors":
        experiment = "AHP (no training)"
    t = table("cv_metrics_summary")
    return t[(t.model == name) & (t.scheme == scheme) & (t.experiment == experiment)].iloc[0]


def ahp_auc(model=AHP):
    t = table("ahp_auc").set_index("map")
    return t.loc[AHP if model == AHP else "AHP, correct TWI", "auc_roc"]


def whole_domain(model):
    """Row of domain_auc_success_rate.csv (spatially out-of-fold for the trained models)."""
    name = {AHP: AHP, AHP_FIX: "AHP, correct TWI"}.get(model, f"{model} (spatial out-of-fold)")
    return table("domain_auc_success_rate").set_index("score").loc[name]


def exposure(zone):
    return table("exposure").set_index("zone").loc[zone]


RECOMPUTED = "recomputed from out-of-fold scores"


@st.cache_data
def rf_quintiles():
    """Equal-area classes 1-5 of the out-of-fold random forest score; ties at a break go to the upper class."""
    v = cells().rf_oof.to_numpy()
    return np.digitize(v, np.quantile(v, [0.2, 0.4, 0.6, 0.8])) + 1


def cell_exposure(mask):
    """Area, built-up and cropland of a set of cells, counted on the exported cells."""
    lulc = cells().lulc.to_numpy()[mask]
    names = {v: int(k) for k, v in method()["esa_names"].items()}
    ha = np.prod(method()["cell_size_m"]) / 1e4
    return pd.Series(dict(zone_area_km2=len(lulc) * ha / 100, builtup_ha=(lulc == names["Built-up"]).sum() * ha,
                          cropland_ha=(lulc == names["Cropland"]).sum() * ha))


@st.cache_data
def ahp_fix_auc_exact_ties():
    """AUC of the corrected-TWI AHP score after removing rounding noise: true scores are multiples of 0.01."""
    c = cells()
    return roc(c.label, c.ahp_corrected.round(2))[2]


def roc(label, score):
    """ROC points and area; tied scores form one step."""
    label, score = np.asarray(label), np.asarray(score)
    order = np.argsort(-score, kind="stable")
    y, s = label[order], score[order]
    end = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[end]
    tpr = np.r_[0, tp / y.sum()]
    fpr = np.r_[0, (end + 1 - tp) / (len(y) - y.sum())]
    return fpr, tpr, float(np.trapezoid(tpr, fpr))


def nearest_cell(lat, lon):
    """Nearest domain cell to a clicked point, or None when the click is outside every domain cell."""
    c = cells()
    ky = 111_320.0
    kx = ky * np.cos(np.radians(lat))
    d = np.hypot((c.lat.to_numpy() - lat) * ky, (c.lon.to_numpy() - lon) * kx)
    i = int(d.argmin())
    half_diagonal = np.hypot(*method()["cell_size_m"]) / 2
    return c.iloc[i] if d[i] <= half_diagonal * 1.05 else None

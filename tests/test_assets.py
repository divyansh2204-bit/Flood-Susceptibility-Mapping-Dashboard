"""Exported files are complete, correctly placed and free of excluded content."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import loaders as L
import mapview

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
PNGS = sorted((ASSETS / "layers").glob("*.png"))
BANNED = ["TD 634", "TD634", "CTARA", "IIT", "professor", "report_section", "owner to correct"]


@pytest.mark.parametrize("png", PNGS, ids=lambda p: p.stem)
def test_layer(png):
    meta = json.loads(png.with_suffix(".json").read_text())
    (s, w), (n, e) = meta["bounds"]
    assert 79.78 <= w < e <= 80.06 and 23.09 <= s < n <= 23.16
    assert png.read_bytes()[25] == 6, "PNG must be RGBA"
    assert png.stat().st_size < 1_000_000
    assert meta["source"] and meta["units"] and (meta.get("palette") or meta.get("classes"))


def test_every_layer_is_on_the_map():
    assert sorted(mapview.ORDER) == [p.stem for p in PNGS] == sorted(L.layers())
    html = mapview.build_map().get_root().render()
    assert all(m["title"] in html for m in L.layers().values())
    assert "openstreetmap.org/copyright" in html
    assert "cartocdn" not in html, "CARTO tiles need an API key"


def test_cells_match_counts():
    c, d = L.cells(), L.domain()
    assert len(c) == d["cells"] and int(c.label.sum()) == d["flooded"]
    assert c.notna().all().all()


@pytest.mark.parametrize("col,model", [("rf_oof", "Random forest"), ("ahp_original", L.AHP), ("ahp_corrected", L.AHP_FIX)])
def test_auc_recomputed(col, model):
    c = L.cells()
    assert L.roc(c.label, c[col])[2] == pytest.approx(L.whole_domain(model).auc_roc_all_domain_cells, abs=1e-3)


@pytest.mark.parametrize("model", list(L.OOF_COLUMNS))
def test_fold_auc_recomputed(model):
    o = L.oof_sample()
    auc = pd.Series([L.roc(g.label, g[L.OOF_COLUMNS[model]])[2] for _, g in o.groupby("fold")])
    assert auc.mean() == pytest.approx(L.cv(model).auc_mean, abs=1e-3)
    assert auc.std() == pytest.approx(L.cv(model).auc_std, abs=1e-3)


def test_ml_quintiles_come_from_out_of_fold_score():
    meta = L.layers()["ml_quintiles"]
    assert meta["source"].endswith("fsi_ml_probability_spatial_oof.tif") and meta["resampling"] == "nearest"
    assert "quintiles of the out-of-fold rf score" in meta["note"].lower()
    q = L.rf_quintiles()
    assert np.bincount(q, minlength=6)[1:] / len(q) == pytest.approx([0.2] * 5, abs=0.001)
    c, r = L.cells(), 6378137.0
    x, y = r * np.radians(c.lon), r * np.log(np.tan(np.pi / 4 + np.radians(c.lat) / 2))
    a, _, x0, _, e, y0 = meta["transform_3857"]
    img = np.array(Image.open(ASSETS / "layers/ml_quintiles.png"))
    px = img[((y - y0) / e).astype(int), ((x - x0) / a).astype(int)]
    colors = np.array([[int(k["color"][i:i + 2], 16) for i in (1, 3, 5)] + [255] for k in meta["classes"]])
    assert (px == colors[q - 1]).all(), "map colour differs from the class computed from cells.csv.gz"


def test_no_layer_from_final_model():
    final = {"fsi_ml_probability.tif", "fsi_ml_classes.tif", "fsi_ml_classes_quintiles.tif"}
    for k, m in L.layers().items():
        assert Path(m["source"]).name not in final, k
        assert "final model" not in m["note"].lower(), k
    script = (ROOT / "scripts/export_layers.py").read_text()
    assert not [f for f in final if f in script]


def test_flood_extent_area():
    assert L.method()["exported_flood_extent_km2"] == pytest.approx(
        L.exposure("2024 flood extent, study-area part").zone_area_km2, abs=1e-3)


def test_no_excluded_layers():
    names = [p.name.lower() for p in ASSETS.rglob("*") if p.is_file()]
    assert not [n for n in names if re.search("extrapol|district|state|pradesh|bounder|boundary", n)]
    assert sorted(p.name for p in (ASSETS / "vectors").iterdir()) == ["ghats.geojson", "narmada.geojson",
                                                                      "study_area.geojson"]


def test_no_banned_text():
    hits = []
    for p in ROOT.rglob("*"):
        if (not p.is_file() or p == Path(__file__).resolve() or p.suffix in {".png", ".gz", ".pyc"}
                or {".git", ".venv", ".pytest_cache", "__pycache__"} & set(p.parts)):
            continue
        text = p.read_text(encoding="utf-8").lower()
        hits += [(p.name, b) for b in BANNED if b.lower() in text]
        hits += [(p.name, w) for w in re.findall(r"\breports?\b|\breport's\b|\bcoursework\b|\bassignment\b", text)]
    assert not hits

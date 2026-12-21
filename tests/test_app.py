"""Pages render, headline numbers match the CSV files, and the app writes nothing."""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import loaders as L

ROOT = Path(__file__).resolve().parents[1]
VIEWS = sorted(p.name for p in (ROOT / "views").glob("*.py"))
CV = pd.read_csv(ROOT / "assets/tables/cv_metrics_summary.csv")
ALL = pd.read_csv(ROOT / "assets/tables/domain_auc_success_rate.csv").set_index("score")
COUNTS = pd.read_csv(ROOT / "assets/tables/domain_counts.csv").set_index("step")


def full_app(view=None):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    if view:
        at.switch_page(f"views/{view}").run()
    assert not at.exception, at.exception
    return at


def metrics(at):
    return [(m.label, m.value) for m in at.metric]


def cv_auc(model, experiment="a_7factors"):
    r = CV[(CV.model == model) & (CV.scheme == "spatial_2km") & (CV.experiment == experiment)]
    assert len(r) == 1
    return f"{r.auc_mean.item():.3f}"


SPATIAL = [("Random forest", cv_auc("Random forest")), ("XGBoost", cv_auc("XGBoost")),
           ("Logistic regression", cv_auc("Logistic regression")),
           ("AHP (original TWI)", cv_auc("AHP (original TWI), class >= High", "AHP (no training)"))]


def test_six_pages():
    assert len(VIEWS) == 6


@pytest.mark.parametrize("view", VIEWS)
def test_page_in_full_app(view):
    at = full_app(view)
    assert len(at.title) == 1


@pytest.mark.parametrize("view", VIEWS)
def test_page_alone(view):
    at = AppTest.from_file(str(ROOT / "views" / view), default_timeout=60).run()
    assert not at.exception


def test_overview_numbers():
    got = metrics(full_app())
    dom = COUNTS.loc["& all 7 AHP reclass layers valid = analysis domain"]
    rf, ahp = ALL.loc["Random forest (spatial out-of-fold)"], ALL.loc["AHP (original TWI)"]
    want = [("Area analysed", f"{dom.area_km2:,.1f} km²"), ("Cells analysed", f"{int(dom.cells):,}"),
            ("Cells flooded in August 2024",
             f"{int(COUNTS.loc['Domain: flooded cells (label = 1, fraction >= 0.5)'].cells):,}"), *SPATIAL,
            ("Random forest AUC (out-of-fold)", f"{rf.auc_roc_all_domain_cells:.3f}"),
            ("AHP AUC", f"{ahp.auc_roc_all_domain_cells:.3f}"),
            ("Top 20%: random forest", f"{rf.flooded_share_in_top20pct_area:.1%}"),
            ("Top 20%: AHP", f"{ahp.flooded_share_in_top20pct_area:.1%}")]
    assert got == want


def test_model_comparison_numbers():
    at = full_app("model_comparison.py")
    fixed = ("AHP (corrected TWI)", cv_auc("AHP correct TWI, class >= High", "AHP (no training)"))
    rows = ["Random forest (spatial out-of-fold)", "XGBoost (spatial out-of-fold)",
            "Logistic regression (spatial out-of-fold)", "AHP (original TWI)", "AHP, correct TWI"]
    names = [n for n, _ in [*SPATIAL, fixed]]
    top = [(n, f"{ALL.loc[r].flooded_share_in_top20pct_area:.1%}") for n, r in zip(names, rows)]
    assert metrics(at) == [*SPATIAL, fixed, *top]
    rnd = CV[(CV.model == "Random forest") & (CV.scheme == "random") & (CV.experiment == "a_7factors")].auc_mean.item()
    text = " ".join(m.value for m in at.markdown)
    assert f"**{rnd:.3f}**" in text and f"**{SPATIAL[0][1]}**" in text


def test_exposure_uses_out_of_fold_quintiles():
    at = full_app("exposure.py")
    t = at.dataframe[0].value.set_index("Zone")
    c = pd.read_csv(ROOT / "assets/cells.csv.gz")
    ha = L.method()["cell_size_m"][0] * L.method()["cell_size_m"][1] / 1e4
    top = c[c.rf_oof >= c.rf_oof.quantile(0.6)]
    rf = t.loc["Random forest, top two quintile classes"]
    assert L.RECOMPUTED in rf.Basis
    assert rf["Zone area (km²)"] == f"{len(top) * ha / 100:,.1f}"
    assert rf["Built-up (ha)"] == f"{(top.lulc == 50).sum() * ha:,.1f}"
    assert rf["Cropland (ha)"] == f"{(top.lulc == 40).sum() * ha:,.1f}"
    saved = pd.read_csv(ROOT / "assets/tables/exposure.csv").set_index("zone")
    ahp = saved.loc["AHP top two quintiles, analysed domain"]
    assert t.loc["AHP, top two quintile classes", "Built-up (ha)"] == f"{ahp.builtup_ha:,.1f}"
    final = saved.loc["ML top two quintiles, analysed domain"]
    shown = " ".join([*t.astype(str).to_numpy().ravel(), *(x.value for x in at.caption)])
    assert f"{final.builtup_ha:,.1f}" not in shown and f"{final.cropland_ha:,.1f}" not in shown


def test_cell_count_is_close_to_saved_exposure():
    saved = L.exposure("Context: whole analysed domain")
    got = L.cell_exposure(L.rf_quintiles() >= 1)
    for k in ("zone_area_km2", "builtup_ha", "cropland_ha"):
        assert got[k] == pytest.approx(saved[k], rel=0.01)


def test_method_note_on_ties():
    text = " ".join(m.value for m in full_app("method.py").markdown)
    saved = pd.read_csv(ROOT / "assets/tables/ahp_auc.csv").set_index("map").loc["AHP, correct TWI", "auc_roc"]
    assert f"saved AUC of **{saved:.3f}**" in text and f"**{L.ahp_fix_auc_exact_ties():.3f}**" in text
    assert 0 < saved - L.ahp_fix_auc_exact_ties() < 0.005


def test_ghat_buffer_choice():
    at = full_app("exposure.py")
    at.segmented_control[0].set_value(2).run()
    assert not at.exception
    want = pd.read_csv(ROOT / "assets/tables/ghat_buffers.csv").query("buffer_km == 2").domain_cells.map("{:,}".format)
    assert at.dataframe[-1].value["Cells analysed"].tolist() == want.tolist()


def test_click_lookup():
    c = L.cells().iloc[90_000]
    hit = L.nearest_cell(c.lat + 5e-5, c.lon - 5e-5)
    assert (hit.lat, hit.lon, hit.rf_oof) == (c.lat, c.lon, c.rf_oof)
    assert L.nearest_cell(23.0, 79.9) is None


@pytest.mark.parametrize("flooded", [0, 1])
def test_clicked_cell_card(monkeypatch, flooded):
    import streamlit_folium
    c = L.cells().query("label == @flooded").iloc[100]
    monkeypatch.setattr(streamlit_folium, "st_folium", lambda *a, **k: {"last_clicked": dict(lat=c.lat, lng=c.lon)})
    got = dict(metrics(full_app("interactive_map.py")))
    assert got["August 2024 label"] == ("Flooded" if flooded else "Not flooded")
    assert got["Random forest score"] == f"{c.rf_oof:.3f}"


def test_app_writes_no_files():
    def snapshot():
        return {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in ROOT.rglob("*")
                if p.is_file() and not {".git", ".venv", "__pycache__", ".pytest_cache"} & set(p.parts)}
    before = snapshot()
    for v in VIEWS:
        full_app(v)
    assert snapshot() == before

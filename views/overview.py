import pandas as pd
import streamlit as st

import charts
import loaders as L

d = L.domain()
st.title("Which land along the Narmada at Jabalpur is most susceptible to flooding?")
st.markdown(
    "In **August 2024**, a release from the Bargi Dam flooded land along the Narmada near Jabalpur, India. This "
    "dashboard compares two ways of ranking land by flood susceptibility, and checks both against the flood extent "
    "seen by the Sentinel-1 radar satellite:\n"
    "- **GIS-AHP**: a weighted overlay of terrain, river, rainfall and land-cover factors, with weights set in advance.\n"
    "- **Machine learning**: random forest, XGBoost and logistic regression trained on the same factors.")
st.info("**This is a historical susceptibility analysis, not a forecast.** Scores rank places relative to each other. "
        "They are uncalibrated and must not be read as the chance of a flood.", icon=":material/info:")

a, b, c = st.columns(3)
a.metric("Area analysed", f"{d['km2']:,.1f} km²", help="The part of the study area covered by the radar flood map")
b.metric("Cells analysed", f"{d['cells']:,}")
c.metric("Cells flooded in August 2024", f"{d['flooded']:,}", help=f"{d['flooded_share']:.1%} of cells")

st.subheader("How well does each method rank flooded land?")
st.markdown("AUC on spatially separate test areas. **1.0** is a perfect ranking and **0.5** is no better than chance.")
models = [*L.MODELS, L.AHP]
rows = [L.cv(m) for m in models]
for col, m, r in zip(st.columns(4), models, rows):
    col.metric(m, f"{r.auc_mean:.3f}", help=f"Mean of the spatial test folds, ± {r.auc_std:.3f}")
st.plotly_chart(charts.auc_bars(models, rows), width="stretch", key="auc")

rf, ahp = L.whole_domain("Random forest"), L.whole_domain(L.AHP)
st.subheader("Over every analysed cell")
a, b, c, e = st.columns(4)
a.metric("Random forest AUC (out-of-fold)", f"{rf.auc_roc_all_domain_cells:.3f}")
b.metric("AHP AUC", f"{ahp.auc_roc_all_domain_cells:.3f}")
c.metric("Top 20%: random forest", f"{rf.flooded_share_in_top20pct_area:.1%}")
e.metric("Top 20%: AHP", f"{ahp.flooded_share_in_top20pct_area:.1%}")
st.caption("Top 20%: share of flooded cells found in the highest-scoring 20% of the area. Out-of-fold: every cell is scored by a model that did not train on its block of land.")

crop = L.table("flood_share_by_land_cover").set_index("name").loc["Cropland"]
st.warning(f"**Main caveat.** Cropland is {crop.domain_share:.1%} of the area but {crop.flooded_share:.1%} of the "
           "flooded cells. Some of that may be standing water in paddy fields rather than river flooding. See "
           "*What drives flooding*.", icon=":material/warning:")

st.subheader("Places")
g = pd.DataFrame([dict(Ghat=f["properties"]["name"], Latitude=f["geometry"]["coordinates"][1],
                       Longitude=f["geometry"]["coordinates"][0]) for f in L.vector("ghats")["features"]])
st.markdown("Three riverside ghats are marked on the map and summarised under *Exposure*.")
st.dataframe(g, hide_index=True, width="stretch")

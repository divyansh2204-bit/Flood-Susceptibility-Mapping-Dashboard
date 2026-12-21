import pandas as pd
import streamlit as st

import loaders as L

st.title("Exposure")
st.markdown("Built-up land and cropland inside each zone, from the ESA WorldCover 2021 map (10 m unless noted). **Every figure depends on "
            "the area it covers**, so the area is always shown beside it.")

st.subheader("Inside the August 2024 flood extent")
zones = [("Study-area part", "2024 flood extent, study-area part"),
         ("Analysed domain", "2024 flood extent, analysed domain"),
         ("Whole radar scene", "2024 flood extent, full SAR footprint")]
for col, (name, z) in zip(st.columns(3), zones):
    r = L.exposure(z)
    with col.container(border=True):
        st.markdown(f"**{name}**")
        st.caption(f"{r.zone_area_km2:,.2f} km² flooded")
        st.metric("Built-up", f"{r.builtup_ha:,.2f} ha")
        st.metric("Cropland", f"{r.cropland_ha:,.2f} ha")
st.caption("The whole radar scene reaches well beyond the study area. Do not combine its flood area with the study-area "
           "exposure. Radar often misses flooding among buildings, so built-up figures are probably too low.")

st.subheader("Inside the areas ranked most susceptible")
ahp, everything = (L.exposure(z) for z in ("AHP top two quintiles, analysed domain", "Context: whole analysed domain"))
rf = L.cell_exposure(L.rf_quintiles() >= 4)
check = L.cell_exposure(L.rf_quintiles() >= 1)
rows = [("AHP, top two quintile classes", ahp, "saved result, 10 m"),
        ("Random forest, top two quintile classes", rf, f"{L.RECOMPUTED}, 30 m"),
        ("Whole analysed domain", everything, "saved result, 10 m")]
st.dataframe(pd.DataFrame([{"Zone": n, "Zone area (km²)": f"{r.zone_area_km2:,.1f}",
                            "Built-up (ha)": f"{r.builtup_ha:,.1f}", "Cropland (ha)": f"{r.cropland_ha:,.1f}",
                            "Basis": b} for n, r, b in rows]), hide_index=True, width="stretch")
st.caption(f"The random forest row is {L.RECOMPUTED}, so no cell is ranked by a model that trained on its block. It counts "
           "whole 30 m cells. The same count over the whole domain gives "
           f"{check.builtup_ha:,.1f} ha built-up and {check.cropland_ha:,.1f} ha cropland, close to the saved figures.")
st.caption(f"The two zones are not the same size ({ahp.zone_area_km2:,.1f} and {rf.zone_area_km2:,.1f} km²) "
           "because many cells share an AHP score. The model learned from radar labels that rarely mark buildings as "
           "flooded, so its low built-up figure does not mean built-up land is safe.")

st.subheader("Around the ghats")
g = L.table("ghat_buffers")
km = st.segmented_control("Buffer radius", sorted(g.buffer_km.unique()), default=g.buffer_km.min(),
                          format_func=lambda k: f"{k} km", required=True)
b = g[g.buffer_km == km]
st.dataframe(pd.DataFrame({
    "Ghat": b.ghat, "Buffer area (km²)": b.buffer_area_km2.map("{:.2f}".format),
    "Covered by radar": b.sar_covered_share.map("{:.1%}".format), "Cells analysed": b.domain_cells.map("{:,}".format),
    "Cells flooded": b.flooded_share.map("{:.1%}".format),
    "Mean RF score": b.mean_ml_score_spatial_oof.map("{:.3f}".format),
    "AHP Very High": b.ahp_share_Very_High.map("{:.1%}".format),
    "Flooded built-up (ha)": b.flood2024_builtup_ha.map("{:.2f}".format),
    "Flooded cropland (ha)": b.flood2024_cropland_ha.map("{:.2f}".format)}), hide_index=True, width="stretch")
part = b[b.sar_covered_share < 0.999].ghat.tolist()
st.caption("RF score is the mean out-of-fold random forest score: relative, not a probability. AHP puts almost all of "
           "every buffer in its top class, so it cannot tell the ghats apart. "
           + (f"The radar map does not cover all of the buffer at {' and '.join(part)}, so flooded areas there are "
              "minimums." if part else ""))
